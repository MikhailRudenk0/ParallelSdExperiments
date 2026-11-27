#!/usr/bin/env python3
"""Compare one real DSpark replica with three concurrent TP=1 replicas.

GPU 0 loads the real Qwen3-8B target and extracts target context features.
GPUs 1-3 each load an independent copy of the real DSpark drafter. The
benchmark compares one drafter processing all 3B request rows with three
concurrent drafters processing disjoint B-row slices. There are no mocks or
synthetic model outputs. Target verification and end-to-end serving are out
of scope.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import multiprocessing as mp
import queue
import statistics
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


EXPERIMENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXPERIMENT_DIR.parents[1]
DEFAULT_DEEPSPEC_ROOT = PROJECT_ROOT / "repos" / "DeepSpec"
TARGET_MODEL = "Qwen/Qwen3-8B"
DRAFT_MODEL = "deepseek-ai/dspark_qwen3_8b_block7"
TARGET_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"
DRAFT_REVISION = "03326e5043815da1f81b109078b2889737c26017"
EXPECTED_TARGET_LAYERS = [1, 9, 17, 25, 33]
EXPECTED_BLOCK_SIZE = 7
PROMPT = (
    "Imagine a language model service receiving many independent user requests. For each request, a small "
    "draft model predicts a short continuation, then a much larger target model verifies those predictions "
    "in parallel. Verification may accept several draft tokens at once; a rejected token requires the target "
    "to sample a correction. Explain this process with a report-summary example. Describe what information "
    "the draft needs from the target and why the two models may use different numbers of GPUs. Then discuss "
    "splitting a batch among independent draft replicas, and why identical deterministic replicas create "
    "duplicate candidates for the same request. Finish with an experiment comparing one GPU processing a "
    "large batch against multiple GPUs processing smaller disjoint batches, using latency, aggregate "
    "throughput, and memory as measurements."
)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--deepspec-root", type=Path, default=DEFAULT_DEEPSPEC_ROOT)
    p.add_argument("--target-model", default=TARGET_MODEL)
    p.add_argument("--draft-model", default=DRAFT_MODEL)
    p.add_argument("--target-revision", default=TARGET_REVISION)
    p.add_argument("--draft-revision", default=DRAFT_REVISION)
    p.add_argument("--batch-per-replica", type=int, default=8)
    p.add_argument("--target-prefill-chunk-size", type=int, default=2)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument(
        "--output",
        type=Path,
        default=EXPERIMENT_DIR / "real-dspark-4gpu-results.json",
    )
    return p


def quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))
    return ordered[index]


def summarize(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.fmean(values),
        "p50": quantile(values, 0.50),
        "p90": quantile(values, 0.90),
        "min": min(values),
        "max": max(values),
    }


def cuda_memory(torch: Any, device: Any) -> dict[str, int]:
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    return {
        "allocated_bytes": int(torch.cuda.memory_allocated(device)),
        "reserved_bytes": int(torch.cuda.memory_reserved(device)),
        "free_bytes": int(free_bytes),
        "total_bytes": int(total_bytes),
    }


def _draft_worker(
    rank: int,
    gpu_index: int,
    deepspec_root: str,
    draft_model_id: str,
    draft_revision: str,
    seed: int,
    command_queue: Any,
    result_queue: Any,
    start_event: Any,
) -> None:
    """Load one real TP=1 drafter and run its assigned batch slices."""
    try:
        import torch
        from transformers import AutoConfig, DynamicCache

        sys.path.insert(0, deepspec_root)
        sys.path.insert(0, str(EXPERIMENT_DIR))
        from deepspec.eval.dspark.draft_ops import forward_dspark_draft_block
        from deepspec.modeling.dspark.qwen3 import Qwen3DSparkModel
        from deepspec.utils.sampling import logits_to_probs
        from real_dspark_block_bench import make_real_proposal

        torch.manual_seed(seed + rank)
        torch.cuda.manual_seed(seed + rank)
        torch.backends.cuda.matmul.allow_tf32 = False
        device = torch.device(f"cuda:{gpu_index}")
        torch.cuda.set_device(device)
        dtype = torch.bfloat16

        model = None
        resolved_revision = None
        block_size = EXPECTED_BLOCK_SIZE
        model_load_seconds = None
        result_queue.put({
            "kind": "worker_ready",
            "rank": rank,
            "gpu_index": gpu_index,
            "gpu_name": torch.cuda.get_device_properties(device).name,
            "initial_memory": cuda_memory(torch, device),
        })

        while True:
            command = command_queue.get()
            if command["kind"] == "stop":
                break

            mode = command["mode"]
            context_host = command["context_hidden_cpu"]
            next_tokens_host = command["next_tokens_cpu"]
            row_start, row_end = command["row_range"]
            batch_size = row_end - row_start
            prompt_length = int(command["prompt_length"])
            warmup = int(command["warmup"])
            iterations = int(command["iterations"])

            if model is None:
                model_load_start = time.perf_counter()
                config = AutoConfig.from_pretrained(draft_model_id, revision=draft_revision)
                target_layer_ids = [int(value) for value in config.target_layer_ids]
                block_size = int(config.block_size)
                if target_layer_ids != EXPECTED_TARGET_LAYERS or block_size != EXPECTED_BLOCK_SIZE:
                    raise RuntimeError(
                        f"unexpected DSpark checkpoint config: layers={target_layer_ids}, block={block_size}"
                    )
                if int(config.num_hidden_layers) != 5:
                    raise RuntimeError(f"expected five draft layers, got {config.num_hidden_layers}")
                model = Qwen3DSparkModel.from_pretrained(
                    draft_model_id,
                    revision=draft_revision,
                    dtype=dtype,
                    attn_implementation="sdpa",
                    low_cpu_mem_usage=True,
                ).to(device).eval()
                torch.cuda.synchronize(device)
                model_load_seconds = time.perf_counter() - model_load_start
                resolved_revision = getattr(model.config, "_commit_hash", None)
                memory_after_model_load = cuda_memory(torch, device)
            else:
                model_load_seconds = 0.0
                memory_after_model_load = cuda_memory(torch, device)

            torch.cuda.synchronize(device)
            copy_start = time.perf_counter()
            context_hidden = context_host[row_start:row_end].to(device=device, dtype=dtype)
            next_tokens = next_tokens_host[row_start:row_end].to(device=device)
            torch.cuda.synchronize(device)
            context_h2d_seconds = time.perf_counter() - copy_start

            draft_input_ids = torch.full(
                (batch_size, block_size),
                int(model.mask_token_id),
                dtype=torch.long,
                device=device,
            )
            draft_input_ids[:, 0] = next_tokens
            position_ids = torch.arange(
                prompt_length,
                prompt_length + block_size,
                dtype=torch.long,
                device=device,
            ).unsqueeze(0).expand(batch_size, -1)

            def one_draft_block() -> tuple[Any, Any, float, float]:
                cache = DynamicCache()
                torch.cuda.synchronize(device)
                begin = time.perf_counter()
                block_hidden = forward_dspark_draft_block(
                    model,
                    draft_input_ids=draft_input_ids,
                    position_ids=position_ids,
                    past_key_values_draft=cache,
                    target_hidden_states=context_hidden,
                    start=prompt_length,
                    block_size=block_size,
                )
                torch.cuda.synchronize(device)
                backbone_elapsed = time.perf_counter() - begin
                sampled_tokens, confidence_logits, verify_ids, draft_probs = make_real_proposal(
                    torch,
                    logits_to_probs,
                    model,
                    draft_input_ids=draft_input_ids,
                    block_hidden=block_hidden,
                    block_size=block_size,
                )
                torch.cuda.synchronize(device)
                proposal_elapsed = time.perf_counter() - begin
                del cache, block_hidden, verify_ids, draft_probs
                return sampled_tokens, confidence_logits, backbone_elapsed, proposal_elapsed

            with torch.inference_mode():
                for _ in range(warmup):
                    warm_tokens, warm_confidence, _, _ = one_draft_block()
                    del warm_tokens, warm_confidence

                first_tokens, first_confidence, _, _ = one_draft_block()
                first_tokens_cpu = first_tokens.detach().cpu()
                first_confidence_cpu = (
                    first_confidence.detach().float().cpu()
                    if first_confidence is not None else None
                )
                del first_tokens, first_confidence
                second_tokens, second_confidence, _, _ = one_draft_block()
                repeated_tokens_cpu = second_tokens.detach().cpu()
                if first_confidence_cpu is None or second_confidence is None:
                    confidence_equal = first_confidence_cpu is None and second_confidence is None
                    confidence_max_abs_difference = None
                else:
                    repeated_confidence_cpu = second_confidence.detach().float().cpu()
                    confidence_max_abs_difference = float(
                        (first_confidence_cpu - repeated_confidence_cpu).abs().max().item()
                    )
                    confidence_equal = bool(torch.allclose(
                        first_confidence_cpu, repeated_confidence_cpu, rtol=1e-3, atol=1e-3
                    ))
                    del repeated_confidence_cpu
                tokens_equal = bool(torch.equal(first_tokens_cpu, repeated_tokens_cpu))
                deterministic_check = {
                    "sampled_tokens_equal": tokens_equal,
                    "confidence_outputs_equal_with_tolerance": confidence_equal,
                    "confidence_max_abs_difference": confidence_max_abs_difference,
                }
                del first_tokens_cpu, repeated_tokens_cpu, first_confidence_cpu
                del second_tokens, second_confidence
                if not tokens_equal or not confidence_equal:
                    raise RuntimeError(f"repeated deterministic proposals differed: {deterministic_check}")

                torch.cuda.reset_peak_memory_stats(device)
                backbone_latencies: list[float] = []
                proposal_latencies: list[float] = []
                last_tokens_gpu = None
                draft_probs_shape = None
                draft_probs_dtype = None
                draft_probs_tensor_bytes = None

                # Tell the coordinator that model setup, context transfer, and warmup
                # are complete. All active workers wait on the same phase event.
                result_queue.put({
                    "kind": "task_ready",
                    "mode": mode,
                    "rank": rank,
                    "rows": [row_start, row_end],
                    "draft_revision_resolved": resolved_revision,
                    "model_load_seconds": model_load_seconds,
                    "memory_after_model_load": memory_after_model_load,
                    "context_h2d_seconds": context_h2d_seconds,
                    "context_h2d_bytes": int(context_hidden.numel() * context_hidden.element_size()),
                    "deterministic_check": deterministic_check,
                })
                start_event.wait()
                torch.cuda.synchronize(device)
                worker_start = time.perf_counter()
                for iteration in range(iterations):
                    cache = DynamicCache()
                    torch.cuda.synchronize(device)
                    begin = time.perf_counter()
                    block_hidden = forward_dspark_draft_block(
                        model,
                        draft_input_ids=draft_input_ids,
                        position_ids=position_ids,
                        past_key_values_draft=cache,
                        target_hidden_states=context_hidden,
                        start=prompt_length,
                        block_size=block_size,
                    )
                    torch.cuda.synchronize(device)
                    backbone_elapsed = time.perf_counter() - begin
                    sampled_tokens, confidence_logits, verify_ids, draft_probs = make_real_proposal(
                        torch,
                        logits_to_probs,
                        model,
                        draft_input_ids=draft_input_ids,
                        block_hidden=block_hidden,
                        block_size=block_size,
                    )
                    torch.cuda.synchronize(device)
                    proposal_elapsed = time.perf_counter() - begin
                    backbone_latencies.append(backbone_elapsed)
                    proposal_latencies.append(proposal_elapsed)
                    if iteration == iterations - 1:
                        last_tokens_gpu = sampled_tokens
                        draft_probs_shape = list(draft_probs.shape)
                        draft_probs_dtype = str(draft_probs.dtype).replace("torch.", "")
                        draft_probs_tensor_bytes = int(draft_probs.numel() * draft_probs.element_size())
                        del cache, block_hidden, confidence_logits, verify_ids, draft_probs
                    else:
                        del cache, block_hidden, sampled_tokens, confidence_logits, verify_ids, draft_probs
                torch.cuda.synchronize(device)
                worker_elapsed = time.perf_counter() - worker_start
                assert last_tokens_gpu is not None
                last_tokens_cpu = last_tokens_gpu.detach().cpu().tolist()
                del last_tokens_gpu
                memory_after_run = cuda_memory(torch, device)
                peak_memory = {
                    "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
                    "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
                }

            result_queue.put({
                "kind": "task_done",
                "mode": mode,
                "rank": rank,
                "gpu_index": gpu_index,
                "rows": [row_start, row_end],
                "draft_revision_resolved": resolved_revision,
                "model_load_seconds": model_load_seconds,
                "memory_after_model_load": memory_after_model_load,
                "worker_elapsed_seconds": worker_elapsed,
                "draft_backbone_latency_seconds": summarize(backbone_latencies),
                "draft_proposal_latency_seconds": summarize(proposal_latencies),
                "memory_after_run": memory_after_run,
                "memory_peaks": {
                    **peak_memory,
                    "peak_includes_full_draft_probs_tensor": True,
                },
                "draft_probs_shape": draft_probs_shape,
                "draft_probs_dtype": draft_probs_dtype,
                "draft_probs_tensor_bytes": draft_probs_tensor_bytes,
                "last_iteration_proposed_token_ids": last_tokens_cpu,
                "iterations": iterations,
            })
            del context_hidden, next_tokens, draft_input_ids, position_ids
            gc.collect()
            torch.cuda.empty_cache()
    except BaseException:
        result_queue.put({
            "kind": "worker_error",
            "rank": rank,
            "traceback": traceback.format_exc(),
        })
        raise


def _receive_kind(result_queue: Any, kind: str, count: int, timeout_s: float = 3600.0) -> list[dict[str, Any]]:
    deadline = time.monotonic() + timeout_s
    messages: dict[int, dict[str, Any]] = {}
    while len(messages) < count:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(f"timed out waiting for {count} messages of kind {kind}")
        try:
            message = result_queue.get(timeout=min(60.0, remaining))
        except queue.Empty:
            continue
        if message["kind"] == "worker_error":
            raise RuntimeError(f"draft worker {message['rank']} failed:\n{message['traceback']}")
        if message["kind"] != kind:
            raise RuntimeError(f"expected message kind {kind}, received {message['kind']}: {message}")
        messages[int(message["rank"])] = message
    return [messages[rank] for rank in sorted(messages)]


def _run_phase(
    mode: str,
    active_ranks: list[int],
    row_ranges: dict[int, tuple[int, int]],
    command_queues: list[Any],
    start_events: list[Any],
    result_queue: Any,
    context_hidden_cpu: Any,
    next_tokens_cpu: Any,
    prompt_length: int,
    warmup: int,
    iterations: int,
) -> tuple[dict[int, dict[str, Any]], float]:
    for rank in active_ranks:
        start_events[rank].clear()
        command_queues[rank].put({
            "kind": "run",
            "mode": mode,
            "row_range": list(row_ranges[rank]),
            "context_hidden_cpu": context_hidden_cpu,
            "next_tokens_cpu": next_tokens_cpu,
            "prompt_length": prompt_length,
            "warmup": warmup,
            "iterations": iterations,
        })
    prepared_list = _receive_kind(result_queue, "task_ready", len(active_ranks))
    prepared = {int(item["rank"]): item for item in prepared_list}
    # Start all active GPUs from one host-side event after all devices have
    # finished setup, transfer, and warmup.
    phase_start = time.perf_counter()
    for rank in active_ranks:
        start_events[rank].set()
    done_list = _receive_kind(result_queue, "task_done", len(active_ranks))
    coordinator_elapsed = time.perf_counter() - phase_start
    done = {int(item["rank"]): item for item in done_list}
    for rank, item in done.items():
        item["context_h2d_seconds"] = prepared[rank]["context_h2d_seconds"]
        item["context_h2d_bytes"] = prepared[rank]["context_h2d_bytes"]
        item["deterministic_check"] = prepared[rank]["deterministic_check"]
        item["draft_revision_resolved"] = prepared[rank]["draft_revision_resolved"]
        item["model_load_seconds"] = prepared[rank]["model_load_seconds"]
        item["memory_after_model_load"] = prepared[rank]["memory_after_model_load"]
    return done, coordinator_elapsed


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    if args.batch_per_replica < 1:
        raise ValueError("--batch-per-replica must be positive")
    if args.target_prefill_chunk_size < 1:
        raise ValueError("--target-prefill-chunk-size must be positive")
    if args.warmup < 0 or args.iterations < 1:
        raise ValueError("--warmup must be nonnegative and --iterations must be positive")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; this benchmark has no CPU or synthetic fallback")
    visible_devices = torch.cuda.device_count()
    if visible_devices != 4:
        raise RuntimeError(f"expected exactly four visible GPUs, got {visible_devices}")

    deepspec_root = args.deepspec_root.resolve()
    if not (deepspec_root / "deepspec" / "modeling" / "dspark" / "qwen3" / "modeling.py").is_file():
        raise FileNotFoundError(f"DeepSpec source not found under {deepspec_root}")
    sys.path.insert(0, str(deepspec_root))
    from deepspec.modeling.dspark.common import extract_context_feature

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    dtype = torch.bfloat16
    target_device = torch.device("cuda:0")
    torch.cuda.set_device(target_device)
    total_batch = args.batch_per_replica * 3

    draft_config = AutoConfig.from_pretrained(args.draft_model, revision=args.draft_revision)
    target_layer_ids = [int(value) for value in draft_config.target_layer_ids]
    block_size = int(draft_config.block_size)
    if target_layer_ids != EXPECTED_TARGET_LAYERS or block_size != EXPECTED_BLOCK_SIZE:
        raise RuntimeError(
            f"unexpected DSpark checkpoint config: layers={target_layer_ids}, block={block_size}"
        )
    if int(draft_config.num_hidden_layers) != 5:
        raise RuntimeError(f"expected five draft layers, got {draft_config.num_hidden_layers}")

    target_tokenizer = AutoTokenizer.from_pretrained(
        args.target_model,
        revision=args.target_revision,
    )
    prompt_ids_cpu = target_tokenizer(PROMPT, return_tensors="pt", add_special_tokens=True)["input_ids"]
    if prompt_ids_cpu.ndim != 2 or prompt_ids_cpu.shape[0] != 1 or prompt_ids_cpu.shape[1] == 0:
        raise RuntimeError("tokenizer must produce exactly one non-empty prompt")
    prompt_length = int(prompt_ids_cpu.shape[1])

    target_model = AutoModelForCausalLM.from_pretrained(
        args.target_model,
        revision=args.target_revision,
        dtype=dtype,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    ).to(target_device).eval()
    target_revision_resolved = getattr(target_model.config, "_commit_hash", None)
    tokenizer_revision_resolved = getattr(target_tokenizer, "init_kwargs", {}).get("_commit_hash")
    torch.cuda.synchronize(target_device)
    target_memory_after_load = cuda_memory(torch, target_device)

    torch.cuda.reset_peak_memory_stats(target_device)
    context_chunks = []
    next_token_chunks = []
    target_prefill_started = time.perf_counter()
    with torch.inference_mode():
        for row_start in range(0, total_batch, args.target_prefill_chunk_size):
            row_end = min(total_batch, row_start + args.target_prefill_chunk_size)
            target_ids = prompt_ids_cpu.expand(row_end - row_start, -1).contiguous().to(target_device)
            target_output = target_model(
                input_ids=target_ids,
                use_cache=False,
                output_hidden_states=True,
                logits_to_keep=1,
            )
            if not target_output.hidden_states:
                raise RuntimeError("target model did not return hidden states")
            if len(target_output.hidden_states) <= max(target_layer_ids) + 1:
                raise RuntimeError(
                    f"target returned {len(target_output.hidden_states)} hidden-state tensors; "
                    f"cannot select configured target layers {target_layer_ids}"
                )
            selected_hidden_gpu = extract_context_feature(target_output.hidden_states, target_layer_ids)
            next_tokens_gpu = target_output.logits[:, -1, :].argmax(dim=-1)
            context_chunks.append(selected_hidden_gpu.detach().cpu())
            next_token_chunks.append(next_tokens_gpu.detach().cpu())
            del target_output, selected_hidden_gpu, next_tokens_gpu, target_ids
            torch.cuda.synchronize(target_device)
    target_prefill_wall_seconds = time.perf_counter() - target_prefill_started
    target_prefill_peak_memory = {
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(target_device)),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(target_device)),
    }
    context_hidden_cpu = torch.cat(context_chunks, dim=0).contiguous().share_memory_()
    next_tokens_cpu = torch.cat(next_token_chunks, dim=0).contiguous().share_memory_()
    del context_chunks, next_token_chunks
    first_target_next_token = int(next_tokens_cpu[0].item())
    target_next_token_text = target_tokenizer.decode([first_target_next_token], skip_special_tokens=False)
    target_hidden_shape = list(context_hidden_cpu.shape)
    target_hidden_dtype = str(context_hidden_cpu.dtype).replace("torch.", "")
    torch.cuda.synchronize(target_device)

    mp_context = mp.get_context("spawn")
    result_queue = mp_context.Queue()
    command_queues = [mp_context.Queue() for _ in range(3)]
    start_events = [mp_context.Event() for _ in range(3)]
    workers = []
    for rank in range(3):
        process = mp_context.Process(
            target=_draft_worker,
            args=(
                rank,
                rank + 1,
                str(deepspec_root),
                args.draft_model,
                args.draft_revision,
                args.seed,
                command_queues[rank],
                result_queue,
                start_events[rank],
            ),
            name=f"dspark-draft-gpu-{rank + 1}",
        )
        process.start()
        workers.append(process)

    try:
        worker_ready = _receive_kind(result_queue, "worker_ready", 3, timeout_s=3600.0)
        print(json.dumps({"status": "draft_worker_processes_ready", "workers": worker_ready}), flush=True)

        baseline_rows = {0: (0, total_batch)}
        baseline_done, baseline_coordinator_wall = _run_phase(
            "single_replica_baseline",
            [0],
            baseline_rows,
            command_queues,
            start_events,
            result_queue,
            context_hidden_cpu,
            next_tokens_cpu,
            prompt_length,
            args.warmup,
            args.iterations,
        )

        parallel_rows = {
            rank: (rank * args.batch_per_replica, (rank + 1) * args.batch_per_replica)
            for rank in range(3)
        }
        parallel_done, parallel_coordinator_wall = _run_phase(
            "three_replica_parallel",
            [0, 1, 2],
            parallel_rows,
            command_queues,
            start_events,
            result_queue,
            context_hidden_cpu,
            next_tokens_cpu,
            prompt_length,
            args.warmup,
            args.iterations,
        )
    finally:
        for command_queue in command_queues:
            command_queue.put({"kind": "stop"})
        for process in workers:
            process.join(timeout=30)
            if process.is_alive():
                process.terminate()
                process.join(timeout=10)

    baseline = baseline_done[0]
    baseline_requests = total_batch * args.iterations
    parallel_requests = total_batch * args.iterations
    baseline_elapsed = baseline_coordinator_wall
    parallel_elapsed = parallel_coordinator_wall
    parallel_token_ids = []
    for rank in range(3):
        parallel_token_ids.extend(parallel_done[rank]["last_iteration_proposed_token_ids"])
    baseline_parallel_proposals_match = (
        baseline["last_iteration_proposed_token_ids"] == parallel_token_ids
    )

    gpu_inventory = []
    for gpu_index in range(4):
        props = torch.cuda.get_device_properties(gpu_index)
        gpu_inventory.append({
            "index": gpu_index,
            "name": props.name,
            "compute_capability": f"{props.major}.{props.minor}",
            "total_memory_bytes": int(props.total_memory),
            "role": "target_context_prefill_and_resident_target" if gpu_index == 0 else "tp1_dspark_draft_replica",
        })

    result = {
        "experiment": "real_dspark_qwen3_8b_single_vs_three_draft_replicas",
        "run_kind": "real_target_plus_three_real_tp1_draft_replicas_single_node_four_gpu",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "scope": (
            "One host with four GPUs. GPU 0 holds the real target and produces real target context states. "
            "GPUs 1-3 each hold a separate TP=1 copy of the real DSpark drafter. Compares one drafter "
            "processing 3B rows against three drafters concurrently processing disjoint B-row slices. "
            "The target stays resident but does not verify drafts. Host-staged target hidden-state transfer "
            "to drafter GPUs is measured separately and excluded from timed proposal throughput. "
            "No verifier, no end-to-end speculative decoding, and no mocked or synthetic model outputs."
        ),
        "method": {
            "target_gpu_index": 0,
            "draft_gpu_indices": [1, 2, 3],
            "draft_tensor_parallel_size": 1,
            "replica_count_parallel": 3,
            "per_replica_batch_size": args.batch_per_replica,
            "total_request_rows_per_iteration": total_batch,
            "baseline": "one TP=1 drafter on GPU 1 processes all 3B rows; GPUs 2 and 3 idle",
            "parallel": "three TP=1 drafter processes on GPUs 1, 2, and 3 process disjoint B-row slices concurrently",
            "input_rows": "same natural-language prompt repeated for independent batch rows; row ranges do not overlap",
            "measurement_iterations_per_phase": args.iterations,
            "warmup_iterations_per_worker": args.warmup,
            "confidence_threshold": 0.0,
            "draft_block_size": block_size,
            "draft_probabilities": "full one-hot probabilities included in proposal timing and memory peak",
            "target_verification": False,
        },
        "gpu_inventory": gpu_inventory,
        "target": {
            "checkpoint_id": args.target_model,
            "requested_revision": args.target_revision,
            "resolved_revision": target_revision_resolved,
            "tokenizer_resolved_revision": tokenizer_revision_resolved,
            "dtype": "bfloat16",
            "attention": "sdpa",
            "prompt_token_count": prompt_length,
            "total_context_rows": total_batch,
            "target_prefill_chunk_size": args.target_prefill_chunk_size,
            "prefill_wall_seconds": target_prefill_wall_seconds,
            "prefill_peak_memory": target_prefill_peak_memory,
            "memory_after_load": target_memory_after_load,
            "hidden_state_shape": target_hidden_shape,
            "hidden_state_dtype": target_hidden_dtype,
            "greedy_next_token_id_for_first_row": first_target_next_token,
            "greedy_next_token_text_for_first_row": target_next_token_text,
        },
        "draft": {
            "checkpoint_id": args.draft_model,
            "requested_revision": args.draft_revision,
            "resolved_revisions_by_gpu": {
                str(item["gpu_index"]): item["draft_revision_resolved"]
                for item in [baseline, *parallel_done.values()]
            },
            "model_load_seconds_by_gpu": {
                str(baseline["gpu_index"]): baseline["model_load_seconds"],
                **{
                    str(parallel_done[rank]["gpu_index"]): parallel_done[rank]["model_load_seconds"]
                    for rank in (1, 2)
                },
            },
            "target_layer_ids": target_layer_ids,
            "num_draft_layers": int(draft_config.num_hidden_layers),
            "dtype": "bfloat16",
            "attention": "sdpa",
        },
        "baseline": {
            "active_draft_replicas": 1,
            "total_requests_processed": baseline_requests,
            "coordinator_wall_seconds": baseline_elapsed,
            "aggregate_requests_per_second": baseline_requests / baseline_elapsed,
            "aggregate_proposed_tokens_per_second": baseline_requests * block_size / baseline_elapsed,
            "worker": baseline,
        },
        "parallel": {
            "active_draft_replicas": 3,
            "total_requests_processed": parallel_requests,
            "coordinator_wall_seconds": parallel_elapsed,
            "aggregate_requests_per_second": parallel_requests / parallel_elapsed,
            "aggregate_proposed_tokens_per_second": parallel_requests * block_size / parallel_elapsed,
            "workers": [parallel_done[rank] for rank in range(3)],
        },
        "scaling": {
            "parallel_over_baseline_throughput_ratio": baseline_elapsed / parallel_elapsed,
            "parallel_proposals_match_baseline_for_each_row": baseline_parallel_proposals_match,
        },
        "software": {
            "python_version": sys.version,
            "torch_version": torch.__version__,
            "cuda_runtime_version": torch.version.cuda,
        },
        "deepspec": {
            "source_path": str(deepspec_root),
            "expected_commit": "005e03b81cec38b7da6399833d609ee89a2587f2",
        },
    }
    return result


def main() -> None:
    args = parser().parse_args()
    result = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    mp.freeze_support()
    main()
