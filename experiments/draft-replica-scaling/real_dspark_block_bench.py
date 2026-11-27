#!/usr/bin/env python3
"""Benchmark real Qwen3-8B target context and DSpark Qwen3-8B draft blocks.

This is a single-GPU draft-path benchmark. It loads actual Hugging Face
checkpoints, obtains context activations and the first generated token from the
target, moves those real activations to host memory, frees the target model,
then loads the local DeepSpec DSpark implementation and times draft proposals.
It does not run target verification or end-to-end speculative decoding.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DEEPSPEC_ROOT = PROJECT_ROOT / "repos" / "DeepSpec"
DEFAULT_TARGET = "Qwen/Qwen3-8B"
DEFAULT_DRAFT = "deepseek-ai/dspark_qwen3_8b_block7"
EXPECTED_TARGET_LAYERS = [1, 9, 17, 25, 33]
EXPECTED_BLOCK_SIZE = 7


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--deepspec-root", type=Path, default=DEFAULT_DEEPSPEC_ROOT)
    p.add_argument("--target-model", default=DEFAULT_TARGET)
    p.add_argument("--draft-model", default=DEFAULT_DRAFT)
    p.add_argument("--target-revision", default="main")
    p.add_argument("--draft-revision", default="main")
    p.add_argument("--prompt", default=(
        "Imagine a language model service receiving many independent user requests. For each request, a small "
        "draft model predicts a short continuation, then a much larger target model verifies those predictions "
        "in parallel. Verification may accept several draft tokens at once; a rejected token requires the target "
        "to sample a correction. Explain this process with a report-summary example. Describe what information "
        "the draft needs from the target and why the two models may use different numbers of GPUs. Then discuss "
        "splitting a batch among independent draft replicas, and why identical deterministic replicas create "
        "duplicate candidates for the same request. Finish with an experiment comparing one GPU processing a "
        "large batch against multiple GPUs processing smaller disjoint batches, using latency, aggregate "
        "throughput, and memory as measurements."
    ))
    p.add_argument("--batch-sizes", default="1,2,4,8")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iterations", type=int, default=20)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--output", type=Path, default=Path(__file__).with_name("real-dspark-results.json"))
    return p


def parse_sizes(value: str) -> list[int]:
    try:
        sizes = [int(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise ValueError("--batch-sizes must be comma-separated integers") from exc
    if not sizes or any(size < 1 for size in sizes):
        raise ValueError("--batch-sizes must contain positive integers")
    if len(set(sizes)) != len(sizes):
        raise ValueError("--batch-sizes must not contain duplicates")
    if sizes != [1, 2, 4, 8]:
        raise ValueError("this run requires the exact batch sweep 1,2,4,8")
    return sizes


def quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))
    return ordered[index]


def cuda_memory(torch: Any, device: Any) -> dict[str, int]:
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    return {
        "allocated_bytes": int(torch.cuda.memory_allocated(device)),
        "reserved_bytes": int(torch.cuda.memory_reserved(device)),
        "free_bytes": int(free_bytes),
        "total_bytes": int(total_bytes),
    }


def make_real_proposal(
    torch: Any,
    logits_to_probs: Any,
    model: Any,
    *,
    draft_input_ids: Any,
    block_hidden: Any,
    block_size: int,
) -> tuple[Any, Any, Any, Any]:
    proposal_hidden = block_hidden[:, :block_size, :]
    base_logits = model.compute_logits(proposal_hidden)
    sampled_tokens, corrected_logits = model.sample_draft_tokens(
        base_logits,
        first_prev_token_ids=draft_input_ids[:, 0],
        temperature=0.0,
        hidden_states=proposal_hidden,
    )
    confidence_logits = None
    if model.confidence_head is not None:
        # The current DeepSpec evaluator feeds each confidence position the
        # previously generated token, starting with the accepted next token.
        previous_tokens = torch.cat(
            [draft_input_ids[:, :1], sampled_tokens[:, :-1]],
            dim=1,
        )
        confidence_logits = model.predict_confidence_step(
            proposal_hidden,
            prev_token_ids=previous_tokens,
        )
        if confidence_logits is None:
            raise RuntimeError("confidence head is enabled but returned no confidence logits")
    # DeepSpec build_dspark_proposal uses threshold=0 to keep the full block,
    # then forms verification inputs and one-hot draft probabilities at T=0.
    verify_input_ids = torch.cat(
        [draft_input_ids[:, :1], sampled_tokens],
        dim=1,
    )
    draft_probs = logits_to_probs(corrected_logits[:, :block_size, :], temperature=0.0)
    del base_logits, corrected_logits, proposal_hidden
    return sampled_tokens, confidence_logits, verify_input_ids, draft_probs


def run(args: argparse.Namespace) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig, DynamicCache

    if args.warmup < 0 or args.iterations < 1:
        raise ValueError("--warmup must be nonnegative and --iterations must be positive")

    batch_sizes = parse_sizes(args.batch_sizes)
    if batch_sizes != sorted(batch_sizes):
        raise ValueError("--batch-sizes must be ascending so target activations for the maximum batch cover every run")
    max_batch = max(batch_sizes)
    if max_batch != 8:
        raise ValueError("this experiment uses the requested maximum batch size 8")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required; this real-model benchmark has no CPU or synthetic fallback")
    visible_devices = torch.cuda.device_count()
    if visible_devices != 1:
        raise RuntimeError(
            f"expected exactly one visible GPU, got {visible_devices}; set CUDA_VISIBLE_DEVICES to one GPU"
        )

    deepspec_root = args.deepspec_root.resolve()
    if not (deepspec_root / "deepspec" / "modeling" / "dspark" / "qwen3" / "modeling.py").is_file():
        raise FileNotFoundError(f"DeepSpec source not found under {deepspec_root}")
    sys.path.insert(0, str(deepspec_root))

    from deepspec.eval.dspark.draft_ops import forward_dspark_draft_block
    from deepspec.modeling.dspark.common import extract_context_feature
    from deepspec.modeling.dspark.qwen3 import Qwen3DSparkModel
    from deepspec.utils.sampling import logits_to_probs

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    dtype = torch.bfloat16

    target_tokenizer = AutoTokenizer.from_pretrained(
        args.target_model,
        revision=args.target_revision,
    )
    tokenized = target_tokenizer(
        args.prompt,
        return_tensors="pt",
        add_special_tokens=True,
    )
    prompt_ids_cpu = tokenized["input_ids"]
    if prompt_ids_cpu.ndim != 2 or prompt_ids_cpu.shape[0] != 1 or prompt_ids_cpu.shape[1] == 0:
        raise ValueError("tokenizer must produce exactly one non-empty prompt")
    prompt_length = int(prompt_ids_cpu.shape[1])

    draft_config = AutoConfig.from_pretrained(
        args.draft_model,
        revision=args.draft_revision,
    )
    target_layer_ids = [int(layer_id) for layer_id in draft_config.target_layer_ids]
    block_size = int(draft_config.block_size)
    num_draft_layers = int(draft_config.num_hidden_layers)
    if target_layer_ids != EXPECTED_TARGET_LAYERS:
        raise ValueError(
            f"draft checkpoint target_layer_ids={target_layer_ids}; expected {EXPECTED_TARGET_LAYERS}"
        )
    if block_size != EXPECTED_BLOCK_SIZE or num_draft_layers != 5:
        raise ValueError(
            f"expected the official five-layer block-7 DSpark model, got layers={num_draft_layers}, block={block_size}"
        )

    target_input_ids = prompt_ids_cpu.expand(max_batch, -1).contiguous().to(device)
    target_model = AutoModelForCausalLM.from_pretrained(
        args.target_model,
        revision=args.target_revision,
        dtype=dtype,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    ).to(device).eval()
    target_revision_resolved = getattr(target_model.config, "_commit_hash", None)
    torch.cuda.synchronize(device)
    target_memory_after_load = cuda_memory(torch, device)

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    target_context_start = time.perf_counter()
    with torch.inference_mode():
        target_output = target_model(
            input_ids=target_input_ids,
            use_cache=False,
            output_hidden_states=True,
            logits_to_keep=1,
        )
        if not target_output.hidden_states:
            raise RuntimeError("target model did not return hidden_states")
        if len(target_output.hidden_states) <= max(target_layer_ids) + 1:
            raise RuntimeError(
                f"target returned {len(target_output.hidden_states)} hidden-state tensors; "
                f"cannot select configured target layers {target_layer_ids}"
            )
        selected_hidden_gpu = extract_context_feature(
            target_output.hidden_states,
            target_layer_ids,
        )
        target_next_token_gpu = target_output.logits[:, -1, :].argmax(dim=-1)
        selected_hidden_cpu = selected_hidden_gpu.detach().to("cpu", copy=True)
        target_next_token_cpu = target_next_token_gpu.detach().to("cpu", copy=True)
    torch.cuda.synchronize(device)
    target_context_wall_seconds = time.perf_counter() - target_context_start
    target_prefill_peak_memory = {
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
    }

    resolved_tokenizer_revision = getattr(target_tokenizer, "init_kwargs", {}).get("_commit_hash")
    next_token_id = int(target_next_token_cpu[0].item())
    next_token_text = target_tokenizer.decode([next_token_id], skip_special_tokens=False)
    target_hidden_shape = list(selected_hidden_cpu.shape)
    target_hidden_dtype = str(selected_hidden_cpu.dtype).replace("torch.", "")

    del target_output, selected_hidden_gpu, target_next_token_gpu
    del target_model, target_input_ids
    gc.collect()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    target_memory_after_free = cuda_memory(torch, device)

    draft_model = Qwen3DSparkModel.from_pretrained(
        args.draft_model,
        revision=args.draft_revision,
        dtype=dtype,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    ).to(device).eval()
    draft_revision_resolved = getattr(draft_model.config, "_commit_hash", None)
    torch.cuda.synchronize(device)
    draft_memory_after_load = cuda_memory(torch, device)

    def sync() -> None:
        torch.cuda.synchronize(device)

    measurements: list[dict[str, Any]] = []
    deterministic_check: dict[str, Any] | None = None
    for batch_size in batch_sizes:
        sync()
        context_h2d_start = time.perf_counter()
        context_hidden = selected_hidden_cpu[:batch_size].to(device=device, dtype=dtype)
        sync()
        context_hidden_h2d_seconds = time.perf_counter() - context_h2d_start
        next_tokens = target_next_token_cpu[:batch_size].to(device=device)
        draft_input_ids = torch.full(
            (batch_size, block_size),
            int(draft_model.mask_token_id),
            dtype=torch.long,
            device=device,
        )
        draft_input_ids[:, 0] = next_tokens
        start = prompt_length
        position_ids = torch.arange(
            start + block_size,
            dtype=torch.long,
            device=device,
        ).unsqueeze(0).expand(batch_size, -1)

        def one_draft_block() -> tuple[Any, Any, Any, Any, float, float]:
            cache = DynamicCache()
            sync()
            begin = time.perf_counter()
            block_hidden = forward_dspark_draft_block(
                draft_model,
                draft_input_ids=draft_input_ids,
                position_ids=position_ids,
                past_key_values_draft=cache,
                target_hidden_states=context_hidden,
                start=start,
                block_size=block_size,
            )
            sync()
            backbone_elapsed = time.perf_counter() - begin
            sampled_tokens, confidence_logits, verify_input_ids, draft_probs = make_real_proposal(
                torch,
                logits_to_probs,
                draft_model,
                draft_input_ids=draft_input_ids,
                block_hidden=block_hidden,
                block_size=block_size,
            )
            sync()
            total_elapsed = time.perf_counter() - begin
            del cache, block_hidden
            return (
                sampled_tokens,
                confidence_logits,
                verify_input_ids,
                draft_probs,
                backbone_elapsed,
                total_elapsed,
            )

        with torch.inference_mode():
            for _ in range(args.warmup):
                warmup_tokens, warmup_confidence, warmup_ids, warmup_probs, _, _ = one_draft_block()
                del warmup_tokens, warmup_confidence, warmup_ids, warmup_probs
            sync()

            if deterministic_check is None:
                first_result = one_draft_block()
                first_tokens_gpu, first_confidence_gpu, first_verify_ids_gpu, first_probs, _, _ = first_result
                first_tokens_cpu = first_tokens_gpu.detach().cpu()
                first_verify_ids_cpu = first_verify_ids_gpu.detach().cpu()
                first_probs_argmax_cpu = first_probs.argmax(dim=-1).cpu()
                first_confidence_cpu = (
                    first_confidence_gpu.detach().cpu()
                    if first_confidence_gpu is not None
                    else None
                )
                first_probs_shape = list(first_probs.shape)
                first_probs_dtype = str(first_probs.dtype).replace("torch.", "")
                first_probs_bytes = int(first_probs.numel() * first_probs.element_size())
                # Do not keep the large B x block_size x vocab probability tensor
                # alive while generating the second deterministic proposal.
                del first_result, first_tokens_gpu, first_confidence_gpu
                del first_verify_ids_gpu, first_probs

                second_tokens, second_confidence, second_verify_ids, second_probs, _, _ = one_draft_block()
                second_tokens_cpu = second_tokens.detach().cpu()
                second_verify_ids_cpu = second_verify_ids.detach().cpu()
                second_probs_argmax_cpu = second_probs.argmax(dim=-1).cpu()
                second_confidence_cpu = (
                    second_confidence.detach().cpu()
                    if second_confidence is not None
                    else None
                )
                tokens_equal = bool(torch.equal(first_tokens_cpu, second_tokens_cpu))
                verify_input_ids_equal = bool(torch.equal(first_verify_ids_cpu, second_verify_ids_cpu))
                probability_argmax_equal = bool(torch.equal(first_probs_argmax_cpu, second_probs_argmax_cpu))
                if first_confidence_cpu is None or second_confidence_cpu is None:
                    confidence_equal = first_confidence_cpu is None and second_confidence_cpu is None
                    max_confidence_difference = None
                else:
                    max_confidence_difference = float(
                        (first_confidence_cpu.float() - second_confidence_cpu.float()).abs().max().item()
                    )
                    confidence_equal = bool(
                        torch.allclose(first_confidence_cpu, second_confidence_cpu, rtol=1e-3, atol=1e-3)
                    )
                deterministic_check = {
                    "sampled_tokens_equal": tokens_equal,
                    "verify_input_ids_equal": verify_input_ids_equal,
                    "draft_probs_argmax_matches_samples": bool(
                        torch.equal(first_probs_argmax_cpu, first_tokens_cpu)
                    ),
                    "draft_probs_argmax_equal_across_runs": probability_argmax_equal,
                    "confidence_outputs_equal_with_tolerance": confidence_equal,
                    "max_confidence_abs_difference": max_confidence_difference,
                    "draft_probs_shape": first_probs_shape,
                    "draft_probs_dtype": first_probs_dtype,
                    "draft_probs_tensor_bytes": first_probs_bytes,
                }
                if (
                    not tokens_equal
                    or not verify_input_ids_equal
                    or not probability_argmax_equal
                    or not confidence_equal
                    or not deterministic_check["draft_probs_argmax_matches_samples"]
                ):
                    raise RuntimeError(f"repeated DSpark draft outputs differed: {deterministic_check}")
                del first_tokens_cpu, first_verify_ids_cpu, first_probs_argmax_cpu, first_confidence_cpu
                del second_tokens, second_verify_ids, second_probs, second_confidence
                del second_tokens_cpu, second_verify_ids_cpu, second_probs_argmax_cpu, second_confidence_cpu

            torch.cuda.reset_peak_memory_stats(device)
            backbone_latencies: list[float] = []
            proposal_latencies: list[float] = []
            first_proposal: list[int] | None = None
            verify_input_shape: list[int] | None = None
            draft_probs_shape: list[int] | None = None
            draft_probs_dtype: str | None = None
            draft_probs_tensor_bytes: int | None = None
            for iteration in range(args.iterations):
                (
                    sampled_tokens,
                    confidence_logits,
                    verify_input_ids,
                    draft_probs,
                    backbone_elapsed,
                    total_elapsed,
                ) = one_draft_block()
                backbone_latencies.append(backbone_elapsed)
                proposal_latencies.append(total_elapsed)
                if iteration == args.iterations - 1:
                    first_proposal = [int(token) for token in sampled_tokens[0].tolist()]
                    verify_input_shape = list(verify_input_ids.shape)
                    draft_probs_shape = list(draft_probs.shape)
                    draft_probs_dtype = str(draft_probs.dtype).replace("torch.", "")
                    draft_probs_tensor_bytes = int(draft_probs.numel() * draft_probs.element_size())
                del sampled_tokens, confidence_logits, verify_input_ids, draft_probs
            sync()
            memory_after_run = cuda_memory(torch, device)
            peak_memory = {
                "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
                "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
            }

            # Save one measured proposal for reproducibility without retaining
            # a full batch of vocabulary logits.
            assert first_proposal is not None
            first_proposal_text = target_tokenizer.decode(first_proposal, skip_special_tokens=False)
            assert verify_input_shape is not None
            assert draft_probs_shape is not None
            assert draft_probs_dtype is not None
            assert draft_probs_tensor_bytes is not None
            confidence_shape = (
                [batch_size, block_size]
                if draft_model.confidence_head is not None
                else None
            )

        mean_proposal_s = statistics.fmean(proposal_latencies)
        mean_backbone_s = statistics.fmean(backbone_latencies)
        measurements.append(
            {
                "batch_size": batch_size,
                "sequence_length": prompt_length,
                "block_size": block_size,
                "iterations": args.iterations,
                "draft_backbone_latency_seconds": {
                    "mean": mean_backbone_s,
                    "p50": quantile(backbone_latencies, 0.50),
                    "p90": quantile(backbone_latencies, 0.90),
                    "min": min(backbone_latencies),
                    "max": max(backbone_latencies),
                },
                "draft_proposal_latency_seconds": {
                    "mean": mean_proposal_s,
                    "p50": quantile(proposal_latencies, 0.50),
                    "p90": quantile(proposal_latencies, 0.90),
                    "min": min(proposal_latencies),
                    "max": max(proposal_latencies),
                },
                "requests_per_second": batch_size / mean_proposal_s,
                "proposed_draft_tokens_per_second": batch_size * block_size / mean_proposal_s,
                "target_hidden_host_to_draft_gpu_copy_seconds": context_hidden_h2d_seconds,
                "target_hidden_host_to_draft_gpu_copy_bytes": int(
                    context_hidden.numel() * context_hidden.element_size()
                ),
                "memory_after_measurement": memory_after_run,
                "memory_peaks": {
                    **peak_memory,
                    "peak_includes_draft_probs_tensor": True,
                },
                "draft_token_count": block_size,
                "confidence_threshold": 0.0,
                "confidence_threshold_scope": "zero threshold; full block always retained",
                "verify_input_ids_shape": verify_input_shape,
                "draft_probs_shape": draft_probs_shape,
                "draft_probs_dtype": draft_probs_dtype,
                "draft_probs_tensor_bytes": draft_probs_tensor_bytes,
                "confidence_logits_shape": confidence_shape,
                "first_sample_proposed_token_ids": first_proposal,
                "first_sample_proposed_text": first_proposal_text,
            }
        )
        del context_hidden, next_tokens, draft_input_ids, position_ids
        gc.collect()

    gpu_props = torch.cuda.get_device_properties(device)
    result = {
        "experiment": "real_dspark_qwen3_8b_draft_block_batch_scaling",
        "run_kind": "real_target_and_real_draft_single_gpu_benchmark",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "scope": (
            "Single GPU only. Real target prompt prefill and actual DSpark draft proposal path. "
            "The host-staged target-hidden copy back to the draft GPU is measured separately and excluded "
            "from draft latency; this does not model direct inter-GPU transfer or overlap. "
            "No target verifier, no end-to-end speculative decoding, and no multi-GPU concurrency test."
        ),
        "device": {
            "name": gpu_props.name,
            "compute_capability": f"{gpu_props.major}.{gpu_props.minor}",
            "total_memory_bytes": int(gpu_props.total_memory),
            "cuda_runtime_version": torch.version.cuda,
            "torch_version": torch.__version__,
            "visible_gpu_count": visible_devices,
            "active_gpu_count": 1,
            "device": str(device),
        },
        "target": {
            "checkpoint_id": args.target_model,
            "requested_revision": args.target_revision,
            "resolved_revision": target_revision_resolved,
            "tokenizer_resolved_revision": resolved_tokenizer_revision,
            "dtype": "bfloat16",
            "attention_implementation": "sdpa",
            "prefill_context_and_host_offload_wall_seconds": target_context_wall_seconds,
            "prefill_batch_size": max_batch,
            "prefill_sequence_length": prompt_length,
            "loaded_gpu_memory_after_load": target_memory_after_load,
            "prefill_peak_memory": target_prefill_peak_memory,
            "gpu_memory_after_target_freed": target_memory_after_free,
        },
        "draft": {
            "checkpoint_id": args.draft_model,
            "requested_revision": args.draft_revision,
            "resolved_revision": draft_revision_resolved,
            "implementation": "local DeepSpec Qwen3DSparkModel + forward_dspark_draft_block",
            "source_root": str(deepspec_root),
            "dtype": "bfloat16",
            "attention_implementation": "sdpa",
            "target_layer_ids": target_layer_ids,
            "target_hidden_tuple_indices": [layer_id + 1 for layer_id in target_layer_ids],
            "num_draft_layers": num_draft_layers,
            "block_size": block_size,
            "mask_token_id": int(draft_model.mask_token_id),
            "loaded_gpu_memory": draft_memory_after_load,
        },
        "workload": {
            "prompt": args.prompt,
            "prompt_token_ids": [int(token) for token in prompt_ids_cpu[0].tolist()],
            "prompt_token_count": prompt_length,
            "target_next_token_id": next_token_id,
            "target_next_token_text": next_token_text,
            "real_target_hidden_states_shape": target_hidden_shape,
            "real_target_hidden_states_dtype_on_host": target_hidden_dtype,
            "repeated_prompt_for_batch_scaling": True,
            "batch_sizes": batch_sizes,
            "warmup_iterations": args.warmup,
            "measured_iterations": args.iterations,
            "seed": args.seed,
            "draft_proposal_path": (
                "forward_dspark_draft_block + model.compute_logits + "
                "model.sample_draft_tokens (greedy, including Markov head) + confidence head + "
                "full-block verify_input_ids + draft_probs=logits_to_probs(corrected_logits, temperature=0.0)"
            ),
            "confidence_threshold": 0.0,
            "confidence_threshold_scope": "zero threshold; full block always retained",
        },
        "deterministic_output_check": deterministic_check,
        "results": measurements,
    }
    return result


def main() -> int:
    p = parser()
    args = p.parse_args()
    try:
        result = run(args)
    except Exception as exc:
        p.error(f"real-model run failed: {exc}")
    rendered = json.dumps(result, indent=2, sort_keys=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    print(f"\nSaved real-model results: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
