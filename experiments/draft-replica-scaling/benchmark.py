#!/usr/bin/env python3
"""Single-GPU draft-forward benchmark for the replica scaling experiment.

This program intentionally uses exactly one visible CUDA device (cuda:0).
It measures model forward passes for a sweep of input batch sizes. It does
not measure cross-GPU concurrency or end-to-end speculative decoding.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def parse_batch_sizes(value: str) -> list[int]:
    try:
        sizes = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("batch sizes must be comma-separated integers") from exc
    if not sizes or any(size < 1 for size in sizes):
        raise argparse.ArgumentTypeError("batch sizes must all be positive")
    if len(set(sizes)) != len(sizes):
        raise argparse.ArgumentTypeError("batch sizes must not contain duplicates")
    return sizes


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", help="optional Hugging Face model ID or local checkpoint")
    parser.add_argument("--batch-sizes", type=parse_batch_sizes, default=parse_batch_sizes("1,2,4,8"))
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--dtype", choices=("auto", "float32", "float16", "bfloat16"), default="auto")
    parser.add_argument("--vocab-size", type=int, default=8192, help="synthetic model only")
    parser.add_argument("--hidden-size", type=int, default=256, help="synthetic model only")
    parser.add_argument("--layers", type=int, default=2, help="synthetic model only")
    parser.add_argument("--heads", type=int, default=4, help="synthetic model only")
    parser.add_argument("--output", type=Path, default=Path("results.json"))
    parser.add_argument(
        "--allow-cpu-smoke-test",
        action="store_true",
        help="permit a CPU-only harness smoke test; it is not GPU performance evidence",
    )
    return parser


def dtype_for(torch: Any, name: str, device: Any) -> Any:
    if name == "float32":
        return torch.float32
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    return torch.float16 if device.type == "cuda" else torch.float32


def build_model(torch: Any, args: argparse.Namespace, device: Any, dtype: Any) -> tuple[Any, str]:
    if args.checkpoint:
        try:
            from transformers import AutoModelForCausalLM
        except ImportError as exc:
            raise RuntimeError("--checkpoint requires the `transformers` package") from exc
        model = AutoModelForCausalLM.from_pretrained(
            args.checkpoint,
            torch_dtype=dtype,
            trust_remote_code=False,
        )
        model.eval().to(device)
        return model, args.checkpoint

    if args.hidden_size % args.heads:
        raise ValueError("--hidden-size must be divisible by --heads")

    class SyntheticCausalLM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embedding = torch.nn.Embedding(args.vocab_size, args.hidden_size)
            layer = torch.nn.TransformerEncoderLayer(
                d_model=args.hidden_size,
                nhead=args.heads,
                dim_feedforward=4 * args.hidden_size,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = torch.nn.TransformerEncoder(layer, num_layers=args.layers, enable_nested_tensor=False)
            self.norm = torch.nn.LayerNorm(args.hidden_size)
            self.lm_head = torch.nn.Linear(args.hidden_size, args.vocab_size, bias=False)
            mask = torch.triu(
                torch.ones(args.sequence_length, args.sequence_length, dtype=torch.bool), diagonal=1
            )
            self.register_buffer("causal_mask", mask, persistent=False)

        def forward(self, input_ids: Any) -> Any:
            x = self.embedding(input_ids)
            x = self.encoder(x, mask=self.causal_mask[: x.shape[1], : x.shape[1]])
            return self.lm_head(self.norm(x))

    model = SyntheticCausalLM().to(device=device, dtype=dtype).eval()
    return model, f"synthetic-random-init(vocab={args.vocab_size},hidden={args.hidden_size},layers={args.layers},heads={args.heads})"


def get_logits(model: Any, input_ids: Any) -> Any:
    output = model(input_ids=input_ids, use_cache=False) if hasattr(model, "config") else model(input_ids)
    if hasattr(output, "logits"):
        return output.logits
    if isinstance(output, (tuple, list)):
        return output[0]
    return output


def quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, math.ceil(q * len(ordered)) - 1))
    return ordered[index]


def run(args: argparse.Namespace) -> dict[str, Any]:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required; install the CUDA-enabled build on the Raptor node") from exc

    if args.sequence_length < 1 or args.warmup < 0 or args.iterations < 1:
        raise ValueError("sequence length and iterations must be positive; warmup cannot be negative")
    if min(args.vocab_size, args.hidden_size, args.layers, args.heads) < 1:
        raise ValueError("synthetic model dimensions must be positive")

    cuda_available = torch.cuda.is_available()
    if cuda_available:
        visible_count = torch.cuda.device_count()
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
    elif args.allow_cpu_smoke_test:
        visible_count = 0
        device = torch.device("cpu")
    else:
        raise RuntimeError("CUDA is unavailable; use --allow-cpu-smoke-test only for harness validation")

    torch.manual_seed(args.seed)
    if cuda_available:
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = False
    dtype = dtype_for(torch, args.dtype, device)
    model, model_description = build_model(torch, args, device, dtype)

    def synchronize() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    gpu_metadata: dict[str, Any] = {
        "torch_version": torch.__version__,
        "cuda_runtime_version": torch.version.cuda,
        "device": str(device),
        "visible_cuda_device_count": visible_count,
        "active_cuda_devices": 1 if device.type == "cuda" else 0,
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        gpu_metadata.update(
            {
                "gpu_name": props.name,
                "gpu_total_memory_bytes": props.total_memory,
                "gpu_compute_capability": f"{props.major}.{props.minor}",
            }
        )

    results: list[dict[str, Any]] = []
    deterministic_check: dict[str, Any] | None = None
    for batch_size in args.batch_sizes:
        generator = torch.Generator(device="cpu").manual_seed(args.seed + batch_size)
        input_ids = torch.randint(
            low=0,
            high=args.vocab_size if not args.checkpoint else int(getattr(model.config, "vocab_size", args.vocab_size)),
            size=(batch_size, args.sequence_length),
            generator=generator,
            dtype=torch.long,
        ).to(device)

        with torch.inference_mode():
            for _ in range(args.warmup):
                warmup_output = get_logits(model, input_ids)
                del warmup_output
            synchronize()

            if deterministic_check is None:
                first_logits = get_logits(model, input_ids).detach()
                synchronize()
                sample_count = min(4096, first_logits.numel())
                sample_indices = torch.linspace(
                    0,
                    first_logits.numel() - 1,
                    steps=sample_count,
                    dtype=torch.float64,
                    device="cpu",
                ).to(torch.long).to(device)
                first_sample = first_logits.reshape(-1).index_select(0, sample_indices).float().cpu()
                del first_logits
                second_logits = get_logits(model, input_ids).detach()
                synchronize()
                second_sample = second_logits.reshape(-1).index_select(0, sample_indices).float().cpu()
                del second_logits
                max_diff = float((first_sample - second_sample).abs().max().item())
                same = bool(torch.allclose(first_sample, second_sample, rtol=1e-4, atol=1e-4))
                deterministic_check = {
                    "passed": same,
                    "checked_values": sample_count,
                    "scope": "uniformly_spaced_sample_of_logits",
                    "max_abs_difference": max_diff,
                }
                if not same:
                    raise RuntimeError(f"repeated inference differed (max_abs_difference={max_diff})")

            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            latencies: list[float] = []
            for _ in range(args.iterations):
                synchronize()
                start = time.perf_counter()
                logits = get_logits(model, input_ids)
                synchronize()
                latencies.append(time.perf_counter() - start)
                del logits

        mean_s = statistics.fmean(latencies)
        prompt_tokens = batch_size * args.sequence_length
        entry: dict[str, Any] = {
            "batch_size": batch_size,
            "sequence_length": args.sequence_length,
            "prompt_tokens_per_iteration": prompt_tokens,
            "iterations": args.iterations,
            "latency_seconds": {
                "mean": mean_s,
                "p50": quantile(latencies, 0.50),
                "p90": quantile(latencies, 0.90),
                "min": min(latencies),
                "max": max(latencies),
            },
            "prompt_tokens_per_second": prompt_tokens / mean_s,
            "requests_per_second": batch_size / mean_s,
        }
        if device.type == "cuda":
            entry["memory_bytes"] = {
                "allocated_after_run": torch.cuda.memory_allocated(device),
                "reserved_after_run": torch.cuda.memory_reserved(device),
                "peak_allocated": torch.cuda.max_memory_allocated(device),
                "peak_reserved": torch.cuda.max_memory_reserved(device),
            }
        results.append(entry)

    if device.type == "cuda":
        evidence_type = "gpu_checkpoint_benchmark" if args.checkpoint else "gpu_synthetic_harness_smoke_test"
        claims = (
            "Generic causal-LM full-sequence forward only (KV cache disabled); not the DFlash/DSpark draft loop. "
            "No cross-GPU speedup or end-to-end speculative-decoding claim."
        )
    else:
        evidence_type = "cpu_checkpoint_harness_smoke_test" if args.checkpoint else "cpu_harness_smoke_test"
        claims = (
            "CPU-only generic causal-LM full-sequence forward validation (KV cache disabled); "
            "not the DFlash/DSpark draft loop, with no GPU performance, cross-GPU speedup, "
            "or end-to-end speculative-decoding claim."
        )

    return {
        "experiment": "causal_lm_forward_batch_scaling",
        "run_kind": "synthetic_causal_lm_forward_harness_smoke_test" if not args.checkpoint else "generic_causal_lm_forward_benchmark",
        "evidence_type": evidence_type,
        "single_gpu_performance_evidence": device.type == "cuda",
        "workload_scope": "full_sequence_causal_lm_forward_no_kv_cache_no_draft_generation",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model": model_description,
        "dtype": str(dtype).replace("torch.", ""),
        "seed": args.seed,
        "warmup_iterations": args.warmup,
        "multi_gpu_concurrency_tested": False,
        "claims": claims,
        "deterministic_output_check": deterministic_check,
        "system": gpu_metadata,
        "results": results,
    }


def main() -> int:
    parser = make_parser()
    args = parser.parse_args()
    try:
        result = run(args)
    except Exception as exc:
        parser.error(str(exc))
    rendered = json.dumps(result, indent=2, sort_keys=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    print(f"\nSaved JSON: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
