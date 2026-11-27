# Independent draft replica experiment

## Real-model preflight: completed

The official `Qwen/Qwen3-8B` target and `deepseek-ai/dspark_qwen3_8b_block7` drafter were downloaded on Raptor and run on one RTX 5090 Laptop GPU. The full-block DSpark proposal at batch 8 averaged **12.576 ms** (about **4,453 proposed tokens/s**) with peak allocated memory of **4.557 GiB**. The deterministic output check passed.

See [PLAN.md](PLAN.md), [REAL_MODEL_BENCHMARK.md](REAL_MODEL_BENCHMARK.md), [REAL_MODEL_RUN_LOG.md](REAL_MODEL_RUN_LOG.md), and [real-dspark-results.json](real-dspark-results.json). The benchmark source is [real_dspark_block_bench.py](real_dspark_block_bench.py).

This is a single-GPU baseline. It does not establish multi-GPU replica scaling, target verification, or end-to-end speculative-decoding performance.

## Four-GPU cluster phase: prepared, not launched

The real four-GPU RunPod setup is prepared. Review the cost and approve in [PAYMENT_ORDER.md](PAYMENT_ORDER.md); follow [CLUSTER_RUN_GUIDE.md](CLUSTER_RUN_GUIDE.md) to deploy and run the benchmark. It compares one TP=1 draft replica processing 24 rows with three concurrent TP=1 replicas processing 8 disjoint rows each, while the real target remains resident on GPU 0. It uses real checkpoints and has no mock or synthetic fallback.

## Earlier generic harness

`benchmark.py`, `cpu-smoke.json`, and `gpu-smoke.json` were created for harness validation. They use a synthetic random model or a generic causal-LM forward and are not evidence for the real DSpark result above. The Raptor harness run details are in [RUN_LOG.md](RUN_LOG.md).
