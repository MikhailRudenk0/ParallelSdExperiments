# Real DSpark drafter scaling experiment

## Question

Can independent TP=1 DSpark drafter replicas process disjoint request batches on separate GPUs with higher aggregate draft throughput than one replica processing the combined batch? This single-GPU phase first establishes real-model latency and memory baselines before renting a multi-GPU cluster.

## Models and implementation

- Target: `Qwen/Qwen3-8B`.
- DSpark drafter: `deepseek-ai/dspark_qwen3_8b_block7`.
- Draft path: DeepSpec's `Qwen3DSparkModel` and `forward_dspark_draft_block` implementation from the local `repos/DeepSpec` checkout.
- Both checkpoints must be the real published weights. This experiment must not substitute random weights, mocked outputs, or synthetic workloads for the model run.

The drafter is a separate 5-layer checkpoint, not another copy of the 8B target. Its published configuration uses block size 7 and target hidden-state layers `[1, 9, 17, 25, 33]`.

## Phase 1: real single-GPU preflight on Raptor

**Status: complete.** The real pair loaded and ran on Raptor's RTX 5090 Laptop GPU. Batch 8 proposal latency averaged 12.576 ms, throughput was 4,453 proposed tokens/s, and peak allocated memory was 4.557 GiB. The full record is in [REAL_MODEL_RUN_LOG.md](REAL_MODEL_RUN_LOG.md) and [real-dspark-results.json](real-dspark-results.json).

1. Download both checkpoints into a persistent Raptor Hugging Face cache.
2. Run real target prefill for one natural-language prompt duplicated to batch 8. Extract the configured target hidden states and greedy next token, then offload those activations to host RAM and release the target model.
3. Load the real DSpark checkpoint and run its first draft block at batch sizes 1, 2, 4, and 8 on one GPU. Include the Markov head, confidence logits, verification input IDs, and zero-temperature draft probabilities in the proposal timing.
4. Record the checkpoint revisions, GPU/software details, context length, target-prefill time and memory, per-batch draft latency/throughput, proposal tensor sizes, and peak GPU memory.

This phase checks compatibility and whether the actual workload fits on one GPU. It does not test concurrent GPUs, target verification, or end-to-end speculative decoding. No single-GPU result can establish multi-GPU speedup.

Run instructions are in [REAL_MODEL_BENCHMARK.md](REAL_MODEL_BENCHMARK.md). The script fails if CUDA is unavailable or more than one GPU is visible; it has no CPU or synthetic fallback.

## Phase 2: real four-GPU replica scaling

**Prepared; awaiting cluster launch approval.** The launch order and run instructions are in [PAYMENT_ORDER.md](PAYMENT_ORDER.md) and [CLUSTER_RUN_GUIDE.md](CLUSTER_RUN_GUIDE.md). The runnable benchmark is [real_dspark_4gpu_bench.py](real_dspark_4gpu_bench.py).

Use one four-GPU host with four RTX 5090s, not a multi-node cluster:

- GPU 0: load the real Qwen3-8B target, compute target context states for 24 batch rows in small prefill chunks, and keep the target resident.
- GPUs 1-3: run TP=1 copies of the real DSpark drafter.
- Baseline: one draft replica processes all 24 rows; the other draft GPUs do no draft computation.
- Parallel: three replicas process disjoint slices of 8 rows at the same time.

Both phases process the same 24 rows per iteration and use the same real model revisions, prompt, BF16/SDPA configuration, draft block, and proposal outputs. Target-hidden host-to-GPU copies are timed separately; aggregate proposal throughput excludes that transfer. The benchmark records per-GPU memory, per-replica proposal timing, coordinator wall time, and whether deterministic proposals match row by row. A separate `nvidia-smi` sampler records utilization and power. This measures draft throughput, not target verification, end-to-end decoding, or production acceptance rate.

The tested model commits are pinned to the revisions already run on Raptor. No mock model or synthetic output is used. The cluster run is not started and no cloud resources are allocated until approved.

## Existing synthetic artifacts

`benchmark.py`, `cpu-smoke.json`, and `gpu-smoke.json` are preserved from earlier harness validation. They use a generic workload and are not evidence for this real-model experiment. Do not use them to answer the model performance question.

## Deliverables and decision

- The real-model run log, machine-readable JSON, and raw Raptor output are saved in this directory.
- Code and methodology reviews found no remaining material issue; see the run and benchmark records for scope limits.
- The target prefill and DSpark draft block both ran on one 24-GB Raptor GPU sequentially; target weights were freed before loading the drafter. The measured drafter peak was 4.557 GiB, which supports trying two independent replicas on separate GPUs. Proceed to Phase 2 if that comparison is needed before renting a larger cluster.
