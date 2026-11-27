# Draft-replica experiment

## Hypothesis

During target verification, a TP group may occupy several GPUs while a dense drafter is configured with TP=1. Instead of making one drafter use TP, place independent drafter replicas on separate GPUs and run them concurrently.

There are two different experiments:

1. **Same requests on every replica.** Each drafter proposes a candidate continuation for the same requests. Different useful proposals require different drafter weights or sampling randomness. Identical deterministic replicas return the same proposal, so that only duplicates work. To benefit, the verifier must check the combined proposals as a tree (or another multi-candidate structure).
2. **Disjoint requests per replica.** Split the request batch across replicas. This can increase draft throughput; it does not make an individual request's draft pass faster. If drafter time is dominated by weight reads, two replicas each handling half the requests may finish in roughly the time one replica needs for the full batch, subject to utilization, communication, and memory limits.

## Can one GPU test it?

No, not the central claim. One GPU can test a single drafter's latency, batch scaling, memory use, and proposal correctness. It cannot show two independent GPUs executing drafter forwards concurrently without sharing compute and memory bandwidth. Running two CUDA streams or two model copies on one GPU is not a substitute.

The minimum useful hardware test is **two physical GPUs**. Eight GPUs are needed only to validate the final eight-GPU topology. A raw PyTorch/CUDA harness is enough for the first test; vLLM is not needed to measure concurrent draft forwards. Synthetic target hidden states can isolate the drafter, followed by a real target/verifier test if the isolated result is promising.

## Test sequence

1. **Single-GPU baseline:** run one drafter on batch size `B`; record draft latency, memory, and proposals.
2. **Two replicas, same requests:** load one drafter copy per GPU, broadcast the same inputs, and launch both forwards together. Verify both outputs are produced concurrently. With identical deterministic copies, expect duplicate proposals; this is a concurrency check, not a speedup result.
3. **Two replicas, split requests:** compare one GPU processing `2B` requests with two GPUs processing `B` requests each. Measure wall-clock latency and aggregate requests/tokens per second.
4. **Useful same-request test:** use two distinct drafters to propose alternatives for each request, combine the candidates into a tree, and verify that tree with the target. Compare end-to-end accepted tokens per second and latency against one drafter. This requires a tree-capable verifier; stock vLLM DSpark config exposes one drafter and does not perform this combination automatically.

For timing, warm up first, synchronize both devices before starting and after both forwards finish, and measure wall-clock time around a barrier-synchronized launch. Also record per-GPU utilization and peak memory. Compare end-to-end target verification cost, not just draft latency.

## Decision

Do the two-GPU isolated test first. Proceed to a tree-verification prototype only if distinct draft proposals are generated concurrently and the extra candidates improve end-to-end throughput. Rent eight GPUs only after that result; two GPUs are sufficient to test the core scaling and concurrency claims.
