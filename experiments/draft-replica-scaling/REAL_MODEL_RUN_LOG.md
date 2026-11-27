# Real-model Raptor run log

## Result

**Completed successfully on 2026-11-23.** The real target and official DSpark draft checkpoint were downloaded to Raptor and run on its single RTX 5090 Laptop GPU. No mock model or synthetic output was used in this run.

Models and resolved Hugging Face revisions:

- Target `Qwen/Qwen3-8B`: `b968826d9c46dd6066d109eabc6255188de91218`
- Draft `deepseek-ai/dspark_qwen3_8b_block7`: `03326e5043815da1f81b109078b2889737c26017`

The Raptor HF cache remains at `/home/danek/.cache/hf-dspark` (about 23 GB total: target 19 GB, draft 4.5 GB). The project and result were staged under `/home/danek/dspark-real-bench`.

## Environment and workload

- Host: `mike-RAPTOR-X18`; NVIDIA GeForce RTX 5090 Laptop GPU, compute capability 12.0. The benchmark's PyTorch device properties report 25,148,850,176 bytes total (23.42 GiB); host `nvidia-smi` reports 24,463 MiB.
- Driver 595.91.07; CUDA runtime 12.8.
- Container: `acs-triton-inference:gpu`, image ID `sha256:fb4cdac31c8e4e9544e020eed858bd3a0ed21c271807f1a718d0a768ac97d139`.
- Python 3.12; PyTorch 2.8.0+cu128; Transformers 5.10.2; NumPy 2.4.4; BF16 and SDPA.
- DeepSpec source revision: `005e03b81cec38b7da6399833d609ee89a2587f2`.
- Prompt length: 139 tokens. The target processed batch 8, and the drafter was measured at batches 1, 2, 4, and 8.
- Five warmups and 20 measured iterations for each draft batch size. Greedy decoding, block size 7, confidence threshold 0 (retain the full block).

The target batch-8 prefill, hidden-state extraction, and GPU-to-host copy took 0.5435 s combined. Its peak allocated memory was 16,821,646,848 bytes (15.67 GiB). The selected hidden tensor was `[8, 139, 20480]` in BF16. After freeing the target, allocated GPU memory fell to 8.1 MiB. Loading the DSpark draft used 4,753,505,280 bytes (4.43 GiB).

## Draft measurements

Proposal latency includes the DSpark block, logits, greedy Markov sampling, confidence logits, verification input IDs, and the full one-hot `draft_probs` tensor. Host-staged target-hidden copy back to the draft GPU is measured separately and excluded from proposal latency.

| Batch | Backbone mean (ms) | Proposal mean (ms) | Proposal p90 (ms) | Hidden H2D (ms) | Requests/s | Proposed tokens/s | Peak allocated (GiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.737 | 6.304 | 6.317 | 0.791 | 158.6 | 1,110.4 | 4.443 |
| 2 | 4.707 | 6.975 | 6.981 | 1.645 | 286.7 | 2,007.2 | 4.459 |
| 4 | 6.804 | 9.491 | 9.510 | 3.311 | 421.5 | 2,950.3 | 4.495 |
| 8 | 9.762 | 12.576 | 12.617 | 6.008 | 636.1 | 4,453.0 | 4.557 |

The deterministic check passed: sampled tokens, verification IDs, probability argmaxes, and confidence outputs matched across repeated runs; maximum confidence difference was zero.

## Files and limits

- [real-dspark-results.json](real-dspark-results.json) contains the complete machine-readable measurements, token IDs, model revisions, memory values, and device information.
- [raptor-run.log](raptor-run.log) contains the benchmark's full stdout JSON and completion line.
- [real_dspark_block_bench.py](real_dspark_block_bench.py) is the benchmark source.

This establishes that this real target and draft pair load and run sequentially on one 24-GB GPU, and provides single-GPU batch-scaling measurements. It does not test target verification, concurrent drafters, direct GPU-to-GPU transfer, or multi-GPU scaling. The test used PyTorch 2.8.0+cu128 from the available Raptor image; DeepSpec's requirements file pins PyTorch 2.9.1, so retain that stack difference when comparing with a production deployment.
