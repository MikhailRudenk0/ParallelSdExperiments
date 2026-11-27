# Run log

## Raptor GPU smoke test

Pignity's initial SSH attempt failed before the SSH banner because the workstation relay was no longer running. Raptor now maintains its own SSH relay to Pignity, and the project account used that relay to copy and run the current benchmark.

The run used an RTX 5090 Laptop GPU, driver 595.91.07, PyTorch 2.8.0+cu128, CUDA 12.8, and float16. The benchmark passed its sampled repeatability check with a maximum absolute difference of 0.0. It reported latency, throughput, and allocated and reserved CUDA memory for every batch size. Raw results are in [gpu-smoke.json](gpu-smoke.json).

On Raptor, with the directory containing the staged `benchmark.py` as the current directory, the run command was:

```bash
docker run --rm --pull never --network none --gpus device=0 \
  --user "$(id -u):$(id -g)" --volume "$PWD:/work" --workdir /work \
  --env CUDA_VISIBLE_DEVICES=0 --entrypoint python3 acs-triton-inference:gpu \
  benchmark.py --batch-sizes 1,2,4,8 --sequence-length 128 \
  --warmup 5 --iterations 20 --output gpu-smoke.json
```

The image used the local mutable tag `acs-triton-inference:gpu` with `--pull never`; its image ID/digest was not captured. CUDA and PyTorch versions are recorded in the JSON, but exact container-image reproduction requires recording the image digest on a future run.

The workload was a synthetic full-sequence causal LM forward with KV cache disabled. Drafter throughput, end-to-end speculative decoding, and scaling across physical GPUs remain unmeasured.

## CPU harness smoke test

The benchmark was run with a temporary CPU-only PyTorch 2.15.0 environment under `/tmp`; no package or environment files were added to the project. The run checked synthetic model construction, repeated-output consistency, batch sweep, timing, JSON emission, and explicit labeling that no GPU performance was measured.

Exact command:

```bash
/tmp/draft-replica-cpu-venv/bin/python experiments/draft-replica-scaling/benchmark.py \
  --allow-cpu-smoke-test \
  --batch-sizes 1,2 \
  --sequence-length 8 \
  --warmup 1 \
  --iterations 2 \
  --hidden-size 16 \
  --heads 4 \
  --layers 1 \
  --vocab-size 64 \
  --output experiments/draft-replica-scaling/cpu-smoke.json
```

Result: exit code 0; the deterministic check passed for 512 uniformly spaced logits with max absolute difference `0.0`; JSON reports device `cpu`, `active_cuda_devices: 0`, `single_gpu_performance_evidence: false`, and `multi_gpu_concurrency_tested: false`. The two batch sizes completed and results are in [cpu-smoke.json](cpu-smoke.json). Their timing values are only CPU smoke-test output and are not performance evidence.

## Review and corrections

Two independent reviews checked methodology, code, and evidence labels. The plan and output now state that this is a generic causal-LM full-sequence forward benchmark with KV cache disabled, not the DFlash/DSpark draft loop; the unimplemented serialized-two-copy step was removed from Phase 1. GPU logits are released between warmup/timed passes, and the determinism check copies a bounded sample to CPU before running the second forward, so it does not keep two full GPU outputs live. The CPU smoke command was rerun after these changes and its JSON artifact was refreshed.

Reviewers found no remaining material issue in the current generic harness or GPU smoke artifact. The Raptor synthetic GPU smoke run is complete via the relay described above. The real DSpark Qwen3-8B pair has since been measured separately; see [REAL_MODEL_RUN_LOG.md](REAL_MODEL_RUN_LOG.md). The two-GPU comparison remains unmeasured.

The file also passed:

```bash
python3 -m py_compile experiments/draft-replica-scaling/benchmark.py
python3 experiments/draft-replica-scaling/benchmark.py --help
```
