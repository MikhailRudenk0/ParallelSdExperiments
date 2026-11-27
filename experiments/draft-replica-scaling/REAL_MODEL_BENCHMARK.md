# Real-model DSpark draft-block benchmark

This benchmark uses the official DeepSpec Qwen3-8B pair and has no random-model fallback:

- Target: `Qwen/Qwen3-8B`
- Draft: `deepseek-ai/dspark_qwen3_8b_block7`
- Draft config: five layers, block size 7, target layers `[1, 9, 17, 25, 33]`
- Precision and attention: BF16 and SDPA

The target processes a natural text prompt, returns the selected target-layer activations and greedy next token, then is unloaded. The real DSpark draft checkpoint runs on that GPU using DeepSpec's `forward_dspark_draft_block` and the batch-capable equivalent of `build_dspark_proposal`: logits, greedy Markov sampling, confidence logits, verification IDs, and `draft_probs=logits_to_probs(corrected_logits, temperature=0.0)`. The confidence threshold is zero, retaining the full seven-token block. The same prompt is repeated to form batches 1, 2, 4, and 8.

## Scope

This is a single-GPU preflight. It does not run target verification, end-to-end speculative decoding, or concurrent multi-GPU replicas. The target prefill, hidden-state extraction, and GPU-to-host copy are captured in one combined wall-time measurement. For each batch, the host-staged hidden-state copy back to the draft GPU is timed separately and excluded from draft proposal latency. This path does not measure direct GPU-to-GPU transfer or communication/computation overlap. Model-load memory is recorded; checkpoint loading duration is not included. Peak allocated memory includes the full `draft_probs` tensor. `proposed_draft_tokens_per_second` counts proposals, not target-accepted tokens.

The actual run and results are recorded in [REAL_MODEL_RUN_LOG.md](REAL_MODEL_RUN_LOG.md), with complete metrics in [real-dspark-results.json](real-dspark-results.json) and the raw output in [raptor-run.log](raptor-run.log).

## Tested Raptor environment

- Image: `acs-triton-inference:gpu`, image ID `sha256:fb4cdac31c8e4e9544e020eed858bd3a0ed21c271807f1a718d0a768ac97d139`.
- GPU: RTX 5090 Laptop, 24 GB; driver 595.91.07; CUDA runtime 12.8.
- Container packages: PyTorch 2.8.0+cu128, Transformers 5.10.2, NumPy 2.4.4, Python 3.12.
- DeepSpec requirements pin PyTorch 2.9.1; the recorded run succeeded with the image's 2.8.0 build.

The image had a malformed global NumPy package record. For the successful run, Python packages were installed in a persistent user site on Raptor and explicitly placed first on `PYTHONPATH`. The commands below reproduce that setup. Use a persistent cache with at least 30 GB free.

## Prepare the Raptor environment

Set these paths from the Raptor project root. The benchmark source should be at `experiments/draft-replica-scaling/real_dspark_block_bench.py`, and the DeepSpec checkout at `repos/DeepSpec`.

```bash
export RAPTOR_GPU_IMAGE=acs-triton-inference:gpu
export HF_CACHE_DIR=/home/danek/.cache/hf-dspark
export PYTHON_USER_DIR=/home/danek/dspark-real-bench/python-user
mkdir -p "$HF_CACHE_DIR" "$PYTHON_USER_DIR"

docker run --rm --pull never --network bridge \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  -v "$PYTHON_USER_DIR:/tmp/.local" \
  --entrypoint bash "$RAPTOR_GPU_IMAGE" \
  -lc 'python3 -m pip install --user --no-cache-dir transformers==5.10.2 sentencepiece==0.2.1 && python3 -m pip install --user --force-reinstall --no-cache-dir packaging==26.3 numpy==2.4.4'
```

## Download both checkpoints on Raptor

This uses the same persistent HF cache as the benchmark. `HF_HUB_DISABLE_XET=1` keeps shard downloads in the mounted cache, and the longer timeout allows slow transfers to resume.

```bash
docker run --rm --pull never --network bridge \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  -e HF_HOME=/hf-cache \
  -e HF_HUB_DISABLE_XET=1 \
  -e HF_HUB_DOWNLOAD_TIMEOUT=120 \
  -v "$PYTHON_USER_DIR:/tmp/.local" \
  -v "$HF_CACHE_DIR:/hf-cache" \
  --entrypoint bash "$RAPTOR_GPU_IMAGE" \
  -lc 'python3 -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id=\"Qwen/Qwen3-8B\", revision=\"main\"); snapshot_download(repo_id=\"deepseek-ai/dspark_qwen3_8b_block7\", revision=\"main\")"'
```

The benchmark records the requested revisions and the resolved commit IDs reported by the loaded model configs. Both checkpoints were downloaded on Raptor; the cache remains at `/home/danek/.cache/hf-dspark`.

## Run on one GPU

From the Raptor project root, with `repos/DeepSpec` and the experiment folder in the mounted project tree:

```bash
docker run --rm --pull never --network bridge --gpus device=0 --ipc=host \
  --user "$(id -u):$(id -g)" \
  -e HOME=/tmp \
  -e HF_HOME=/hf-cache \
  -e HF_HUB_OFFLINE=1 \
  -v "$PYTHON_USER_DIR:/tmp/.local" \
  -v "$HF_CACHE_DIR:/hf-cache" \
  -v "$PWD:/work" \
  -w /work \
  --entrypoint bash "$RAPTOR_GPU_IMAGE" \
  -lc 'export PYTHONPATH=/tmp/.local/lib/python3.12/site-packages:/work/repos/DeepSpec; CUDA_VISIBLE_DEVICES=0 python3 /work/experiments/draft-replica-scaling/real_dspark_block_bench.py --deepspec-root /work/repos/DeepSpec --target-revision main --draft-revision main --batch-sizes 1,2,4,8 --warmup 5 --iterations 20 --output /work/experiments/draft-replica-scaling/real-dspark-results.json'
```

The script refuses to run without CUDA or if it sees more than one visible GPU. It writes JSON only after successfully loading and running both real checkpoints.

## Earlier generic harness artifacts

`benchmark.py`, `cpu-smoke.json`, and `gpu-smoke.json` are separate harness checks. They do not represent this real target/draft pair. In particular, `gpu-smoke.json` uses a synthetic model and is not evidence for this benchmark.
