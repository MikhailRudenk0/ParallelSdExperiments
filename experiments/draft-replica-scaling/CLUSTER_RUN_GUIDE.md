# Four-GPU real-model run guide

## Provider and instance

Use a single [RunPod Pod configured for RTX 5090](https://console.runpod.io/deploy?gpu=RTX+5090). Select **4 GPUs on one Pod**. This is one host with four visible devices, not RunPod Instant Clusters, which are multi-node and start at much larger GPU counts.

Set:

| Setting | Value |
| --- | --- |
| Name | `dspark-4gpu-replica-test` |
| GPU | RTX 5090, 4 GPUs |
| Cloud | Secure Cloud |
| Container image | `runpod/pytorch:2.8.0-py3.11-cuda12.8.1-cudnn-devel-ubuntu22.04` |
| Container disk | 50 GB |
| Persistent volume | None |
| SSH | Enabled; expose TCP port 22 |
| Planned runtime | Up to 4 hours; manually terminate/delete the Pod as soon as results are downloaded |

The four-GPU count is supported for Pods by RunPod's CLI. Confirm the final deployment page lists **4 GPUs** and the current rate before submitting it. If RunPod cannot place four RTX 5090s on one host, do not substitute separate single-GPU Pods; stop and revise the test setup.

## Cost limit

The current RunPod rate shown for an RTX 5090 is **$1.39/GPU-hour**. Four GPUs cost **$5.56/hour**. If the Pod is deleted after four hours, compute totals **$22.24**. A 50 GB container disk is billed at the published storage rate; four hours adds about **$0.03**, so the estimated total is **$22.27 before tax**, subject to the rate shown at deployment. The intended run should take about 2–3 hours including setup and model download, or **$11.12–$16.68 plus a few cents of disk charges**. The four-hour limit is a manual stop point; the console launch link does not preconfigure an automatic deletion timer. Delete the Pod once the artifacts are downloaded.

RunPod bills Pods per second and requires at least one hour of credits for the selected configuration to deploy. There is no separate one-time checkout for this rental: charges draw from the account balance. Do not enable auto-recharge for this test. Delete the Pod manually within four hours to stay within the estimate.

## Transfer the prepared package

After the Pod is approved and created, transfer `dspark-4gpu-cluster-package.zip` from the attached bundle to `/workspace` using the SSH host and port displayed by RunPod. For example:

```bash
scp -P <SSH_PORT> dspark-4gpu-cluster-package.zip root@<SSH_HOST>:/workspace/
```

Then connect to the Pod and prepare the pinned environment:

```bash
cd /workspace
unzip -o dspark-4gpu-cluster-package.zip -d /workspace/dspark-cluster-test
git clone https://github.com/deepseek-ai/DeepSpec.git /workspace/DeepSpec
git -C /workspace/DeepSpec checkout --detach 005e03b81cec38b7da6399833d609ee89a2587f2

export HF_HOME=/workspace/hf-cache
export HF_HUB_DISABLE_XET=1
export HF_HUB_DOWNLOAD_TIMEOUT=120
python -m pip install --no-cache-dir \
  transformers==5.10.2 sentencepiece==0.2.1 packaging==26.3 numpy==2.4.4
```

Download both public real checkpoints before the timed benchmark. This also confirms the pinned model revisions resolve while there is still time to fix network or cache issues:

```bash
python -c 'from huggingface_hub import snapshot_download; snapshot_download(repo_id="Qwen/Qwen3-8B", revision="b968826d9c46dd6066d109eabc6255188de91218"); snapshot_download(repo_id="deepseek-ai/dspark_qwen3_8b_block7", revision="03326e5043815da1f81b109078b2889737c26017")'
export HF_HUB_OFFLINE=1
```

The tested Raptor cache held about 23 GB for this model pair. The 50 GB container disk leaves room for the models, image workspace, source, and results without a persistent volume.

## Run and capture utilization

Start the one-second GPU sampler, then run the real-model benchmark:

```bash
cd /workspace/dspark-cluster-test
nvidia-smi --query-gpu=timestamp,index,name,utilization.gpu,memory.used,power.draw --format=csv -l 1 > /workspace/gpu-utilization.csv &
UTIL_PID=$!
python real_dspark_4gpu_bench.py \
  --deepspec-root /workspace/DeepSpec \
  --batch-per-replica 8 \
  --target-prefill-chunk-size 2 \
  --warmup 5 \
  --iterations 100 \
  --output /workspace/real-dspark-4gpu-results.json
kill "$UTIL_PID"
```

The script refuses to run unless exactly four CUDA GPUs are visible. It keeps the target loaded on GPU 0. It runs the baseline on GPU 1 first, then runs the three-replica phase on GPUs 1-3. The baseline leaves GPUs 2 and 3 without a draft model loaded. The target-hidden transfer time is reported separately from proposal throughput. The GPU sampler captures utilization during both measured phases.

Download these results before terminating the Pod:

- `/workspace/real-dspark-4gpu-results.json`
- `/workspace/gpu-utilization.csv`

Then terminate/delete the Pod in RunPod so compute and temporary disk charges stop. The container disk is ephemeral and is erased when the Pod is stopped.

## What the result will answer

The primary comparison is aggregate proposals per second for the same 24 request rows per iteration:

- Baseline: one DSpark replica processes 24 rows.
- Parallel: three independent TP=1 replicas process 8 disjoint rows each.

The JSON contains each phase's wall time and throughput, individual replica latencies, model revisions, proposal-equivalence check, H2D context-transfer times, and per-GPU peak memory. The CSV contains one-second utilization, used memory, and power samples. The benchmark does not run target verification or measure accepted tokens per second.
