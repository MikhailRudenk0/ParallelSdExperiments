# Review notes

Two independent agents reviewed the plan, benchmark implementation, and recorded evidence.

## Findings and fixes

- The original Phase 1 plan mentioned running two serial copies on one GPU, but the script had no such mode. Removed that step; it was not needed for the baseline.
- The benchmark uses a generic causal-LM full-sequence forward with KV cache disabled. It does not call DFlash/DSpark's draft interface or generate draft tokens. Added this limit to the plan, README, JSON workload scope, and claims.
- Peak-memory measurements and warmup could retain full logits outputs across forwards. The script now releases each warmup/timed output and compares at most 4096 uniformly spaced logits copied to CPU before starting the second consistency-check forward.
- Refreshed the CPU smoke JSON after the output schema and memory-handling changes. Its experiment label now describes generic causal-LM forward batch scaling rather than claiming a GPU run.

## Final review status

The follow-up reviews confirmed the JSON matches the current script, the sampled deterministic check avoids holding two full GPU logits outputs at once, and the CPU result makes no GPU performance claim. A later review confirmed the Raptor GPU JSON matches the current script and recorded Docker command. No material review finding remains in the implemented harness or its recorded smoke results.

The initial direct SSH alias timed out, but the Raptor GPU smoke test was subsequently run through Raptor's own relay. It used one RTX 5090 and a synthetic causal-LM forward workload; it did not test multi-GPU concurrency or actual DFlash/DSpark drafter throughput. The local Docker image digest was not captured, which limits exact environment reproduction. See [RUN_LOG.md](RUN_LOG.md).
