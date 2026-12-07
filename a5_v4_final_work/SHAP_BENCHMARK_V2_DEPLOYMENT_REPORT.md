# SHAP validation benchmark v2 — deployment staging report

Status: local staging prepared and checked; **benchmark approval is PENDING**. No Kaggle upload or benchmark execution has been performed. FINAL remains PENDING. The team decision identifies scope and roles but supplies no authenticated approval, reviewer identity details, UTC approval time or reference.

## Frozen identities and verification

The existing protocol SHA256 is `ff00a079b335a3f95d0c4483eea9b192834f958dea30f06c03b926781bb163a6`; the original source ZIP and decoded staged Base64 both hash to `18255c24c331eee36e789a5dc80e96a3c3d2885b716f5917df9cf541030aa981`. The staged Base64 and notebook are byte-identical to v2; notebook SHA256 `e52f502b7ba6bc62bdbee17cceab8eda4679abe5e6bf83e02a917ca359ab309f`.

`python3 shap_benchmark_v2_deployment/verify_deployment.py` passed: deployment inventory and membership, ZIP member hashes, protocol, runtime paths, approval schema and pending fail-closed behavior, all 18 combinations, and compilation of every notebook code cell. A separate `--require-approved` check rejected the pending record. The staged `SHA256SUMS` digest is `06fc4a4610347616051796ea2c9c41d010a14cb81f32b6292888598bbc19855b`; it changes after genuine approval or runtime changes. These are local checks, not provider attestation.

Hashes of reused local inputs: canonical CSV `19f367e3e3350768f0c144c5d73ee5b355f67a57eaaa86ca7bd8aec594d8b1d0`; M0 Base64 `b35616ba3b9dfc06e3f92f983feac45eb00b2fd3bdebdcc36f8898595f54f689`; M5 revised ZIP `b0073a91de0f841b43679aedcf98d0c8b7ce097eb855b594f756536789f90ada`. No model, held-out record, target or benchmark was processed.

## Staging files and Kaggle inputs

- Upload contents of `shap_benchmark_v2_deployment/source_dataset/` to proposed `humanormalife/uet-diabetes-a5-v4-shap-benchmark-v2`.
- After authentic approval, upload contents of `shap_benchmark_v2_deployment/runtime_dataset/` to proposed `humanormalife/uet-diabetes-a5-v4-shap-benchmark-runtime-v2`.
- Import `shap_benchmark_v2_deployment/A5_V4_SHAP_Validation_Benchmark_v2_Kaggle.ipynb`; no code cells were modified.
- Reuse and attach `humanormalife/uet-diabetes-v3-m5-revised`, `humanormalife/uet-diabetes-a5-v4-m0-byte-preserved`, and `alexteboul/diabetes-health-indicators-dataset`.

The slugs and mounts are proposed; current provider state and actual mount paths are unverified. Exactly one runtime JSON and one discoverable verified M5 input are required. If mounts differ, update the external config and independently verify paths; keep the notebook unchanged. The deployment README has exact file paths, configuration and commands.

## Approval and custody

`shap_benchmark_v2_deployment/runtime_dataset/benchmark_approval.json` is PENDING and uses the exact `A5_V4_SHAP_BENCHMARK_APPROVAL_2` schema with protocol, both models, counts, seeds, budgets and null limits. Ngân's authenticated reviewer identity, UTC approval time, reference, output custody and access restrictions remain missing. The status and selection-rule approval must reflect authentic review. Hưng is operator and original output custodian; Ngân independently reviews; Thành integrates and Phong synthesizes. Row-level artifacts stay private and access controlled. Benchmark approval does not authorize FINAL.

After authenticated review and replacing the pending record, run `python3 refresh_checksums_after_approval.py` and `python3 verify_deployment.py --require-approved` inside the deployment directory. These validate syntax and staging integrity, not human authenticity. Preserve each retry's logs and reason and follow the stricter retry policy.

## Run output and verification

The notebook creates unique `/kaggle/working/m5_<timestamp>_<uuid>/benchmark_output/` and sibling `output_size_sidecar.json`. Preserve the recursive inventory digest, output directory, sidecar, logs and notebook/session/image provenance and quotas where available in private custody. The README contains an independent verifier invocation using the run's `venv_frozen.<id>/bin/python`, `benchmark_source/benchmark_verify.py`, output path and trusted source SHA `18255c24c331eee36e789a5dc80e96a3c3d2885b716f5917df9cf541030aa981`.

The 20-row study cannot establish full-production LIME capacity. Time, memory and output quotas are separate and unknown when unavailable; required 20% headroom and production policy remain subject to review. No real-model benchmark, A4 retraining, M0 replay, held-out scoring or FINAL execution occurred.
