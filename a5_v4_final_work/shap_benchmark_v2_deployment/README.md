# SHAP benchmark v2 — Kaggle staging, approval pending

**Do not run yet.** The staged approval is `PENDING` and the bundled validator rejects it. This deployment does not authorize FINAL. Ngân must independently approve the exact protocol, models and selection rule and provide an authentic record including reviewer identity, UTC approval timestamp, reference, output custody and access restrictions. The prompt supplies role assignments but no authenticated approval. Hưng operates the benchmark and retains original outputs; Ngân independently reviews; Thành integrates; Phong synthesizes. Keep row-level outputs private and access controlled.

## Upload layout

1. Upload the **contents** of `source_dataset/` as the proposed private dataset `humanormalife/uet-diabetes-a5-v4-shap-benchmark-v2`. It contains `A5_V4_SHAP_Validation_Benchmark_v2_Source.zip.base64.txt`, preserving exact original bytes.
2. After authentic approval, upload the **contents** of `runtime_dataset/` as the proposed private dataset `humanormalife/uet-diabetes-a5-v4-shap-benchmark-runtime-v2`. It contains `shap_benchmark_runtime.json` and `benchmark_approval.json`. The current approval is only a pending record; replace it with the authentic reviewed record under that exact filename before upload. Do not overwrite a historical evidence artifact.
3. Import `A5_V4_SHAP_Validation_Benchmark_v2_Kaggle.ipynb` as the Kaggle notebook without changing its code cells. Attach both datasets above and existing datasets `humanormalife/uet-diabetes-v3-m5-revised`, `humanormalife/uet-diabetes-a5-v4-m0-byte-preserved`, and `alexteboul/diabetes-health-indicators-dataset`.

Dataset slugs and `/kaggle/input/datasets/...` mounts are configured expectations, not proof of upload or current provider paths. The staged runtime JSON gives all four complete paths and both models. Verify mounted filenames and exact paths in Kaggle; if mounts differ, update only the runtime JSON and refresh staging checksums. The M5 input is discovered by its verified manifest or bundle name; exactly one match is required. The notebook discovers exactly one runtime JSON. Its original `KAGGLE_CONTEXT` fields remain null; preserve actual provider notebook/version, session/image and applicable time, memory and output limits in a separate custody record when known. No notebook code-cell modification is required.

## Approval and checks

The validator requires schema `A5_V4_SHAP_BENCHMARK_APPROVAL_2`, `APPROVED`, exact protocol digest, both models, counts, budgets and seeds, matching data scope, `selection_rule_approved: true`, nonempty reviewer, UTC approval timestamp, reference, custody and restrictions. The timestamp must have UTC offset zero. Limits can remain null if unknown. Form validity does not authenticate a reviewer. Ngân's actual approval must be independently obtained and preserved; a benchmark approval is not FINAL authorization.

Current read-only pre-upload check, from this directory:

```
python3 verify_deployment.py
```

After placing the authentic approval at `runtime_dataset/benchmark_approval.json`, refresh the staging inventory and require an approved schema:

```
python3 refresh_checksums_after_approval.py
python3 verify_deployment.py --require-approved
```

The refresh refuses a record that fails the exact bundled validator. It does not verify the human signature or authority; that independent review remains required. If a mounted path must be changed, make that change before refreshing. The provided verifier checks the proposed exact paths; for a different mount, preserve the updated config, independently check it against the actual mounted files, and adapt the staging check accordingly.

## Execution and evidence

After approval and attachment review, execute the unchanged notebook in an audited Kaggle session. It creates a unique `/kaggle/working/m5_<timestamp>_<uuid>/benchmark_output/` and a sibling `output_size_sidecar.json`. Completed output contains input identities, approval and protocol, M5 environment/logs, 18 configurations, attribution arrays, feature rankings, per-model summaries, combined decision and resource diagnostics, `SHA256SUMS` and `COMPLETE.json`. A failed run retains partial outputs and logs and must not be labeled complete. Preserve each retry and reason; apply the team's stricter retry rule.

For an independent verifier in the same audited environment, substitute the recorded run root and actual frozen-venv name:

```
/kaggle/working/m5_<timestamp>_<uuid>/venv_frozen.<id>/bin/python \
  /kaggle/working/m5_<timestamp>_<uuid>/benchmark_source/benchmark_verify.py \
  /kaggle/working/m5_<timestamp>_<uuid>/benchmark_output \
  --source-sha256 18255c24c331eee36e789a5dc80e96a3c3d2885b716f5917df9cf541030aa981
```

Preserve the output inventory digest, independent verifier result, notebook provenance, sidecar and any failure logs. Export/download the complete directory and sidecar only to the approved private custody location; do not publish row-level artifacts. The benchmark alone does not measure full-production LIME runtime or establish 20% resource headroom. No held-out scoring, predictive fitting or FINAL execution is included.
