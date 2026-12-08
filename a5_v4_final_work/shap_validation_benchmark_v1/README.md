# A5 V4 SHAP validation benchmark v1 — execution pending

This package is for a reviewed validation-only study of B3; A3-10 requires explicit additional authorization. It has not been run on Kaggle or with a real model. It does not authorize FINAL, read labels or score held-out observations. It hashes the dataset byte stream for integrity, and uses the split's test **IDs** only to check disjointness; pandas parses only the selected 100 training and 20 validation records and only the 21 feature columns. Output contains row-level IDs and attributions: follow the approved custody and access restrictions.

## Required review before execution

D must independently review this source, exact `benchmark_protocol.json` digest, SHAP rule, sampling, output custody/access and capacity limits; issue an authentic `APPROVED` record based on `BENCHMARK_APPROVAL_TEMPLATE.json` with nonempty reviewer, UTC time, reference, custody, restrictions, `selection_rule_approved: true`, matching digest and exact approved model list. `capacity_limits` may be null: this yields `CAPACITY_DECISION_PENDING`; otherwise it must contain positive `max_seconds_per_model` and `max_peak_rss_bytes`. A3-10 can only be included when the approval and runtime config both contain `["B3", "A3-10"]`. A syntactically valid JSON is not a cryptographic signature; confirm identity, authority and custody independently. Fixture-marked records are rejected. The strict 4-vs-16 comparison is evidence for review, never automatic policy selection.

## Kaggle attachments

1. M5 revised preparation bundle `m5_kaggle_preparation_revised_bundle.zip`, SHA256 `b0073a91de0f841b43679aedcf98d0c8b7ce097eb855b594f756536789f90ada`, or its verified unpacked contents. Local bundle: `../../m5_final_audit_20261125T063753Z/revised/package_final/m5_kaggle_preparation_revised_bundle.zip`. The inherited M5 bootstrap discovers it; set `PREPARATION_INPUT` in the notebook if ambiguous. It prepares the audited offline Linux x86_64 Python 3.13.18 environment and hashed lock. Preserve provider notebook version, session, image and quota details in `KAGGLE_CONTEXT` when known.
2. Original M0 byte-preserved `../kaggle_registry_byte_preserved/A5_V4_M0_Kaggle_Input_Bundle.zip.base64.txt`; do not reserialize or use Kaggle's auto-extracted nested ZIP. It contains original DEV bytes and reviewed A4 source. The notebook checks the original outer, manifest and all member hashes before decoding DEV.
3. This directory's `A5_V4_SHAP_Validation_Benchmark_v1_Source.zip.base64.txt`. The notebook decodes it locally and checks the exact ZIP SHA pinned in its code and source manifest. The ZIP itself is included for independent review and checksum verification.
4. The canonical CSV `diabetes_binary_health_indicators_BRFSS2015.csv`, SHA256 `19f367e3e3350768f0c144c5d73ee5b355f67a57eaaa86ca7bd8aec594d8b1d0`.
5. An independently authenticated benchmark approval JSON (not the pending template), subject to approved custody.
6. A runtime configuration named exactly `shap_benchmark_runtime.json`, copied from `shap_benchmark_runtime.template.json`. Set all four absolute `/kaggle/input/...` file paths and approved models; attach it as a Kaggle input. The source path should name the Base64 file. Only one config may be discoverable. Do not attach FINAL authorization.

Open `A5_V4_SHAP_Validation_Benchmark_v1_Kaggle.ipynb` in a clean audited session after review. The M5 steps create a unique `/kaggle/working/m5_<timestamp>_<uuid>/` directory, replay the offline environments and gates, and then the benchmark verifies approval before recovering DEV. Every model/budget/seed runs in a separate subprocess. If any step fails, retain the entire run directory and logs; do not label it complete. No benchmark runs are included in this package.

## Outputs and independent verification

On success, `<run>/benchmark_output/` contains protocol, approval, `canonical_split.npz` (IDs only), source ZIP, config, run identity, environment evidence, log, and per-model `01_11` ... `16_47` directories with arrays and metadata; `feature_rankings.csv` and `summary.json` retain rankings, seed pairs, stability, throughput and qualified capacity estimates. Peak RSS is isolated Linux `ru_maxrss` for each whole worker including loading and warmup. `process_wall_seconds` covers the entire worker subprocess; `cold_start_excluding_warmup_and_measurement_seconds` is its residual after subtracting measured warmup and SHAP runtime, including imports, environment checks and data setup. It is not a provider-session startup benchmark; measured SHAP runtime and warmup are separate. Predictions count masked model calls and input rows during explanation, not warmup. The 500+4 and 500+8 estimates are illustrative linear scaling of the slowest of three measured seeds per model/budget; they exclude LIME, startup, I/O and hardware variability, and are not a production-capacity guarantee. Additivity is not stability. The 16-seed mean is a reference, not ground truth.

The notebook invokes the verifier only after copying environment evidence. A successful verifier writes `SHA256SUMS` and `COMPLETE.json` separately; `COMPLETE.json` binds the inventory digest and avoids a cycle. Save both and externally record the inventory digest. Download/output-share only under the approved custody plan. In an independent audited Python environment, run:

```
python benchmark_verify.py /path/to/benchmark_output --source-sha256 <trusted_source_zip_sha256>
```

Take the trusted source digest from the independently reviewed package `SHA256SUMS`, not from the output itself. The verifier recomputes statistics and sample IDs, checks protocol/approval, source identity, original split hash, configurations, shapes, budgets, additivity, capacity arithmetic, completion and recursive inventory. It cannot attest a human signature, provider execution history or prove that a malicious operator ran the described code. Retain original logs, notebook/version and separate audit trail.

Run local synthetic tests with `python3 -m unittest discover -s tests -v`. They use fixture data only. The actual SHAP implementation and real-model execution must still be exercised in the audited environment after human review.
