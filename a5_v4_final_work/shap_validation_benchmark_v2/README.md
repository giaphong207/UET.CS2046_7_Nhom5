# A5 V4 SHAP validation benchmark v2 — pending independent approval

V2 proposes **both B3 and A3-10**, 18 configurations with the same 20 validation and 100 training background IDs. No target values, held-out observations, fitting or FINAL run. The CSV is byte-hashed, and split test IDs are checked for overlap; only selected training/validation feature rows are parsed. Output contains row IDs and attributions, subject to approved custody and access restrictions. Preserve v1 and original outputs.

Ngân must independently review protocol, source, sampling, two-model ranking rule and output custody and provide an authentic approval JSON. `BENCHMARK_APPROVAL_TEMPLATE.json` is PENDING, not an approval: supply verified reviewer identity, UTC timestamp, reference, custody and access restrictions, set status and selection-rule approval, and retain the exact protocol SHA and both approved models. `capacity_limits` has separate optional time, memory and output quota entries; null means unknown. A structurally valid record is not cryptographic authentication. Do not run until Ngân's authentic approval is attached.

## Attachments

1. M5 audited preparation bundle `../../m5_final_audit_20261125T063753Z/revised/package_final/m5_kaggle_preparation_revised_bundle.zip`, SHA256 `b0073a91de0f841b43679aedcf98d0c8b7ce097eb855b594f756536789f90ada`, or its verified unpacked contents. The inherited notebook discovers it; set `PREPARATION_INPUT` if ambiguous.
2. Original byte-preserved M0 bundle `../kaggle_registry_byte_preserved/A5_V4_M0_Kaggle_Input_Bundle.zip.base64.txt`.
3. `A5_V4_SHAP_Validation_Benchmark_v2_Source.zip.base64.txt`; the notebook verifies decoded source bytes against its pinned digest and manifest. The ordinary ZIP is supplied for review and independent verification.
4. Canonical `../../research/lead_modeling/a4_a5/data/diabetes_binary_health_indicators_BRFSS2015.csv`, SHA256 `19f367e3e3350768f0c144c5d73ee5b355f67a57eaaa86ca7bd8aec594d8b1d0`.
5. Authentic Ngân-reviewed benchmark approval JSON.
6. `shap_benchmark_runtime.json`, copied from `shap_benchmark_runtime.template.json`, with the actual four `/kaggle/input/...` paths and models `["B3", "A3-10"]`; attach exactly one config. The source path must name the v2 Base64 transport. No FINAL authorization is needed.

After approval, open the v2 notebook in a clean Kaggle session and record actual notebook version/session/image and provider time, memory and output quota in `KAGGLE_CONTEXT` where available. Leave unknown fields null. M5 prepares the frozen Python 3.13.18 Linux environment. The notebook verifies approval before recovering original DEV bytes; it runs one isolated worker per model/budget/seed. Each retry needs a new run directory, reason and retained logs, within the team's retry policy.

## Outputs and review

`/kaggle/working/m5_<timestamp>_<uuid>/benchmark_output/` holds protocol, approval, source, split IDs, environment evidence, logs, all 18 arrays/metadata, ranking tables, per-model summaries, `benchmark_decision.json`, `resource_diagnostics.json`, inventory and completion record. The sibling `output_size_sidecar.json` records actual completed output size and inventory digest without circular inventory. Keep this sidecar and externally record the inventory digest. Failures retain partial outputs and do not produce a completion claim. Export only under approved custody.

The rule compares aggregated 4- and 16-permutation feature rankings independently for both models: top-5 sets and ordered top-10 must both match in both models. REDUCED's top-10 is its full feature order. The 16 seed-mean attribution reference is not ground truth. One permutation is diagnostic only; no automatic selection occurs.

Diagnostics separate worker setup, warmup, SHAP wall time, process RSS, measured prediction-row throughput, host memory/cgroup observations, storage free, output bytes, and provider time/memory/output quotas. Reserve checks concern observed benchmark use only. Unknown provider limits remain unknown. A 20-row SHAP study cannot measure full-scale LIME runtime: combined estimates sum linear extrapolations of worst observed seed per model for 500+8 rows and separately note up to 80,000 LIME perturbations. Setup, I/O, LIME and variability are excluded. Capacity remains pending until human review accounts for all costs and at least 20% reserve of each applicable limit.

Run independent verification with the audited environment and trusted source digest from package `SHA256SUMS`:

```
python benchmark_verify.py /path/to/benchmark_output --source-sha256 <trusted_v2_source_zip_sha256>
```

It independently recomputes sampling, rankings, stability and workload arithmetic, checks all 18 configurations, cross-model IDs, source/approval/split and inventory. It cannot authenticate a human signature or prove provider execution history. Local synthetic tests: `python3 -m unittest discover -s tests -v`. Actual SHAP runtime remains unverified until audited Kaggle execution.
