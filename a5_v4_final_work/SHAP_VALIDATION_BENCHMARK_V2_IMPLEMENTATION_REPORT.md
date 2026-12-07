# A5 V4 SHAP validation benchmark v2 — deployment preparation

The v2 package is locally prepared and synthetically verified. The team-supplied scope includes B3 and A3-10; independent authorization from Ngân is still required before any real benchmark. FINAL remains PENDING. V1 and historical A4, M0, XAI QA, release QA and adapter evidence are preserved.

## Exact artifacts and hashes

- Notebook: `a5_v4_final_work/shap_validation_benchmark_v2/A5_V4_SHAP_Validation_Benchmark_v2_Kaggle.ipynb`, SHA256 `e52f502b7ba6bc62bdbee17cceab8eda4679abe5e6bf83e02a917ca359ab309f`.
- Source: `a5_v4_final_work/shap_validation_benchmark_v2/A5_V4_SHAP_Validation_Benchmark_v2_Source.zip`, SHA256 `18255c24c331eee36e789a5dc80e96a3c3d2885b716f5917df9cf541030aa981`.
- Base64 source attachment: `A5_V4_SHAP_Validation_Benchmark_v2_Source.zip.base64.txt`, SHA256 `b087e8ee4168033c618cfaa47d1b5d2a8de21eade3bc9f923137f55c33349e34`.
- Protocol: `a5_v4_final_work/shap_validation_benchmark_v2/benchmark_protocol.json`, SHA256 `ff00a079b335a3f95d0c4483eea9b192834f958dea30f06c03b926781bb163a6`.
- Source manifest SHA256 `860348db35037e06a8f023ef7bd190119334e4b8d81508dacffb14997d625ccf`; package SHA256SUMS SHA256 `ba0c6e4201a430341cc2feb0f9a6dae62f5958a7efca75b0f01ed3df75f09d0c`. The inventory verifies 17 package files.
- Pending exact approval template: `shap_validation_benchmark_v2/BENCHMARK_APPROVAL_TEMPLATE.json`; complete contents, including both models, rows, seeds, budgets and null limits, are in that file. It is not an approval.

## Behavior and checks

One deterministic 20-row validation sample and 100-row training background are shared by both models. Eighteen isolated configurations cover each model, budgets 1/4/16 and seeds 11/23/47. The pinned SHAP 0.54.1 source computes per-row effective permutations; no actual SHAP runtime result is claimed here. Model identities, positive class, exact validation probability parity and reduced selector/order are checked. The independent verifier requires all 18 configurations, reproduces the canonical samples and confirms IDs match across models, recalculates ranking, stability and workload arithmetic, and verifies the source and recursive inventory. Synthetic fixtures cannot authorize a real benchmark.

The combined report applies the top-5 set and ordered top-10 stability criterion separately to both models, with no automatic policy selection. Reported 16-permutation seed-mean attributions are an RMSE reference, not ground truth. Resource diagnostics measure worker timing and RSS, prediction row throughput, cgroup/memory and free disk, observed benchmark size and separate provider quotas where supplied. A sidecar gives completed output size without an inventory cycle. The combined SHAP estimate covers 500+8 rows per model with 100 backgrounds; LIME is 16 cases x 5000 perturbations, with runtime unmeasured. Capacity stays pending, including the required 20% reserve for time, memory and output quotas.

Local checks: `python3 -m unittest discover -s shap_validation_benchmark_v2/tests -v` **9 passed**; `python3 -m unittest discover -s amendment_v1 -p 'test_*.py' -v` **6 passed**. Tests cover 18-config independent synthetic verification, missing output, altered sample IDs, inventory tampering, approval rejection, resource unknowns and reserve, deterministic ranking, reduced adapter, notebook cell compilation, transport membership/hash, common-reference F2, A1/A2 probability identity and case/fidelity rules. No real-model SHAP run or held-out access occurred.

## Kaggle attachments and configuration

Exact attachment paths:

1. `m5_final_audit_20261125T063753Z/revised/package_final/m5_kaggle_preparation_revised_bundle.zip` (SHA256 `b0073a91de0f841b43679aedcf98d0c8b7ce097eb855b594f756536789f90ada`) or its verified unpacked contents.
2. `a5_v4_final_work/kaggle_registry_byte_preserved/A5_V4_M0_Kaggle_Input_Bundle.zip.base64.txt`.
3. `a5_v4_final_work/shap_validation_benchmark_v2/A5_V4_SHAP_Validation_Benchmark_v2_Source.zip.base64.txt`.
4. `research/lead_modeling/a4_a5/data/diabetes_binary_health_indicators_BRFSS2015.csv` (canonical SHA256 `19f367e3e3350768f0c144c5d73ee5b355f67a57eaaa86ca7bd8aec594d8b1d0`).
5. Authentic independent benchmark approval from Ngân.
6. `shap_benchmark_runtime.json`, based on the package template and configured with exact mounted paths and both models.

The notebook's `KAGGLE_CONTEXT` must record actual provider version, session, image, time, memory and output limits if known; leave unknown entries null. The expected output is `/kaggle/working/m5_<timestamp>_<uuid>/benchmark_output/`; preserve sibling `output_size_sidecar.json`, external inventory digest and partial-run logs according to approved custody. See package README for complete run and independent-verification instructions.

## Amendments and pending decisions

`amendment_v1/bootstrap_amended.py` replaces the old F2 pair with A1-minus-B3 at 0.5 for both and A2-minus-A1 using A2's frozen threshold and A1's 0.5; it asserts exact A1/A2 score identity. Five AP contrasts remain, and F2 REDUCED-minus-A2 is removed. Final group confirmation is still needed and the module is not wired to FINAL.

`amendment_v1/case_selection_proposal.py` selects numeric-median-nearest and category-specific extreme, breaks ties by row ID, deduplicates and flags unavailable categories; the same selected IDs are required for SHAP/LIME. It includes the internal 0.5/0 LIME fidelity warnings and nonfinite flag. New production XAI and release QA remain outstanding.

The approval record must supply an authenticated reviewer identity, approval UTC timestamp and reference, custody and access restrictions, plus true approval and exact matching protocol and both models. Provider quotas, capacity acceptance, authenticated run evidence and scientific policy review remain open. Nothing in this report approves benchmark execution or FINAL.
