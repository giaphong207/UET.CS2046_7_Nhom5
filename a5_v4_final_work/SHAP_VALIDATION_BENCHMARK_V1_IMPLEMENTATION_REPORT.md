# SHAP validation benchmark v1 — implementation report

Status: packaged and locally tested; human benchmark approval, audited Kaggle execution, real-model evidence and review remain pending. FINAL remains PENDING. No real-model benchmark, held-out scoring, retraining, M0 replay or official explanations were run.

## Artifacts

Directory: `a5_v4_final_work/shap_validation_benchmark_v1/`. It contains the notebook `A5_V4_SHAP_Validation_Benchmark_v1_Kaggle.ipynb`, source ZIP, byte-preserving Base64 copy, `qa_manifest.json`, `SHA256SUMS`, `benchmark_protocol.json`, `BENCHMARK_APPROVAL_TEMPLATE.json`, `benchmark_runner.py`, `benchmark_metrics.py`, `benchmark_transport.py`, `benchmark_verify.py`, both builders, tests and `README.md`. Existing source and evidence were not modified.

Checksums (SHA256):

- Protocol: `c8904a60af8222ca746bc949e398012d02b06bf76e3e9850e1e2c50276d9259b`.
- Source ZIP: `daad3e39566ded188f8cbc0bb76dbe811e0271bf0cd498411727e5b1ab378b93`.
- Source ZIP Base64: `c80c3bc450ac3c20be446c60c04e660230ec351e09f63dcc671323aedd13774a`.
- Notebook: `9b113547652c9b6a00982fd13fdb85ddfc138936ec8d88ecea5742f84981fc32`.
- Source manifest: `681b1a239a82c2516e39198c15fd4261b311e9ae2bd60d500ec252541a323e1b`.
- Package SHA256SUMS: `5e792768ff67c8bcf15e8357562e993bd6c45ed2b9a0f2fc19e63a7638c39153`.

## Implementation and checks

The source derives validation and training IDs from the frozen split, checks all three partitions are disjoint, reads only selected rows and non-target features, verifies original input and registry hashes and aliases, checks adapter/pipeline and saved validation probabilities, and prohibits fitting. The optional reduced adapter checks the fitted selector and calls the estimator on selected features once. Separate workers record timing, counters and Linux peak RSS. Per-configuration attributions, rankings, seed comparisons, reference comparisons, additivity, effective budgets and qualified capacity scenarios are retained. The independent verifier recomputes selection, rankings and statistics from the arrays and independently verifies split, inventory, approval and source digest. Authenticity of human approval and provider provenance remain human responsibilities.

SHAP 0.54.1 wheel source was inspected: `explain_row` computes `npermutations = max_evals // (2 * len(inds) + 1)`, where `inds` are varying inputs; using full feature count can silently exceed the intended count. The worker uses SHAP's own `MaskedModel.varying_inputs()` per row and `budget*(2*n+1)`, and checks exact SHA256 of the wheel's permutation and masked-model source before use. It stops for zero varying features. This is source inspection, not an actual SHAP runtime pass.

Local command `python3 -m unittest discover -s shap_validation_benchmark_v1/tests -v`: **8 tests passed**, including synthetic sampling, boundary and target exclusion, reduced adapter, tie-breaking and RMSE, missing/fixture approval and changed protocol rejection, incomplete and tampered output rejection, independent synthetic output recomputation, notebook cell compilation, byte-preserved source recovery and manifest membership/hash verification. Fixture approval is marked synthetic and is rejected by the real approval gate. Local Python has no SHAP installation; actual SHAP runtime in the audited environment remains unverified. No real-data execution is represented by these tests.

## Kaggle attachments and use

Follow the exact paths and configuration instructions in `shap_validation_benchmark_v1/README.md`. Attach (1) `m5_final_audit_20261125T063753Z/revised/package_final/m5_kaggle_preparation_revised_bundle.zip` (SHA256 `b0073a91de0f841b43679aedcf98d0c8b7ce097eb855b594f756536789f90ada`); (2) `a5_v4_final_work/kaggle_registry_byte_preserved/A5_V4_M0_Kaggle_Input_Bundle.zip.base64.txt`; (3) this package's source ZIP Base64; (4) canonical CSV at `research/lead_modeling/a4_a5/data/diabetes_binary_health_indicators_BRFSS2015.csv`; (5) authentic approved benchmark record; and (6) a configured `shap_benchmark_runtime.json` copied from the template. No FINAL authorization is needed. Set actual Kaggle input paths, approved models and available provider identifiers; use the notebook only after D's approval.

Output appears under `/kaggle/working/m5_<timestamp>_<uuid>/benchmark_output/`. Each worker writes arrays/metadata and logs; summary, feature ranking table, source, protocol, approval, split IDs, runtime config and M5 environment evidence are inventoried. Independent verifier must succeed before completion markers are produced. Preserve partial runs without calling them complete. Export and share only under the approved custody restrictions. Independently verify the finished output against the trusted source ZIP digest in the package inventory.

Remaining blockers: D must authenticate and approve the exact protocol and selection rule, custody and model scope; A3-10 needs explicit inclusion; capacity limits remain undecided. The actual SHAP runtime, M5 replay, resource measurements and real-model result/verifier path require an audited Kaggle run and independent review. A stable/capable budget is not automatically selected.
