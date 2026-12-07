# REAL-DATA TRAINING-ONLY SENSITIVITY ANALYSIS

Date: 25 November 2026, Asia/Ho_Chi_Minh. Run ID: `training_only_group_sensitivity_20261124T234859688037Z_832cd326fb76`. Branch: `integration/a4-a5-v3`.

**This is TRAINING-ONLY SENSITIVITY ANALYSIS. It is not official held-out performance and does not select or modify the primary model, feature budget or threshold.** The explicit user request authorizes this six-fit training-only comparison. Official A4/A5 release remains PENDING. No official A4/A5, held-out performance inspection/scoring, SHAP/LIME, commit, push, merge or rebase occurred.

## Inputs, frozen settings and scope

Original CSV: `/Users/humanormal/Projects/UET.CS2046_7_Nhom5/research/lead_modeling/a4_a5/data/diabetes_binary_health_indicators_BRFSS2015.csv`. Original rows: 253,680. Feature count: 21, all original numeric columns in original order. Dataset SHA-256: `19f367e3e3350768f0c144c5d73ee5b355f67a57eaaa86ca7bd8aec594d8b1d0`. Original rows/labels are preserved, including repeated X and disagreement.

Canonical original-row shared archive SHA-256: `26f95eee418ae5510ce7e2f27369f02cf3385104dadb0b327715ef924c11bae3`. Its copied archive is `canonical_shared_split_indices.npz`; full hash, integer coverage/disjointness, original .npy identities, two-stage recipe membership and order were independently verified. The full CSV/split verification is integrity work only. Every new CV fold, fit and AP measurement uses the canonical primary TRAIN partition.

Training rows: **177,576**; positives **24,742**; negatives **152,834**; positive prevalence **13.93318917%**; exact-X groups **162,300**; duplicate-X rows **15,276**; training groups with disagreeing labels **885**. Exact equality of all 21 X values defines groups, excluding y; groups are not respondent IDs. No labels were voted/repaired and no rows were deduplicated.

Source digest: `4578d2f060298c5592da1815a82a9a7f7fc9d6f1c99b86f39c73cabd7bddc83a`. Full project-source map is `source_identity.json`; it equals the source validated by the previous 174-test suite. Protocol hash: `77cc4f865fd74ab8a3704d54b69a471c613dffff4efd912017a4f4eb159b758c`; amendment hash: `92301e9ccb561cee06c7d94b3247295fe534a7c90133bb17ddb5c1763a7c6add`. Driver hash: `d4f13c07ed2de1983bdcd704151ef8227a02440a3ead8f69a3faf522a24568f3`. `versions.json` records the exact environment. Original ordered train and CV source identities are in `primary_train_source_ids.npy`, `primary_train_cv_indices.npz`, the JSON fit audit and manifest.

The YAML and amendment agree on frozen `FoldAwareXGB`: n_estimators=160, max_depth=4, learning_rate=0.08, min_child_weight=1, subsample=1.0, colsample_bytree=1.0, reg_lambda=1.0, **weight_mode=none**, n_jobs=2, random_state=42. The current wrapper supplies `tree_method='hist'`, `eval_metric='logloss'`, `importance_type='gain'`; class weight is 1.0 in every fit. Importance is not used for selection here. No hyperparameters were retuned or read from held-out results. There is no fitted preprocessing or feature selection: the pipeline contains only the frozen XGBoost model and all original numeric inputs.

Both methods use three shuffled folds and random_state=42: ordinary `StratifiedKFold` versus `StratifiedGroupKFold` on training exact-X groups. A fresh clone fits each fold. Group allocation approximates row stratification; achieved rows/prevalences are recorded below. All grouped training/validation group intersections are zero, and grouped validation groups are disjoint across folds. Each method's validation folds cover the original primary train rows exactly once.

The unchanged `group_sensitivity.compare_train_only_cv_ap` helper was called directly. The convenience `run()` also constructs full-corpus outer diagnostics, so it was not invoked. This choice avoids additional outer partitions and preserves the configured training-only CV design. Runtime guards verified exact fitting and scoring row IDs/labels. There is no full-training model refit or outer diagnostic/performance experiment.

## Results

Folds below use human-facing numbering 1–3; machine artifacts retain 0–2. AP is sklearn average_precision_score on unchanged original labels and positive-class probabilities. Percent columns are percentages.

| Method | Fold | AP | Train rows | Validation rows | Train positives | Validation positives | Train positive % | Validation positive % | Train groups | Validation groups | Shared groups |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| stratified | 1 | 0.4411514452 | 118384 | 59192 | 16495 | 8247 | 13.933471 | 13.932626 | 110068 | 56509 | 4277 |
| stratified | 2 | 0.4347660732 | 118384 | 59192 | 16495 | 8247 | 13.933471 | 13.932626 | 110224 | 56430 | 4354 |
| stratified | 3 | 0.4329047166 | 118384 | 59192 | 16494 | 8248 | 13.932626 | 13.934315 | 110168 | 56379 | 4247 |
| group | 1 | 0.4342067844 | 118383 | 59193 | 16494 | 8248 | 13.932744 | 13.934080 | 108188 | 54112 | 0 |
| group | 2 | 0.4364334549 | 118385 | 59191 | 16495 | 8247 | 13.933353 | 13.932861 | 108196 | 54104 | 0 |
| group | 3 | 0.4367889763 | 118384 | 59192 | 16495 | 8247 | 13.933471 | 13.932626 | 108216 | 54084 | 0 |

| Method | Mean AP | Fold std AP (ddof=0) |
|---|---:|---:|
| StratifiedKFold | 0.4362740784 | 0.0035315429 |
| StratifiedGroupKFold | 0.4358097385 | 0.0011427147 |

**Group-minus-Stratified mean AP = -0.000464339839.** This is a descriptive difference of the three fold AP means. The ordinary folds share 4,247–4,354 exact-X groups across train and validation; grouped folds share zero. Grouped mean AP is slightly lower under this frozen setting; this is not a model-selection result or a significance claim.

## Verification and test status

Independent validation checked artifact hashes before trusted local pickle loading, canonical input/split identity, source/environment, exact regenerated fold identities, all fitting and scoring IDs exclusively within primary train, XGBoost parameters/unweighted settings, all 21 fitted columns, saved fit-label hashes, original validation labels, group overlap/coverage, every saved probability and independently recomputed fold AP. Every saved probability and AP reproduced exactly without refitting. Mean/std (ddof=0) and the signed delta match.

- Dataset/shared split integrity: PASS.
- Six fits and fold-identity checks: PASS; no reserved-validation/test row used.
- Grouped exact-X overlap: zero in all three folds and between their validation groups.
- Independent saved-model/probability/AP/source/environment/artifact validation: PASS.
- Dependency check: No broken requirements found.
- Python compilation of relevant source and both drivers: PASS.
- Applicable group/split regressions: **14 passed, 34 deselected in 46.18s**.
- Previous full suite: **174 passed in 109.87s**; not rerun here because project source/config/tests remain byte-identical. Its current source digest is verified above.
- Git whitespace check and source/protected-document/index preservation: PASS.

The focused tests cover exact-X identity and invalid inputs, unequal-size group partitions, boundary violations, training-CV fold/source/AP invariants, insufficient-group failure, frozen XGBoost training-only dispatch and canonical shared archive/recipe/hash checks. Their inputs are constructed synthetic QA; these tests do not inspect official held-out metrics.

Actual execution duration including preflight and saved artifacts: 106.59s. Detailed logs and independent checks are saved alongside this report. The result directory is sealed read-only after final verification; its final manifest byte hash and complete file hash map are also recorded externally under `/private/tmp/uet-real-train-group-gmrgtd23/sealed_artifact_inventory.json`. Reproduction must create a new output directory rather than overwrite this run.

## Scientific limitations

These are row-weighted training-CV AP measurements for one frozen unweighted estimator and one deterministic fold/group allocation. The mean of fold APs differs conceptually from AP on pooled out-of-fold scores. No held-out validation/test performance, bootstrap, confidence interval, repeated-seed variability, significance test or model-selection decision is supplied. The reported fold standard deviation is descriptive (ddof=0), not a standard error or confidence interval.

Exact-X grouping measures sensitivity to repeated feature patterns, not respondent clustering or proven person-level leakage. Original repeated rows retain empirical frequency, conflicting labels remain, and the two methods use different training/validation compositions. The small AP delta cannot isolate a causal effect of duplicates or establish equivalence. Group stratification is approximate by rows; achieved prevalence/counts are explicitly reported. Numeric ordinal inputs, the supplied survey label, unverified creator clinical semantics and previous historical test exposure limit interpretation. No clinical, causal, Vietnamese-population or untouched-confirmatory-test claim is made.

## Output paths and preserved Git state

Experiment directory: `/Users/humanormal/Projects/UET.CS2046_7_Nhom5/research/lead_modeling/a4_a5/results/real_training_only_group_cv_20261125T064729+0700_gmrgtd23`.

Key files: `train_cv_fold_details.csv`, `summary_metrics.csv`, `train_cv_ap_sensitivity.json`, `primary_train_cv_indices.npz`, `primary_train_cv_predictions.npz`, `training_cv_fitted_models.joblib`, `fold_fit_audit.json`, `independent_validation.json`, `manifest_group_sensitivity.json`, `source_identity.json`, `versions.json`, `config.yaml`, `protocol_amendments.json`, `canonical_shared_split_indices.npz`, `canonical_shared_split_manifest.json`, `execution_driver.py`, `validation_driver.py`, and logs.

No project source, YAML, amendment, notebooks, tests or existing reports were edited. No primary model/k/threshold was changed. All previous working-tree changes and the six pre-existing staged source moves remain as they were. The new experiment directory is ignored by Git. Both protected documents remain unchanged and untracked; hashes are recorded in `preexisting_file_hashes.json`.

Final Git status is byte-identical to the start of this task:

```text
## integration/a4-a5-v3...origin/Hưng
 M research/lead_modeling/a4_a5/README.md
 M research/lead_modeling/a4_a5/data/README.md
 M research/lead_modeling/a4_a5/docs/A5_Results_Discussion_Template.md
 M research/lead_modeling/a4_a5/docs/CoReach_A4_A5_tasks.md
 M research/lead_modeling/a4_a5/docs/GitHub_Commit_Guide.md
 M research/lead_modeling/a4_a5/docs/METHODOLOGY_NOTES.md
 M research/lead_modeling/a4_a5/docs/PR_DESCRIPTION.md
 M research/lead_modeling/a4_a5/notebooks/A4_Training_Protocol_v2.ipynb
 M research/lead_modeling/a4_a5/notebooks/A5_Evaluation_XAI_v2.ipynb
 M research/lead_modeling/a4_a5/scripts/run_a4.py
 M research/lead_modeling/a4_a5/scripts/run_a5.py
 M research/lead_modeling/a4_a5/tests/test_audit_regressions.py
 M research/lead_modeling/a4_a5/tests/test_protocol.py
RM research/lead_modeling/a4_a5/src/diabetes_research/__init__.py -> src/diabetes_research/__init__.py
RM research/lead_modeling/a4_a5/src/diabetes_research/analysis.py -> src/diabetes_research/analysis.py
RM research/lead_modeling/a4_a5/src/diabetes_research/artifact_validation.py -> src/diabetes_research/artifact_validation.py
RM research/lead_modeling/a4_a5/src/diabetes_research/core.py -> src/diabetes_research/core.py
RM research/lead_modeling/a4_a5/src/diabetes_research/modeling.py -> src/diabetes_research/modeling.py
RM research/lead_modeling/a4_a5/src/diabetes_research/provenance.py -> src/diabetes_research/provenance.py
?? .gitignore
?? README.md
?? pyproject.toml
?? requirements-dev.txt
?? requirements-explain.txt
?? requirements.txt
?? research/lead_modeling/a4_a5/config/A2_protocol_v3.yaml
?? research/lead_modeling/a4_a5/config/PROTOCOL_AMENDMENTS_V3.json
?? research/lead_modeling/a4_a5/docs/CROSS_BRANCH_PROTOCOL_AUDIT.md
?? research/lead_modeling/a4_a5/docs/PRIMARY_SELECTOR_IMPLEMENTATION_REPORT.md
?? research/lead_modeling/a4_a5/docs/PROTOCOL_FREEZE_PROPOSAL.md
?? research/lead_modeling/a4_a5/docs/V3_INTEGRATION_REPORT.md
?? research/lead_modeling/a4_a5/scripts/run_group_sensitivity.py
?? research/lead_modeling/a4_a5/tests/conftest.py
?? research/lead_modeling/a4_a5/tests/test_primary_selector.py
?? research/lead_modeling/a4_a5/tests/test_v3_integration.py
?? shared_splits/
?? src/diabetes_research/group_sensitivity.py
?? src/diabetes_research/paths.py
?? src/diabetes_research/shared_splits.py
```
