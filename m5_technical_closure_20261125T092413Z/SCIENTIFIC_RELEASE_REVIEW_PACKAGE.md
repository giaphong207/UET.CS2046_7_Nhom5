**Prepared for scientific review; unsigned and non-authorizing. Scientific release remains PENDING. Official execution is NO-GO.**

This package supplies reviewable software/data evidence and exact unresolved conditions. It does not meet the strict label `READY FOR OFFICIAL RELEASE REVIEW`, because the native identity/quotas checks remain false. The machine-readable request is `SCIENTIFIC_RELEASE_REVIEW_REQUEST.json`; all reviewer/date/scope and approved execution-source fields remain null/PENDING.

| Review binding | Exact identity |
|---|---|
| Revised preflight run | `m5_20261125T091211064585Z_6f36eed2d1a9` |
| Software commit/tree | `614ff78e25af65502bb20b995b003dcca922b75c` / `e5517d9bba83479174f7921e6cc84044a4e6d43f` |
| Native scientific source SHA256 | `993961640a66d4eafc7d5c3a34d6ef72c81cc295426e99091e0d8d40e69fa7a1` |
| Full-root archive SHA256 | `1e1f00f15939fc6f738a1a43d3d0404631f3fdc47a38ed4dce7cc977e00e90dd` |
| Environment lock SHA256 | `6864913e08a80c69a6c8aae333bc7cfeb24e8e3264628d56f6346b827eb4b19d` |
| CSV/split SHA256 | `19f367e3e3350768f0c144c5d73ee5b355f67a57eaaa86ca7bd8aec594d8b1d0` / `26f95eee418ae5510ce7e2f27369f02cf3385104dadb0b327715ef924c11bae3` |
| Export/inventory SHA256 | `e2614cbddcca9a3d4ff51fed5baa1e2acdbda9b77b3982a36ea6aa6b085040a7` / `ad795db39bcd9d9fb75992ca8cbd6ca09a87b947f42fcafeb706977c74a42973` |

The reviewer can assess [130 independent semantic checks](REVISED_ARTIFACT_SEMANTIC_REPORT_VERIFIED.json), [byte/source/transport verification](REVISED_ARTIFACT_INTEGRITY_REPORT.json), [the full checklist](ENVIRONMENT_DATASET_CHECKLIST.md), [capacity](M5_FULL_RUN_RESOURCE_ASSESSMENT.md), [team acceptance](TEAM_INTEGRATION_ACCEPTANCE_REQUIREMENTS.md) and [platform provenance](PLATFORM_METADATA_AND_VERSION_ASSOCIATION.md). The preserved full-root README, YAML/amendments, selector/sensitivity reports and historical exposure log remain inside `approved_source_root/`.

The review must name separate scopes for **official training** and **held-out prediction/scoring/analysis**. The existing native release mechanism uses one official release decision; current A4 performs all fitting, validation selection and held-out scoring after writing its selection lock. Therefore, the current command requires both scopes before it can execute. A training-only authorization cannot be converted into a pass by changing metadata, using quick/demo flags, calling lower-level fit functions, splitting a notebook cell or disabling the gate. A separately designed training-only runner would need an explicit source/scope review and genuine authorization enforcement; none is created or executed here.

| Required reviewer decision | Required record | Current state |
|---|---|---|
| Operational preflight | Genuine identity/quotas evidence and saved-version association; if unavailable by design, explicit separate contract-amendment review with limitations | Missing |
| Capacity | Intended runtime mode, actual provider limits and complete 127-fit/A5 resource strategy, export/interruption handling | PENDING |
| Group integration scope | Exact B v16/protocol/SMOTE/FINAL/prediction acceptance, or explicitly narrower A-only scope and claims | PENDING |
| Training | Named reviewer, UTC date, exact source/environment/data/split and permitted operations/budgets | PENDING |
| Held-out access | Separate named reviewer/date/scope covering A4 test prediction/metrics and A5 verification/bootstrap/explanations | PENDING |
| Reporting | Original survey labels, clinical dictionary limitation, historical LightGBM exposure and conditional inference limits acknowledged | PENDING |
| Execution source | Reviewed release identity that genuinely satisfies the unchanged native authorization check; package/rebind/revalidate every changed source byte | None approved |

All locked scientific decisions remain: original-row population/labels and exact split order; StratifiedKFold three folds/seed 42; AP search with 10 configurations per baseline family; XGBoost B3 and controlled fold-local weighting; primary exact top-k gain selector; validation AP reduction tolerance/ties/fallback; validation positive-class F2 on the 199-point grid with smallest exact-tie threshold; original FINAL selection order/ties; exactly B2−B1, B3−B1, FINAL−B3 common paired AP comparisons with 1,000 attempts/seed 42 and logged exclusions; SHAP 500/100 and LIME 1,000 perturbations. Preserve descriptive conditional feature CV and separate training-only GroupSplit evidence; neither is a held-out performance claim.

The current `official_run_release.status=PENDING` is unchanged in both source and exported evidence. A future authorized release may record a genuine decision through the repository's reviewed process; it must not reuse this software identity to conceal changed amendment/source bytes. Generate a new immutable source/run manifest, retain the current evidence, validate the native gate and finish preflight before any invocation. Any commit, push or merge needs explicit maintainer permission. A signature in this review request alone does not bypass the code gate.

Historical LightGBM test results are exposure evidence, not official XGBoost results. Original labels are kept; the creator dictionary is unverified. No untouched confirmatory-test, clinical diagnosis, causal explanation, actual official performance or full-data explanation-success claim is justified.

The next permitted action is review and evidence completion. No official A4/A5 command, held-out evaluation or additional benchmark was executed by this audit.
