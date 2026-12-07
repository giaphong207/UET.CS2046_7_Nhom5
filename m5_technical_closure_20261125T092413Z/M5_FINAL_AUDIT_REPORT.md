**M5 technical closure audit complete. Overall decision: NO-GO — BLOCKED — PREFLIGHT INCOMPLETE. Scientific authorization remains PENDING.**

Independent inspection of the revised downloads corroborates source, environment, dataset, split, synthetic compatibility and regression evidence. The unchanged revised notebook ran successfully according to the operator and its exported command logs. No new preparation-notebook defect was identified, so the notebook and transport remain unchanged. This result is **not READY FOR OFFICIAL RELEASE REVIEW**: two native preflight checks are still false, and scientific release and full-workload capacity remain pending.

Audited revised run: `m5_20261125T091211064585Z_6f36eed2d1a9`. Operator-supplied [notebook](https://www.kaggle.com/code/humanormalife/uet-diabetes-m5-clean-session-validation) and [saved version 373881939](https://www.kaggle.com/code/humanormalife/uet-diabetes-m5-clean-session-validation?scriptVersionId=373881939). The operator explicitly confirms a newly started session without reuse of the previous notebook runtime. That is operator attestation; the provider-level restart and saved-version/run association remain independently unverified. The archived notebook has empty outputs. Its 14 executable cells, matching shipped bytes and 34 command logs establish the preparation sequence within the export, without authenticating the provider version.

| Gate | Decision | Verified evidence / limit |
|---|---|---|
| Revised download and archive integrity | GO for byte integrity | 600,845,168 bytes; 138 ZIP members; all 137 indexed artifacts plus the embedded inventory match SHA256/CRC. |
| Complete approved source | GO for source identity | 62 files match the approved Git archive/tree; protocol and amendments are unchanged. |
| Frozen environment | GO for A preflight | 48 exact hashed wheels plus root 0.3.0; both bootstraps, offline installations, inventories, imports and pip checks agree. |
| Canonical CSV/shared split | GO for input verification | 253,680 × 22; train/validation/test 177,576 / 38,052 / 38,052; exact recipe/order, full coverage and zero original-row overlap independently verified. |
| Synthetic compatibility / regressions | GO for software evidence | Actual XGBoost/sklearn/SHAP/LIME fixture; 295 tests, zero failures/errors/skips; suite 83.574 s. |
| Portability remediation | GO for observed target execution | Exported notebook/helpers/lock are identical to the shipped revision; no manual portability patches reported. |
| Fresh source-ref observation | GO at recorded time | Actual Git lookup at 09:12:27 UTC matches pinned Hưng and main; local refs are preserved. |
| Saved-version/session/image provenance | NO-GO | Version URL is operator supplied; session/image IDs are null; independent association retrieval failed. |
| Provider quotas / full-run capacity | NO-GO | Four-core quota and 30 GiB visible cap are recorded; provider time/output limits and official resource requirements are unverified. |
| A/B/C integration | NO-GO for group release | Approved B v16 bytes, SMOTE validity, unified FINAL contract and common prediction provenance require team acceptance. |
| Scientific authorization | NO-GO for execution | Native release gate remains PENDING. Current A4 includes held-out scoring after its selection lock; training-only approval cannot release it. |

`GO` applies to the named evidence scope. The receipt has **24 checks: 22 true and two false**, `kaggle_session_identity_recorded` and `kaggle_session_quotas_recorded`. The original and revised readiness JSON files remain untouched. The 130-check independent semantic report is an audit PASS, not a release approval.

**Source and Git.** The local branch remains `fix/revert-pr5-main`, HEAD `da30ab612fb4ade10602327824e8135babc8da13`, tracked tree `4b825dc642cb6eb9a060e54bf8d69288fbee4904`. Cached origin/main remains `0e39f5c2fbdb007393597e9585ccb7a279ea35b0`; local main remains the older PR #5 merge. The designated source is commit `614ff78e25af65502bb20b995b003dcca922b75c`, tree `e5517d9bba83479174f7921e6cc84044a4e6d43f`, on the observed Hưng ref. Current main contains the V3 revert. The review package therefore binds the complete designated source archive rather than current workspace HEAD. The latest successful live observation available to this audit is the revised execution's 09:12:27 UTC log; no fetch or ref update was performed.

| Immutable identity | SHA256 |
|---|---|
| Revised export ZIP | `e2614cbddcca9a3d4ff51fed5baa1e2acdbda9b77b3982a36ea6aa6b085040a7` |
| Revised artifact inventory | `ad795db39bcd9d9fb75992ca8cbd6ca09a87b947f42fcafeb706977c74a42973` |
| Original full-root source archive | `1e1f00f15939fc6f738a1a43d3d0404631f3fdc47a38ed4dce7cc977e00e90dd` |
| Native scientific source | `993961640a66d4eafc7d5c3a34d6ef72c81cc295426e99091e0d8d40e69fa7a1` |
| V3 protocol YAML | `77cc4f865fd74ab8a3704d54b69a471c613dffff4efd912017a4f4eb159b758c` |
| V3 amendments | `92301e9ccb561cee06c7d94b3247295fe534a7c90133bb17ddb5c1763a7c6add` |
| Dependency lock | `6864913e08a80c69a6c8aae333bc7cfeb24e8e3264628d56f6346b827eb4b19d` |
| Transport manifest | `83be7208f2f45e8066d11eeb9880873d39c2b404a57dba0c229412932c87e6c1` |
| Canonical CSV | `19f367e3e3350768f0c144c5d73ee5b355f67a57eaaa86ca7bd8aec594d8b1d0` |
| Shared split archive | `26f95eee418ae5510ce7e2f27369f02cf3385104dadb0b327715ef924c11bae3` |

**Environment and measured resources.** Python 3.13.18 on Linux x86_64/glibc 2.39 passed with XGBoost 3.2.0, scikit-learn 1.9.1, SHAP 0.54.1 and LIME 0.2.0.1. NumPy 2.4.6, pandas 2.3.3 and SciPy 1.17.1 agree with the target wheel metadata and active dependency bounds. The Linux XGBoost/NCCL wheels remain locked; the build's CUDA support does not establish GPU execution. B/C dependency compatibility is not established by this A environment.

Cell 13 records affinity 0–3, `cpu.max=400000 100000` (four visible quota cores), `memory.max=32212254720` (30 GiB), cgroup current/peak 5.241/8.007 GiB and zero recorded OOM events. Host MemAvailable is 31,386,872 kB; filesystem total/free is 20,957,446,144 / 17,835,962,368 bytes. The filesystem snapshot precedes ZIP creation. Cgroup peak is preflight/shared-cgroup usage, not official model peak RSS. The namespace `0::/` limits ancestor visibility. Session time and output quotas remain null. Full A4 statically requires **127 classifier fits** (111 model/pipeline jobs), followed by 1,000 attempted common-draw bootstrap resamples, SHAP 500/100 and up to three LIME cases ×1,000 perturbations. No full-data runtime, official model size or capacity approval is claimed.

The revised startup traceback identifies `/usr/lib/python3.13/sitecustomize.py`, line 9, importing absent wrapt in the frozen environment; base wrapt is 2.5.1. The hook SHA is `17dae20c1ae86840ecf56e9dbffd691ed3501d49e693e2846b2bb298fac32b7b`. Research imports, pip checks and regressions passed despite the warning. The hook's complete behavior is not exported. Preserve stderr and the lock; do not install wrapt to mask the warning.

**Evidence continuity.** The older audit directory and original downloads remain historical records. The original supplementary JSON is still exactly 2,518 bytes, SHA256 `0f88ef9d6fa06ff7ef5be74aa053fc46b41778dc6b5eb36a8d36960aa049cb8c`, and its run ID matches the original export. Its verified MemAvailable is 31,388,092 kB; its filesystem free is 15,225,008,128 bytes. The revised Cell-13 file is a different, indexed artifact bound to the revised run and records its own values. The first local semantic summary contained an audit-only variable reuse error in `regression.actual_testcases`; [the correction record](AUDIT_SUMMARY_CORRECTION.json) preserves that attempt. Use [the verified report](REVISED_ARTIFACT_SEMANTIC_REPORT_VERIFIED.json), which correctly records 295 XML testcases and all 130 checks passing.

**Review handoff.** [Environment/dataset checklist](ENVIRONMENT_DATASET_CHECKLIST.md), [capacity assessment](M5_FULL_RUN_RESOURCE_ASSESSMENT.md), [team integration requirements](TEAM_INTEGRATION_ACCEPTANCE_REQUIREMENTS.md), [platform evidence limitations](PLATFORM_METADATA_AND_VERSION_ASSOCIATION.md), [scientific review package](SCIENTIFIC_RELEASE_REVIEW_PACKAGE.md) and [exact remaining blockers](M5_REMAINING_BLOCKERS.md) define the closing evidence and proposed owners. [The official A4/A5 plan](OFFICIAL_A4_A5_EXECUTION_PLAN.md) contains the exact archived commands as prepared text only. The [preparation notebook](revised_export/preparation/M5_Kaggle_Preparation_Revised.ipynb) and the existing [verified transport bundle](../m5_final_audit_20261125T063753Z/revised/package_final/m5_kaggle_preparation_revised_bundle.zip) remain unchanged; another Kaggle execution is not requested by this closure audit.

Final preservation is recorded in `preservation/workspace_after.json`; report and distribution hashes are in `M5_CLOSURE_CHECKSUMS.json` and `DELIVERABLE_MANIFEST.json`. This audit performs no official A4/A5 fitting, prediction, held-out scoring, notebook execution, package installation, gate change, commit, push, merge, checkout or destructive Git operation.

Independent saved-version retrieval remained unavailable: default-sandbox requests failed DNS and the network retry did not execute because automatic approval review returned HTTP 503. This service failure is recorded separately in `provider_metadata_recheck_approval_failure.json`; no approval was bypassed.
