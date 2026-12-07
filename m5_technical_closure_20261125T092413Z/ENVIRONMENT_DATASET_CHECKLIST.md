**Verification checklist for revised run `m5_20261125T091211064585Z_6f36eed2d1a9`. Software/data checks pass; official readiness remains BLOCKED — PREFLIGHT INCOMPLETE.**

| Check | Status | Acceptance evidence |
|---|---|---|
| Local branch, HEAD, staging and refs | Preserved; final comparison required in preservation record | Baseline `preservation/workspace_before.json`; final `workspace_after.json`. Current workspace HEAD is not the designated full-root V3 source. |
| Approved root source | PASS | 62 files and exact Git tree; source archive SHA `1e1f00f15939fc6f738a1a43d3d0404631f3fdc47a38ed4dce7cc977e00e90dd`. |
| Live source and main | PASS at 09:12:27 UTC | `revised_export/evidence/live_origin_lookup.001.command.json` plus `live_source.001.json`; pinned Hưng hash exact. |
| Recursive-extraction protection | PASS | Base64 encoded/decoded hashes, transport receipt and exact original compressed archive bytes. |
| Python/platform profile | PASS | 3.13.18; CPython/Linux/x86_64/glibc 2.39; binary SHA `dc9c6efba6e3583b8a2570140928b5278d8d39858dfcfe3792ca39daba7e045f`. |
| Venv creation and pip bootstrap | PASS | Both `--without-pip` creation logs, pinned pip 26.3 wheel SHA and hashed bootstrap locks. |
| Dependency closure | PASS | 48 exact wheels; target Requires-Python/tags/markers; root `[dev,explain]` bounds. |
| Offline hashed installation | PASS | Both installation commands use `--isolated --no-index --require-hashes`; no new resolution. |
| Complete root installation | PASS | Root 0.3.0 installed with `--no-deps --no-build-isolation -e`; 49-distribution inventory. |
| Package inventories and pip check | PASS | Resolution/frozen/final list, inspect/freeze reports and actual zero-return `No broken requirements found.` |
| Actual key imports and rendering | PASS | XGBoost 3.2.0; sklearn 1.9.1; SHAP 0.54.1; LIME 0.2.0.1; Agg PNG outputs. |
| Optional packages | Recorded | wrapt/numba/llvmlite/Optuna/LightGBM/imbalanced-learn absent; Linux NCCL present. No optional packages added. |
| Dataset discovery | PASS | One exact canonical CSV match under the read-only Kaggle dataset mount; 22,738,154 bytes. |
| Dataset SHA256 | PASS | `19f367e3e3350768f0c144c5d73ee5b355f67a57eaaa86ca7bd8aec594d8b1d0`, also independently checked on the unchanged local CSV. |
| Schema, numeric labels, missing/finite values and allowed ranges | PASS | 253,680 × 22, 21 original features, original 0/1 target, no missing/nonfinite values; native full verifier includes range checks. |
| Exact split archive and manifest | PASS | Archive SHA `26f95eee418ae5510ce7e2f27369f02cf3385104dadb0b327715ef924c11bae3`; manifest SHA `34f958e9975a8df8af5bf021f4c230478bdf30fce08e3e85f3c063bb95c36996`. |
| Split membership/order/coverage | PASS | Two-stage stratified seed-42 70/30 then 50/50 returned order; no overlap; complete original positions. |
| Canonical verifier CLI | PASS | Actual log agrees exactly with native JSON and ends `SHARED SPLIT FULL VERIFICATION PASSED`. |
| Synthetic compatibility | PASS within synthetic scope | 96 fitting rows, 8 explanation rows, 8 toy trees, native selector/CV/serialization; SHAP 4/8 and LIME 1,000 per constructed case. |
| Regression and compile checks | PASS | Actual JUnit 295 testcases, zero failures/errors/skips; source compile command returns zero. No tests rerun by this closure audit. |
| Final source/data/gate/environment drift | PASS | Seven true final drift fields and independently matching exported bytes/inventories. |
| Resources | PASS for recorded measurements | Four-core visible quota/affinity, 30 GiB visible cap, host memory and pre-export filesystem measurements; see capacity report. |
| Export | PASS | 600,845,168-byte ZIP; 138 members; 137 indexed artifacts plus embedded inventory; every SHA/CRC verified. |
| Official commands | PREPARED ONLY | Native plan/runtime arrays agree; no official runner command or output is in the supplied export. |
| Saved-version association | PENDING | Supplied global ID 373881939 requires independent version/output binding. |
| Kaggle session/image identity | FAIL / missing | Native `kaggle_session_identity_recorded=false`; do not substitute RUN_ID or a container fingerprint. |
| Provider time/output quotas | FAIL / missing | Native `kaggle_session_quotas_recorded=false`; filesystem free is not the provider output allowance. |
| Full workload capacity | PENDING REVIEW | Timing, peak RSS and output volume for 127 fits plus A5 remain unbenchmarked. |
| Scientific release | PENDING | Separate training/held-out authorization and unchanged native release gate required. |

| Split | Rows | Positives | Negatives | Ordered int64 SHA256 |
|---|---:|---:|---:|---|
| Train | 177,576 | 24,742 | 152,834 | `5ea5ac1de34615247c9e124d4a2fddf258ead135cd24bbebcf590ecf515d1b80` |
| Validation | 38,052 | 5,302 | 32,750 | `56cb4605bdf7b9bf478978472c1f2328430094e5deeeeba7a2eb29a3df887431` |
| Test | 38,052 | 5,302 | 32,750 | `d9f140366835500bb3cf1b73776ea0a2d5d0851300209d4a1d5926ca3e97f08c` |

Executable cells are retained in the unchanged notebook: setup/helper discovery; Base64 transport; live refs; resolution venv/bootstrap; hashed install; frozen replay; imports/source/gate; CSV/split verification; synthetic/regression checks; prepared official commands; startup diagnostic; final integrity; resources; export. No rerun is needed merely to repeat this audit. Any future authorized release uses new immutable paths and a newly reviewed source identity.

The independent audit command, executed locally without training or prediction, is recorded in `semantic_audit_attempt_002.command.json`. Its program reads arrays with `allow_pickle=False`, verifies wheel metadata using the exported Linux marker environment, and compares split reconstruction in memory. It installs no packages and imports no archived research module. Its 130-check result is `REVISED_ARTIFACT_SEMANTIC_REPORT_VERIFIED.json`.
