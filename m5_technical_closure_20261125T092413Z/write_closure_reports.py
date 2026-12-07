"""Create an additive, source-bound M5 review package; never alter evidence."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shlex

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
PRIOR = PROJECT / "m5_final_audit_20261125T063753Z"
EXPORT = ROOT / "revised_export"


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write(name, text):
    with (ROOT / name).open("x", encoding="utf-8") as file:
        file.write(text.strip() + "\n")


def save(name, value):
    with (ROOT / name).open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")


def main():
    byte = read(ROOT / "REVISED_ARTIFACT_INTEGRITY_REPORT.json")
    semantic = read(ROOT / "REVISED_ARTIFACT_SEMANTIC_REPORT_VERIFIED.json")
    ready = read(ROOT / "download_metadata/M5_KAGGLE_READINESS.json")
    context = read(ROOT / "USER_SUPPLIED_REVISED_CONTEXT.json")
    resource = semantic["resources"]
    capacity = semantic["capacity"]
    plan = read(EXPORT / "evidence/native_plan.001.json")
    original = read(PRIOR / "M5_ARTIFACT_INTEGRITY_REPORT.json")
    supplement = read(PRIOR / "supplementary_resource_audit.json")
    before = read(ROOT / "preservation/workspace_before.json")
    assert byte["status"] == semantic["status"] == "PASS"
    assert semantic["check_count"] == 130 and semantic["regression"]["actual_testcases"] == 295
    assert ready["status"] == "BLOCKED — PREFLIGHT INCOMPLETE" and ready["official_execution_authorized"] is False
    assert plan["status"] == "PREPARED_NOT_EXECUTED" and plan["official_a4_or_a5_executed"] is False
    run = byte["run_id"]
    evidence = "revised_export/evidence/"
    recorded = datetime.now(timezone.utc).isoformat()
    g = lambda value: value / 1024 ** 3

    write("M5_FINAL_AUDIT_REPORT.md", f"""
**M5 technical closure audit complete. Overall decision: NO-GO — BLOCKED — PREFLIGHT INCOMPLETE. Scientific authorization remains PENDING.**

Independent inspection of the revised downloads corroborates source, environment, dataset, split, synthetic compatibility and regression evidence. The unchanged revised notebook ran successfully according to the operator and its exported command logs. No new preparation-notebook defect was identified, so the notebook and transport remain unchanged. This result is **not READY FOR OFFICIAL RELEASE REVIEW**: two native preflight checks are still false, and scientific release and full-workload capacity remain pending.

Audited revised run: `{run}`. Operator-supplied [notebook]({context['notebook_url']}) and [saved version 373881939]({context['saved_version_url']}). The operator explicitly confirms a newly started session without reuse of the previous notebook runtime. That is operator attestation; the provider-level restart and saved-version/run association remain independently unverified. The archived notebook has empty outputs. Its 14 executable cells, matching shipped bytes and 34 command logs establish the preparation sequence within the export, without authenticating the provider version.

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

**Source and Git.** The local branch remains `{before['git']['branch']}`, HEAD `{before['git']['head']}`, tracked tree `{before['git']['head_tree']}`. Cached origin/main remains `0e39f5c2fbdb007393597e9585ccb7a279ea35b0`; local main remains the older PR #5 merge. The designated source is commit `{byte['approved_commit']}`, tree `{byte['approved_tree']}`, on the observed Hưng ref. Current main contains the V3 revert. The review package therefore binds the complete designated source archive rather than current workspace HEAD. The latest successful live observation available to this audit is the revised execution's 09:12:27 UTC log; no fetch or ref update was performed.

| Immutable identity | SHA256 |
|---|---|
| Revised export ZIP | `{byte['archive_SHA256']}` |
| Revised artifact inventory | `{byte['inventory_SHA256']}` |
| Original full-root source archive | `1e1f00f15939fc6f738a1a43d3d0404631f3fdc47a38ed4dce7cc977e00e90dd` |
| Native scientific source | `{byte['native_scientific_source_SHA256']}` |
| V3 protocol YAML | `77cc4f865fd74ab8a3704d54b69a471c613dffff4efd912017a4f4eb159b758c` |
| V3 amendments | `92301e9ccb561cee06c7d94b3247295fe534a7c90133bb17ddb5c1763a7c6add` |
| Dependency lock | `{ready['hashed_environment_lock_sha256']}` |
| Transport manifest | `83be7208f2f45e8066d11eeb9880873d39c2b404a57dba0c229412932c87e6c1` |
| Canonical CSV | `{ready['dataset_sha256']}` |
| Shared split archive | `{ready['split_archive_sha256']}` |

**Environment and measured resources.** Python 3.13.18 on Linux x86_64/glibc 2.39 passed with XGBoost 3.2.0, scikit-learn 1.9.1, SHAP 0.54.1 and LIME 0.2.0.1. NumPy 2.4.6, pandas 2.3.3 and SciPy 1.17.1 agree with the target wheel metadata and active dependency bounds. The Linux XGBoost/NCCL wheels remain locked; the build's CUDA support does not establish GPU execution. B/C dependency compatibility is not established by this A environment.

Cell 13 records affinity 0–3, `cpu.max=400000 100000` (four visible quota cores), `memory.max=32212254720` (30 GiB), cgroup current/peak {g(resource['current_cgroup_bytes']):.3f}/{g(resource['peak_cgroup_bytes']):.3f} GiB and zero recorded OOM events. Host MemAvailable is 31,386,872 kB; filesystem total/free is 20,957,446,144 / 17,835,962,368 bytes. The filesystem snapshot precedes ZIP creation. Cgroup peak is preflight/shared-cgroup usage, not official model peak RSS. The namespace `0::/` limits ancestor visibility. Session time and output quotas remain null. Full A4 statically requires **127 classifier fits** (111 model/pipeline jobs), followed by 1,000 attempted common-draw bootstrap resamples, SHAP 500/100 and up to three LIME cases ×1,000 perturbations. No full-data runtime, official model size or capacity approval is claimed.

The revised startup traceback identifies `/usr/lib/python3.13/sitecustomize.py`, line 9, importing absent wrapt in the frozen environment; base wrapt is 2.5.1. The hook SHA is `17dae20c1ae86840ecf56e9dbffd691ed3501d49e693e2846b2bb298fac32b7b`. Research imports, pip checks and regressions passed despite the warning. The hook's complete behavior is not exported. Preserve stderr and the lock; do not install wrapt to mask the warning.

**Evidence continuity.** The older audit directory and original downloads remain historical records. The original supplementary JSON is still exactly 2,518 bytes, SHA256 `0f88ef9d6fa06ff7ef5be74aa053fc46b41778dc6b5eb36a8d36960aa049cb8c`, and its run ID matches the original export. Its verified MemAvailable is 31,388,092 kB; its filesystem free is 15,225,008,128 bytes. The revised Cell-13 file is a different, indexed artifact bound to the revised run and records its own values. The first local semantic summary contained an audit-only variable reuse error in `regression.actual_testcases`; [the correction record](AUDIT_SUMMARY_CORRECTION.json) preserves that attempt. Use [the verified report](REVISED_ARTIFACT_SEMANTIC_REPORT_VERIFIED.json), which correctly records 295 XML testcases and all 130 checks passing.

**Review handoff.** [Environment/dataset checklist](ENVIRONMENT_DATASET_CHECKLIST.md), [capacity assessment](M5_FULL_RUN_RESOURCE_ASSESSMENT.md), [team integration requirements](TEAM_INTEGRATION_ACCEPTANCE_REQUIREMENTS.md), [platform evidence limitations](PLATFORM_METADATA_AND_VERSION_ASSOCIATION.md), [scientific review package](SCIENTIFIC_RELEASE_REVIEW_PACKAGE.md) and [exact remaining blockers](M5_REMAINING_BLOCKERS.md) define the closing evidence and proposed owners. [The official A4/A5 plan](OFFICIAL_A4_A5_EXECUTION_PLAN.md) contains the exact archived commands as prepared text only. The [preparation notebook](revised_export/preparation/M5_Kaggle_Preparation_Revised.ipynb) and the existing [verified transport bundle](../m5_final_audit_20261125T063753Z/revised/package_final/m5_kaggle_preparation_revised_bundle.zip) remain unchanged; another Kaggle execution is not requested by this closure audit.

Final preservation is recorded in `preservation/workspace_after.json`; report and distribution hashes are in `M5_CLOSURE_CHECKSUMS.json` and `DELIVERABLE_MANIFEST.json`. This audit performs no official A4/A5 fitting, prediction, held-out scoring, notebook execution, package installation, gate change, commit, push, merge, checkout or destructive Git operation.

Independent saved-version retrieval remained unavailable: default-sandbox requests failed DNS and the network retry did not execute because automatic approval review returned HTTP 503. This service failure is recorded separately in `provider_metadata_recheck_approval_failure.json`; no approval was bypassed.
""")

    write("ENVIRONMENT_DATASET_CHECKLIST.md", f"""
**Verification checklist for revised run `{run}`. Software/data checks pass; official readiness remains BLOCKED — PREFLIGHT INCOMPLETE.**

| Check | Status | Acceptance evidence |
|---|---|---|
| Local branch, HEAD, staging and refs | Preserved; final comparison required in preservation record | Baseline `preservation/workspace_before.json`; final `workspace_after.json`. Current workspace HEAD is not the designated full-root V3 source. |
| Approved root source | PASS | 62 files and exact Git tree; source archive SHA `1e1f00f15939fc6f738a1a43d3d0404631f3fdc47a38ed4dce7cc977e00e90dd`. |
| Live source and main | PASS at 09:12:27 UTC | `{evidence}live_origin_lookup.001.command.json` plus `live_source.001.json`; pinned Hưng hash exact. |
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
""")

    write("M5_FULL_RUN_RESOURCE_ASSESSMENT.md", f"""
**Full A4/A5 capacity: PENDING REVIEW / NO-GO for official execution. The recorded resources support preparation, but full-workload feasibility is unestablished.**

Revised Cell-13 evidence is indexed by the immutable export, run `{run}`, at `{resource['recorded_at_utc']}`. Raw readings and derived values were cross-checked independently. The earlier supplementary resource file remains separate and unchanged.

| Resource | Verified revised measurement | Interpretation |
|---|---|---|
| Runtime type | Interactive | Does not establish committed-run limits. |
| Host CPU / affinity | 4 / [0,1,2,3] | Visible logical CPUs and allowed process CPUs. |
| `cpu.max` | 400000 / 100000 μs = 4 cores | Visible quota upper bound; not a throughput guarantee. |
| `memory.max` | 32,212,254,720 bytes = 30 GiB | Visible cgroup cap; hidden ancestors may constrain it. |
| Cgroup current / peak | 5,627,011,072 / 8,597,745,664 bytes = {g(resource['current_cgroup_bytes']):.3f} / {g(resource['peak_cgroup_bytes']):.3f} GiB | Whole visible cgroup during preflight; not official fit peak RSS. |
| Memory events | OOM, OOM-kill, group OOM-kill all zero | Recorded snapshot counters. |
| Host MemTotal / MemAvailable | 32,869,292 / 31,386,872 kB | About {32869292 / 1024**2:.3f} / {31386872 / 1024**2:.3f} GiB; Linux kB is 1,024 bytes. Host availability is not a session allowance. |
| Filesystem total / free | 20,957,446,144 / 17,835,962,368 bytes | {g(20957446144):.3f} / {g(17835962368):.3f} GiB, before ZIP creation. |
| Filesystem used | 3,104,706,560 bytes | Used + available free differs from total by 16,777,216 reserved bytes. |
| Session time / output quota | Null / null | Provider/account/runtime evidence required. |
| Session/image IDs | Null / null | Run namespace, host fields and mount fingerprints do not supply them. |

The cgroup mount and `proc_self_cgroup=0::/` expose a namespaced root. No stronger parent cap is visible; that is a visibility limitation. CPU throttling counters include two throttled periods and 2,044 μs, which describe the observed preflight only. A CUDA-enabled XGBoost build and NCCL distribution do not imply available GPU hardware or an approved GPU model configuration.

| Stage | Measured revised wall time |
|---|---:|
| Resolution hashed installation | 40.219639 s |
| Frozen hashed installation | 40.526867 s |
| Synthetic compatibility helper command | 5.249071 s |
| Canonical split CLI | 3.565161 s |
| Regression command / JUnit suite | 84.541130 / 83.574 s |
| Setup-to-final resource snapshot interval | {resource['snapshot_interval_seconds']:.6f} s |

The snapshot interval excludes export completion and is not a full-notebook runtime. All 34 command timestamps/elapsed values are available in the verified semantic report. The old local training-only GroupSplit driver completed in 106.591341 s for a fixed six-fit preset on the Mac; that sealed evidence is not a Kaggle capacity benchmark and was not rerun.

| Locked work | Static accounting from the approved source |
|---|---|
| B1 LR / B2 RF / B3 XGBoost | Each uses 10 sampled finite configurations ×3 training folds plus a refit: 31 fits per family. Finite spaces are 10 / 72 / 288. |
| B0 / A1 / A2 | One Dummy fit, one weighted B3-configured XGBoost fit; A2 reuses A1. |
| Feature selection | k=21/15/10/5: 12 CV pipelines +4 full-training pipelines; each has a fresh ranker and downstream XGBoost fit: 32 classifier fits. |
| Total A4 | **127 classifier fits**: LR 31, RF 31, XGBoost 64, Dummy 1; 111 pipeline/model jobs. Scaler and selector processing is additional. |
| A5 bootstrap | 1,000 common attempted draws of 38,052 test positions; up to four unique AP calculations per draw. Single-class draws are logged/excluded without replacement. Exactly three locked comparisons. |
| A5 SHAP | 500 explained /100 background rows, permutation, chunks 25, prediction batch 2,048; source max_evals is 50 for 21 input features. 500×50×100 is an idealized 2.5-million row-evaluation planning budget, not measured calls or runtime. Masker reuse changes actual calls. |
| A5 LIME | Up to three cases ×1,000 perturbations plus surrogate work. A5 also validates/recomputes locked predictions and exports figures. No classifier refit is planned. |

Search scheduling uses one outer job; RF/XGBoost use two estimator jobs. Keep those validated settings. The full float64 feature matrix alone is 42,618,240 bytes. Pandas copies, retained fold rankers/downstream models, forests, caches, serialized model files and export duplicates add unknown official peak requirements. The measured cgroup peak is not an upper bound on those requirements.

The wheelhouse is {capacity['wheel_bytes']:,} bytes; all wheel members total {capacity['wheel_uncompressed_bytes']:,} uncompressed bytes. Two environment payload copies imply 2,132,545,306 bytes before metadata/transient overhead. Add the wheelhouse, source and 600,845,168-byte preflight export. Base64 inputs reside on the read-only input mount. Revised free space was measured before that export, so a post-export free-space value must be measured separately if needed. Provider output allowance may differ from writable filesystem capacity. These totals exclude the unmeasured official models, figures and common-group B/C workload.

Capacity acceptance needs dated actual provider time/output limits for the intended execution mode, a reviewer-approved timing/resource strategy covering all stages, resource monitoring and export headroom, and an explicit interruption/recovery policy. No resumable official training mechanism is established by this preflight; do not assume that changing sessions permits safe partial model continuation. Preserve incomplete directories and authorize any restart separately without selecting results across failed runs.

If the reviewer needs more evidence, the existing bounded synthetic-only benchmark remains a **proposal, not executed**: at most 3,000 constructed rows ×21 features, seed 42; one LR/RF/XGBoost fit and one k=10 ranker/downstream pipeline (five fits), then small synthetic SHAP/LIME. Proposed abort bounds are 180 s wall time, 2 GiB memory and 100 MiB output, enforced by a reviewed Linux monitor where supported. Those bounds are not forecasts. Report stage durations, peak RSS and bytes, with no real CSV or held-out access. It tests plumbing and resource collection, not full-data capacity. Any canonical training-only benchmark requires a distinct approved scope and immutable harness that genuinely enforces that authorization; the current A4 command cannot be used for it because it scores held-out test. No benchmark, scheduler change, budget reduction or gate modification is performed here.
""")

    write("TEAM_INTEGRATION_ACCEPTANCE_REQUIREMENTS.md", """
**Group scientific integration remains NO-GO. The table is a proposed acceptance checklist for the team; no teammate was contacted and no source or protocol was changed.**

| Requirement | Proposed owner | Acceptance evidence | Current state |
|---|---|---|---|
| Release source identity and repository integration | Repository maintainer + A lead (Hưng) | Reviewed full-root commit/tree/archive, protocol/amendment/native hashes and approved source lineage. Current main has the V3 revert; authorize integration before any commit/push/merge. | Designated 614ff78… source verified; execution release/integration pending. |
| Exact B v16 identity | B lead (Thành) + QA | Full approved 40-character commit or immutable archive, v16 manifest, all code/model/prediction hashes, dependency lock and actual synthetic compatibility evidence. | v16 source/artifacts absent. Cached origin/Thành is historical, not v16 proof. |
| Shared scientific protocol | A/B/C leads + scientific reviewer | Signed agreement on the 253,680 original rows/labels, exact CSV and ordered shared indices, three-fold training CV/AP selection, XGBoost B3, weight/threshold/feature/FINAL policies and locked comparisons. Document any separate arms as explicitly approved designs. | Cross-arm acceptance pending. |
| SMOTE binary/ordinal validity | B/C leads + methods reviewer | Feature-type dictionary, treatment of 14 binary and four ordinal fields, sampling implementation/seed and evidence synthetic values respect approved semantics. Ordinary interpolation can yield fractional category codes; reviewer must approve the method or a separately reviewed amendment. | No automatic rounding, recoding, SMOTENC substitution or feature change approved here. |
| Resampling/scaling/stacking isolation | B/C implementation owner + QA | Source-row trace proving preprocessing and resampling fit only inside each outer/inner training partition. A stacker must obtain out-of-fold features without pre-resampling the entire outer training data before inner folds. Synthetic scope tests; no validation/test resampling. | Pending exact v16 review; optional stacking remains disabled in the A protocol. |
| Unified FINAL runner/schema | A/C evaluation owners + QA | Reviewed runner with explicit model/arm IDs, source/run/split hashes, fitted selection and threshold lock, authorization enforcement and compatible output schema. A frozen FINAL selection must precede held-out scoring. | Native A pipeline exists; common-group integration is not established. |
| Shared prediction identity/order | Each arm owner + QA | Exact `row_index` vector equals the locked original test positions in returned order; original `y_true` equals canonical labels at those positions. No duplicate/missing/extra rows; finite positive-class probabilities in [0,1]; source/run/model hashes and original feature order. | No official A outputs exist; cross-arm pairing pending. |
| Paired comparisons | Methods reviewer + evaluation owner | Same original cases, original labels and common attempted draw stream; precisely B2−B1, B3−B1, FINAL−B3, seed 42, 1,000 attempts, logged single-class exclusions and defined aliases/self-comparisons. | C import and additional pairs stay PENDING/disabled. |
| Reporting limits | Scientific lead | Acknowledge numeric survey labels, unverified creator clinical dictionary, recorded historical LightGBM test exposure, and conditional/descriptive CV/bootstrap limitations. | Required acknowledgment pending; original labels retained. |
| Training and held-out authorization | Scientific lead + authorized reviewer | Separate dated approvals with named scope/source hashes, followed by a genuinely approved release source that passes the unchanged native gate. | PENDING. Current A4 includes test scoring, so training-only approval is insufficient. |

Historical cached B source `3e72683caf5cefcd4c05becacd152b2cff7afb9b` prepares a deduplicated/majority-vote population and 159,535 /34,186 /34,187 split sizes, five-fold/F1 choices and LightGBM options. Those findings do not describe an unseen v16. Cached C S4 is synthetic QA using B v15 and matches the inspected C code hashes; it does not establish B v16, a common official population or permission to import outputs. The preserved evidence is `../m5_final_audit_20261125T063753Z/group_scientific_review.json` and `group_review_sources/`.

The current frozen A environment lacks LightGBM and imbalanced-learn; compatible XGBoost/sklearn/SHAP/LIME imports do not validate B/C dependencies. If extra packages are needed, the team must produce a separately reviewed environment/source bundle and revalidate it. Do not install them into the already verified environment or relabel its lock.

The proposed prediction interchange uses integer original `row_index`, original 0/1 `y_true`, named positive-class probability columns, a frozen selected `prob_FINAL`, and a manifest binding each arm/model/run/source/split/threshold. Pairing must reject mismatched order, labels, source policy or selection provenance. A/B/C run IDs may be distinct in a future common-group contract, but current native A comparisons require predictions from the same locked A4 run; cross-arm import needs explicit reviewed integration. A matching seed or sorted subset is insufficient. No held-out prediction is computed or inspected for model selection by this audit.

Primary feature selection remains weighted B3-configured XGBoost gain, exact k=21/15/10/5, deterministic gain ties in original column order, fold-local ranking and downstream fits, reserved validation AP tolerance 0.01 (+1e-12 eligibility tolerance), with full A2 fallback. Its training CV is descriptive conditional on the already selected B3 parameters, not nested CV. Preserve validation F2 on the 199-point ascending 0.01–0.99 grid, smallest threshold on exact ties, and `probability >= threshold`. A common runner may validate these rules; it must not redefine them.

An A-only release could be reviewed with explicit exclusion of unavailable group integrations and narrower claims. This audit does not infer that approval or close the group gates.
""")

    write("PLATFORM_METADATA_AND_VERSION_ASSOCIATION.md", f"""
**Provider provenance remains incomplete. Saved version 373881939 is operator supplied; its association with revised run `{run}` is not independently verified.**

The operator reports all 14 preparation cells completed without manual patches and explicitly confirms a newly started session without runtime reuse. The new notebook, unique run directory, reproducible helper bytes, both fresh venv/bootstrap logs, synthetic outputs and regression XML corroborate successful target preparation. They do not independently establish a provider restart, session ID, image ID or saved notebook version. The final receipt/runtime/resource context retains all five null fields.

| Field | Available evidence | Remaining limit |
|---|---|---|
| Notebook URL | [{context['notebook_url']}]({context['notebook_url']}) | Supplied by operator. |
| Saved version | [Global scriptVersionId 373881939]({context['saved_version_url']}) | Provider response/output relationship not retrieved. |
| Fresh session | Explicit operator confirmation | No independent provider start/restart record. |
| Session ID / image ID | Null environment/context fields | RUN_ID, JUnit hostname, kernel IDs, opaque mount/container fragments and a public latest image digest are not substitutes. |
| Interpreter/environment | Binary hash, Python/platform, 48 wheels, startup hook hash and inventories | Strong software fingerprint; does not name the execution image. |
| CPU/memory | Affinity, visible quota/cgroup cap and raw snapshots | Does not establish service duration/output allowance. |
| Time/output quota | Null | Need dated provider/account evidence for the actual Interactive or committed mode. |

Preserved retrieval attempt: `saved_version_retrieval_20261125T093129Z_b0ae7aae/retrieval_manifest.json`. All default-sandbox requests failed DNS; no HTTP response body was obtained. A candidate script-download route was labelled as an investigation candidate, not an authenticated or documented proof. The escalated retry did not execute because automatic approval review was unavailable (503), recorded in `provider_metadata_recheck_approval_failure.json`. Neither failure proves the notebook/version absent.

**Closing the association without rerunning training or preparation.** Use owner/authenticated access to the supplied saved-version page, confirm its exact global ID and per-notebook version label, retain the downloaded saved source and existing output receipt with provider metadata/response timestamps. Check whether the saved source is the same 14-cell revision, allowing only explicitly documented notebook-format/metadata differences. Bind the provider output to this run by exact ZIP SHA `e2614cbddcca9a3d4ff51fed5baa1e2acdbda9b77b3982a36ea6aa6b085040a7`, inventory SHA `ad795db39bcd9d9fb75992ca8cbd6ca09a87b947f42fcafeb706977c74a42973`, run ID, source/archive/lock hashes and execution logs. Matching source alone is insufficient if the saved version did not execute or publish this interactive output. A saved draft/version and an Interactive runtime can have different execution histories; record the actual relationship the provider exposes.

Preserved Kaggle API documentation/source supports versioned `kernels pull` and `kernels output` using a notebook-specific `vN` ordinal. The global number **373881939 must not be inserted as that ordinal**. Resolve the ordinal from actual provider metadata first. An unversioned pull, latest status, requested `docker_image` setting or API-requested timeout cannot prove historical execution identity or actual service quota. Exact read-only API/UI retrieval may close existing evidence; another Kaggle run is not required merely to repeat this audit. No credentials or secrets should be placed in the evidence bundle.

If the provider cannot expose session/image identifiers, prepare an explicit reviewer decision on an auditable alternative: authenticated saved-version/output binding; operator start/restart attestation with date/mode; interpreter/package/startup-hook and runtime-mount fingerprints; dated provider time/output evidence; and a precise statement of identifiers that remain unavailable. Fingerprints must be labelled as fingerprints. Keep the two checks false. Any future alternative requires an explicit, reviewed contract amendment in a separate authorized revision; this audit neither applies it nor marks unavailable fields passed.

The existing older saved version 373826547 belongs to the original run context and cannot be substituted for the revised version. Original evidence and readiness remain unchanged.
""")

    blockers = [
        {"id": "P1", "gate": "Saved-version/run association", "status": "PENDING", "owner": "Kaggle operator + independent reviewer",
         "close_with": "Authenticated saved version 373881939 source/output evidence bound to the revised ZIP/inventory/run/source/lock hashes."},
        {"id": "P2", "gate": "kaggle_session_identity_recorded", "status": "FAIL_MISSING_METADATA", "owner": "Kaggle operator + release reviewer",
         "close_with": "Execution-specific version/session/image identity evidence; if genuinely unavailable, explicit separate reviewed contract amendment. Original check remains false."},
        {"id": "P3", "gate": "kaggle_session_quotas_recorded", "status": "FAIL_MISSING_METADATA", "owner": "Kaggle operator + capacity reviewer",
         "close_with": "Dated provider/account evidence of time limit and output allowance for the intended runtime mode. Disk free is insufficient."},
        {"id": "P4", "gate": "Full official workload capacity", "status": "PENDING_REVIEW", "owner": "ML runtime owner + release reviewer",
         "close_with": "Reviewed strategy covering all 127 A4 fits and A5; actual limits, memory/storage/output headroom, interruption policy and scope-approved extra capacity evidence if required."},
        {"id": "S1", "gate": "Scientific release source and permissions", "status": "PENDING", "owner": "Scientific reviewer + repository maintainer",
         "close_with": "Separate training and held-out approvals, exact approved release-source identity and genuine unchanged native gate success. Current A4 cannot run under training-only approval."},
        {"id": "S2", "gate": "Common A/B/C integration", "status": "PENDING_GROUP_REVIEW", "owner": "A/B/C leads + QA + methods reviewer",
         "close_with": "Exact B v16 identity/dependencies; protocol and SMOTE/inner-stacking review; common FINAL/schema; identical original prediction IDs/order/labels before any approved pairing. A narrower A-only scope must be explicitly reviewed."},
    ]
    save("REMAINING_BLOCKERS.json", {"recorded_at_utc": recorded, "run_id": run, "preserved_readiness_status": ready["status"],
         "native_failed_checks": ready["preflight_blockers"], "blockers": blockers, "scientific_release_status": "PENDING",
         "clinical_dictionary": "PENDING; original numeric survey labels and reporting limits must be acknowledged",
         "READY_FOR_OFFICIAL_RELEASE_REVIEW": False, "official_execution_authorized": False})
    blocker_rows = "\n".join(f"| {item['id']} — {item['gate']} | {item['owner']} | {item['close_with']} | {item['status']} |" for item in blockers)
    write("M5_REMAINING_BLOCKERS.md", f"""
**NO-GO — BLOCKED — PREFLIGHT INCOMPLETE. Scientific authorization remains PENDING.**

The unchanged revised receipt has 22/24 true checks. Exactly two native checks remain false: `kaggle_session_identity_recorded` and `kaggle_session_quotas_recorded`. Saved-version association, capacity and scientific/group review are additional unresolved review conditions; no missing condition is marked passed by this audit.

| Blocker | Proposed owner | Exact closing evidence/action | State |
|---|---|---|---|
{blocker_rows}

The following earlier operational blockers are resolved **for the revised execution's evidence scope**: all four downloads/ZIP/inventory integrity; unchanged shipped notebook/helpers; missing bootstrap/installation provenance; target Python 3.13/Agg/recursive-source-extraction fixes; actual synthetic compatibility/regressions; final drift checks; a fresh successful pinned-Hưng/main lookup; and readable CPU quota/affinity/cgroup cap measurements. The operator confirms a newly started session, corroborated by fresh environment creation logs. Provider-level restart/version association is still independently pending. Do not repeat Kaggle execution merely to recheck these completed items, and do not modify the preparation notebook without a new genuine defect.

The creator clinical label dictionary remains PENDING. Retain original numeric labels and the recorded 0/1/2→0/0/1 byte mapping; obtain reporting-limit acknowledgment instead of inventing clinical semantics. Historical LightGBM test exposure remains disclosed, with no untouched confirmatory-test claim. C import and additional bootstrap pairs remain PENDING/disabled. These limits belong in the scientific review scope; they do not invalidate the verified software/data integrity.

Current workspace HEAD/main lineage does not provide the designated complete V3 release. Maintainer approval of a release source and any integration/commit/push/merge is separate from this audit. No Git mutation is performed. See [team acceptance](TEAM_INTEGRATION_ACCEPTANCE_REQUIREMENTS.md), [capacity](M5_FULL_RUN_RESOURCE_ASSESSMENT.md), [platform limitations](PLATFORM_METADATA_AND_VERSION_ASSOCIATION.md) and [scientific review package](SCIENTIFIC_RELEASE_REVIEW_PACKAGE.md).

Preserve original readiness and all downloads. `READY FOR OFFICIAL RELEASE REVIEW` is unavailable until every preflight condition genuinely passes in reviewed evidence. Official experiments remain unperformed.

The independent metadata network retry did not execute because automatic approval review returned HTTP 503; this service failure is preserved, and no approval check was bypassed.
""")

    scientific = {"schema": "M5_SCIENTIFIC_RELEASE_REVIEW_REQUEST_V1", "status": "PENDING_UNSIGNED_REVIEW_PACKAGE", "prepared_at_utc": recorded,
        "evidence_run_id": run, "software_source_commit": byte["approved_commit"], "software_source_tree": byte["approved_tree"],
        "native_scientific_source_SHA256": byte["native_scientific_source_SHA256"], "source_archive_SHA256": ready["source_archive_sha256"],
        "environment_lock_SHA256": ready["hashed_environment_lock_sha256"], "dataset_SHA256": ready["dataset_sha256"],
        "split_archive_SHA256": ready["split_archive_sha256"], "export_SHA256": byte["archive_SHA256"], "inventory_SHA256": byte["inventory_SHA256"],
        "native_preflight_status": ready["status"], "training_approval": {"status": "PENDING", "reviewer": None, "date_utc": None, "scope": None},
        "heldout_approval": {"status": "PENDING", "reviewer": None, "date_utc": None, "scope": None},
        "approved_execution_source_commit": None, "approved_execution_source_tree": None, "group_scope": "PENDING_EXPLICIT_REVIEW",
        "capacity_approval": {"status": "PENDING", "reviewer": None}, "reporting_limit_acknowledgment": {"status": "PENDING", "reviewer": None},
        "official_run_release_gate_current_status": "PENDING", "source_gate_modified": False,
        "authorizes_execution": False, "official_commands_executed": False, "READY_FOR_OFFICIAL_RELEASE_REVIEW": False}
    save("SCIENTIFIC_RELEASE_REVIEW_REQUEST.json", scientific)
    write("SCIENTIFIC_RELEASE_REVIEW_PACKAGE.md", f"""
**Prepared for scientific review; unsigned and non-authorizing. Scientific release remains PENDING. Official execution is NO-GO.**

This package supplies reviewable software/data evidence and exact unresolved conditions. It does not meet the strict label `READY FOR OFFICIAL RELEASE REVIEW`, because the native identity/quotas checks remain false. The machine-readable request is `SCIENTIFIC_RELEASE_REVIEW_REQUEST.json`; all reviewer/date/scope and approved execution-source fields remain null/PENDING.

| Review binding | Exact identity |
|---|---|
| Revised preflight run | `{run}` |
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
""")

    write("OFFICIAL_A4_A5_EXECUTION_PLAN.md", f"""
**PREPARED ONLY — DO NOT EXECUTE. Scientific authorization is PENDING; current preflight is BLOCKED — PREFLIGHT INCOMPLETE.**

The exact command arrays are preserved in `{evidence}native_plan.001.json` and `revised_export/exports_6e3e8610fcb6/runtime_manifest.json`. The strings below reproduce that run-bound plan. They point to the current PENDING source and cannot be used under the present authorization. No command below was executed by this audit.

```bash
{shlex.join(plan['a4_command'])}
```

```bash
{shlex.join(plan['a5_command'])}
```

| Immutable planned path | Role |
|---|---|
| `{Path(plan['a4_command'][0]).parent.parent}` | Frozen venv launcher; retain the venv path rather than resolving its symlink. |
| `{plan['a4_directory']}` | A4 outputs for this plan, absent in the supplied export. |
| `{plan['a5_directory']}` | A5 outputs paired to that exact A4 directory, absent in the supplied export. |

The recorded environment is `{evidence}official_runtime_environment.json`: `PYTHONHASHSEED=42`, `MPLBACKEND=Agg`, and run-private matplotlib/numba cache paths. Clear inherited Python home/path settings through the reviewed launcher policy. Preparation's capture guard refuses official commands; do not remove that guard or add execution to the preparation notebook. A future release needs a separately authorized execution context.

1. Close and review the native identity/quotas checks and saved-version association; accept full-workload capacity and the explicit scientific/group scope. Retain the original blocked receipt.
2. Obtain separate genuine training and held-out approvals. Current A4 needs both because it scores test after freezing selection; A5 consumes held-out labels/predictions and explanations. Review the exact execution source, its lineage and the unchanged native gate. No approval is inferred here.
3. Package/rebind/revalidate the approved release source in a **new** immutable run directory. Changing authorization bytes changes scientific source identity; recompute source/archive/transport hashes and regenerate run-bound command arrays. Do not edit or reuse this archived preflight root as an approved source. Keep the validated environment/scientific rules unless a separate explicit review authorizes an environment change.
4. Verify CSV/split bytes, full source, wheels/packages and gate before invocation. Require new A4/A5 directories and retained command stdout/stderr/timestamps; preserve all incomplete runs without overwriting. The driver refuses nonempty outputs, but the release wrapper must establish unique paths and avoid mixing results from separate attempts.
5. Only after authorization/preflight, run the regenerated A4 array. Preserve config/runtime/source/version/test-exposure manifests, CV folds/search results, selector fold/full artifacts, A2 reference lock, model/feature/threshold selection, fitted models and `selection_lock.json` **before** test evaluation. Do not refit or revise choices based on test outcomes. A completed A4 is `RESEARCH_TEST_COMPLETE`; partial/QA runs cannot substitute for it.
6. Validate the completed A4 manifest, integrity hashes, ordered original test IDs/labels, selected model/threshold and source/environment compatibility. Only under held-out approval invoke the regenerated A5 array linked to that exact A4. Keep 1,000 common attempted draws, the three locked pairs and SHAP/LIME budgets; do not enable C import or secondary pairs.
7. Verify final manifests and all artifact bytes, then export through a new exclusive export directory. Keep provider metadata, resource/command logs, source/lock/split identities and selection lock together. Inventory relative regular-file paths, compute SHA256 for each, exclude circular inventory/self hashes, safely ZIP all indexed members plus the inventory, reopen and verify exact membership/CRC/SHA, and create an external checksum receipt. Independently verify downloads before using them as research evidence. Do not delete working/incomplete outputs to obtain space without separate permission.

The native A4/A5 manifest schema, artifact validators and selection lock are authoritative. No extra training, protocol revision, environment installation, release-gate edit, resumption mechanism or official output is established by this plan. Capacity/interruption review precedes invocation. If any integrity or authorization check fails, retain the attempt and stop; do not bypass the check.
""")
    save("OFFICIAL_COMMANDS_PREPARED_ONLY.json", {"status": "PREPARED_NOT_EXECUTED", "run_id": run,
         "a4_command": plan["a4_command"], "a5_command": plan["a5_command"], "scientific_release_status": "PENDING",
         "current_source_gate_allows_execution": False, "official_execution_authorized": False, "official_commands_executed": False,
         "future_approved_source_requires_new_identity_and_plan": True})

    write("M5_KAGGLE_PORTABILITY_FIX_REPORT.md", f"""
**Portability remediation is corroborated by the revised target export. No new notebook defect was identified and no preparation notebook, helper, dependency lock or transport was changed by this closure audit.**

| Original issue | Shipped remediation | Revised target evidence |
|---|---|---|
| Kaggle recursively extracted tar.gz/ZIP payloads | Base64 transport with encoded/decoded SHA and exact compressed source bytes; safe complete-root extraction | Transport log matches shipped manifest and all 62 approved source files. |
| Python 3.13 lacked ensurepip | Both venvs use `--without-pip`; pinned pip 26.3 bootstraps directly from its verified wheel using a one-line hashed lock | Two actual creation/bootstrap/verify-pip logs, then complete offline hash installations. |
| Inherited unavailable matplotlib_inline backend | Research subprocesses set Agg and private cache; inherited Python path/home removed; actual imports/PNG rendering checked | Import diagnostics pass; actual synthetic SHAP/LIME callbacks and six valid PNG files. |
| Missing early provenance / potential rerun overwrite | Exclusive run/stage/attempt/export paths, timestamped stdout/stderr/elapsed records and immutable failure export | 34 command logs, runtime index, all final drift fields true; 138 members verified. |
| Live pinned ref needed for readiness | Successful main lookup and exact Hưng ref equality are required | Actual 09:12:27 UTC lookup matches approved commit and observed main. |

The exact notebook SHA is `26e5cdbaa35bc503b7adea046ce1b89d826963e84a55d636efecf13ae8082461`, portable helper SHA `c9e2c5d7718b6f013f7fac8ff43ad9602310cac3ed9e2ca5d046104c48ca682a`, transport SHA `83be7208f2f45e8066d11eeb9880873d39c2b404a57dba0c229412932c87e6c1`. They match `../m5_final_audit_20261125T063753Z/revised/package_final/` exactly. The revised target does not re-resolve dependencies: it replays the original audited 48-wheel lock in both venvs and installs full root `[dev,explain]` offline with no build isolation/dependency resolution.

The operator confirms a newly started Kaggle session, no previous runtime reuse and successful completion of all 14 cells without manual patches. Command logs substantiate installation, verification, compatibility and regression execution in the exported run namespace. Clean-session portability is operator-confirmed and artifact-corroborated; provider restart identity/version association remains independently unverified. Empty archived notebook outputs alone are not provider execution proof.

The nonfatal wrapt warning now has an actual frozen traceback: `/usr/lib/python3.13/sitecustomize.py`, line 9, imports wrapt; base has 2.5.1, frozen has none. The hook SHA is recorded, while its full source/behavior is not exported. Preserve stderr and document that imports/checks/tests succeeded. Do not silently install wrapt, switch packages or modify the validated lock.

The source README/old constraints contain historical pre-Kaggle status text. Preserve those source bytes; this additive closure report records the later evidence without changing the approved source identity. The old original audit's missing manual-driver history is not reconstructed retroactively. Revised artifacts remain separate from originals.

No rerun or additional portability patch is required by the evidence currently inspected. Remaining work is provider provenance/quotas, capacity and scientific/team release review.
""")

    write("M5_CLEAN_SESSION_REPRODUCTION_GUIDE.md", f"""
**The revised preparation has actual target evidence and operator confirmation of a fresh session. This closure audit does not repeat Kaggle execution. Provider-level restart and saved-version association remain independently pending.**

Use the unchanged [14-cell notebook](revised_export/preparation/M5_Kaggle_Preparation_Revised.ipynb) and [existing final transport](../m5_final_audit_20261125T063753Z/revised/package_final/m5_kaggle_preparation_revised_bundle.zip). Bundle size is 597,095,450 bytes, SHA256 `b0073a91de0f841b43679aedcf98d0c8b7ce097eb855b594f756536789f90ada`. `DELIVERABLE_MANIFEST.json` binds those existing files and their checksum manifest; no bundle is rebuilt or republished here. The earlier detailed procedure remains preserved in the prior audit directory.

For a future explicitly required preparation/release validation, attach this exact Base64 transport and original canonical CSV, retain the complete-root layout, and use a new immutable run root. Preserve actual provider version/session/image/time/output evidence when available; never fill null fields with guesses. Execute the existing cells in order: setup/discovery, transport, live refs, resolution bootstrap/replay, frozen replay, imports/source/gate, exact CSV/split, synthetic/regression, printed official plan, startup diagnostics, final drift, resources, export. Failed attempts must export/retain evidence and stay BLOCKED; do not delete or overwrite them to make a rerun appear successful. No official invocation belongs in this notebook.

The completed revised run `{run}` provides 34 successful command logs, 49-distribution resolution/frozen inventories, 48 hash-locked wheels, all source/data/gate/environment drift checks, 295 passing JUnit testcases, synthetic explanation files, pre-export resources, runtime manifest and the 138-member export. Its four downloaded receipts/ZIP are independently verified in `REVISED_ARTIFACT_INTEGRITY_REPORT.json`; semantic claims are checked in `REVISED_ARTIFACT_SEMANTIC_REPORT_VERIFIED.json`.

The reported fresh session is attested by the operator and supported by fresh isolated venv/bootstrap logs. A new notebook or locally generated run ID cannot by itself authenticate the provider restart. Saved-version 373881939 must be independently bound to the actual source/output archive as described in [platform review](PLATFORM_METADATA_AND_VERSION_ASSOCIATION.md), without assuming an interactive output is a committed version execution.

Download acceptance remains exact archive size/SHA, inventory SHA, safe unique regular-file ZIP membership, all CRC/member hashes and strict JSON parsing. Originals stay read-only. Use a new audit directory for any future export. The two missing provider checks and scientific release remain pending even after software/download verification passes.
""")

    save("M5_ARTIFACT_INTEGRITY_REPORT.json", {"schema": "M5_ADDITIVE_FINAL_CLOSURE_INTEGRITY_REPORT_V1", "status": "PASS",
         "scope": "INDEPENDENT_BYTE_AND_SEMANTIC_INTEGRITY_ONLY", "recorded_at_utc": recorded, "run_id": run,
         "byte_audit": {"path": "REVISED_ARTIFACT_INTEGRITY_REPORT.json", "SHA256": sha(ROOT / "REVISED_ARTIFACT_INTEGRITY_REPORT.json"),
                        "archive_bytes": byte["archive_bytes"], "archive_SHA256": byte["archive_SHA256"], "inventory_SHA256": byte["inventory_SHA256"],
                        "ZIP_members": 138, "indexed_artifacts": 137, "source_files": 62, "wheels": 48},
         "semantic_audit": {"path": "REVISED_ARTIFACT_SEMANTIC_REPORT_VERIFIED.json", "SHA256": sha(ROOT / "REVISED_ARTIFACT_SEMANTIC_REPORT_VERIFIED.json"),
                            "checks_passed": 130, "checks_failed": 0, "regression": semantic["regression"]},
         "original_evidence": {"audit_path": str(PRIOR), "report_SHA256": sha(PRIOR / "M5_ARTIFACT_INTEGRITY_REPORT.json"),
                              "status_recorded_in_original_report": original.get("status"), "supplementary_JSON_bytes": supplement["bytes"],
                              "supplementary_JSON_SHA256": supplement["sha256"], "original_report_and_artifacts_modified": False},
         "superseded_local_summary": "AUDIT_SUMMARY_CORRECTION.json", "native_readiness_status": ready["status"],
         "remaining_native_checks": ready["preflight_blockers"], "scientific_release_status": "PENDING",
         "READY_FOR_OFFICIAL_RELEASE_REVIEW": False, "official_execution_authorized": False, "official_execution_performed": False})

    paths = {"preparation_notebook": EXPORT / "preparation/M5_Kaggle_Preparation_Revised.ipynb",
             "existing_verified_transport_bundle": PRIOR / "revised/package_final/m5_kaggle_preparation_revised_bundle.zip",
             "existing_preparation_checksums": PRIOR / "revised/package_final/preparation_artifact_checksums.json",
             "revised_download_archive": Path(byte["archive_path"])}
    save("DELIVERABLE_MANIFEST.json", {"schema": "M5_CLOSURE_DELIVERABLE_BINDINGS_V1", "recorded_at_utc": recorded, "run_id": run,
         "distribution_policy": "Reuse the existing byte-verified final notebook/bundle; no notebook edit, bundle rebuild, Kaggle rerun or publication",
         "files": {name: {"path": str(path), "bytes": path.stat().st_size, "SHA256": sha(path)} for name, path in paths.items()},
         "report_paths": [name for name in sorted(path.name for path in ROOT.iterdir() if path.suffix == ".md")],
         "scientific_release_status": "PENDING", "official_execution_performed": False})
    print(json.dumps({"status": "REVIEW_PACKAGE_CREATED", "run_id": run, "native_readiness_status": ready["status"],
                      "scientific_release_status": "PENDING", "official_execution_performed": False}, indent=2))


if __name__ == "__main__":
    main()
