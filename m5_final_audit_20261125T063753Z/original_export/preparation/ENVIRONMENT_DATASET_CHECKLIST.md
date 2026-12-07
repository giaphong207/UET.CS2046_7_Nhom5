# M5 environment and dataset verification checklist

Status: **BLOCKED — live upstream verification and actual Kaggle preflight are incomplete.**
All checks refer to preparation, input integrity or synthetic compatibility. None
establishes official A4/A5, held-out performance, or official SHAP/LIME success.

## Source and release identity

| Check | Acceptance criterion | Current evidence |
|---|---|---|
| User-designated source | Full 40-character approved V3 commit; complete tracked root tree available | PASS: user designated `614ff78e25af65502bb20b995b003dcca922b75c` (cached `origin/Hưng`, PR #7) |
| Local branch and HEAD | Record without changing either | `fix/revert-pr5-main`, `da30ab612fb4ade10602327824e8135babc8da13` |
| Local main | Record exact commit | `d3ca70d0f86d22a634c12bbf0a2d3d1201e18712` |
| Cached origin/main | Record exact cached commit and tree | `0e39f5c2fbdb007393597e9585ccb7a279ea35b0`; PR #8 reverted V3; tree is empty |
| Live origin/main | Successful read-only lookup; reconcile with designated source | BLOCKED locally; default network DNS failed, then automatic approval review failed with service error 503 |
| Complete root copy | Root README, `src/diabetes_research`, pyproject and requirements; component configs/amendments/scripts/notebooks/tests/docs; `shared_splits` archive/manifests/verifier | Selected commit contains all 62 tracked files and exactly the tested PR #5 tree |
| Archive integrity | SHA-256 of complete source archive equals notebook anchor | PASS: `1e1f00f15939fc6f738a1a43d3d0404631f3fdc47a38ed4dce7cc977e00e90dd` |
| Source manifest integrity | SHA-256 equals the notebook anchor | PASS: `20f561f998d2374e2d01d1316244752ca357e635c4f27b843e7615d08e40ecae` |
| Full file identity | Every tracked file matches source manifest; canonical import is from copied root | PASS locally on identical selected source tree; repeat on Kaggle |
| Native V3 identity | `source_identity()` digest matches source manifest before and after preflight | Selected source: `993961640a66d4eafc7d5c3a34d6ef72c81cc295426e99091e0d8d40e69fa7a1` |
| Protocol integrity | Native `validate_protocol()` succeeds; exact protocol/amendment hashes recorded | Selected V3 source passed by exact tree identity; locked choices unchanged |
| Release gate inspection | Call native gate read-only; PENDING must refuse, APPROVED must originate from genuine scientific review | Selected source remains PENDING; native refusal verified |

The source archive includes all **tracked root repository files**, including the
approved split archive. It excludes `.git`, ignored CSVs, virtual environments and
experiment results. The preserved real training-only sensitivity outputs remain
in their original local directory; this M5 work does not rerun or edit them.

## Runtime, dependencies and reproducibility

| Check | Acceptance criterion | Current evidence |
|---|---|---|
| Runtime | Linux x86_64, Python 3.11 or later as required by merged packaging; record full Python version/binary hash and Kaggle image/session | Local Mac Python 3.11.15 verified; Kaggle pending |
| Kaggle context | Fill cell 1's `KAGGLE_CONTEXT` with actual notebook version URL, session ID, image identity and positive integer time/output limits | Required target fields are pending; missing values prevent readiness |
| CPU and resources | Record CPU, RAM, free disk and declared session/output quotas; review capacity for the full protocol before official execution | Hardware manifests are prepared; no full-data timing or capacity claim |
| Writable output | New run root created with `exist_ok=False`; input mounts remain read-only | Implemented in notebook |
| Root installation | Install editable full root `[dev,explain]` under core/tool constraints in a new venv | Local core present; actual Kaggle installation pending |
| Core package versions | Exact candidate constraints below, within merged requirement ranges | Installed local versions observed; Linux wheels pending |
| SHAP and LIME | Import actual packages, record exact versions, satisfy merged ranges, pass native-callback synthetic checks | Neither installed locally; not yet verified or locked |
| Transitive dependencies | Record all installed distributions; numba/llvmlite/SHAP dependencies resolve without constraint relaxation | Kaggle resolver pending |
| Dependency check | `python -m pip check` exit 0 in the isolated final environment | Local check passed; repeat on Kaggle |
| Source compilation | `python -m compileall -q src` succeeds | Prepared; local source compiled during regression/import verification |
| Full regressions | 295 tests, zero failures/errors/skips from complete root copy | **295 passed** on exactly the same tracked tree; actual Kaggle rerun pending |
| Synthetic core compatibility | sklearn clone and 3-fold toy CV, V3 exact-k selector, native XGBClassifier, finite probabilities and trusted toy serialization | PASS locally: constructed-data clone/CV, exact-k selector, native XGBoost and serialization |
| Synthetic SHAP compatibility | Native V3 permutation/Independent-masker callback, plots, shape and probability additivity | BLOCKED locally by absent SHAP; Kaggle pending |
| Synthetic LIME compatibility | Native V3 categorical callback, 1,000 perturbations/case, finite output and HTML/PNG export | BLOCKED locally by absent LIME; Kaggle pending |
| Complete environment lock | Exact versions for every dependency, wheel hashes/tags and full Python identity | First Kaggle resolution is a candidate, not a pre-existing verified lock |
| Offline replay | Fresh venv installs only hashed wheels; installed versions exactly equal resolved set | Notebook prepares and checks it; pending execution |
| A4/A5 environment continuity | Same Python major/minor and exact numpy/pandas/sklearn/XGBoost/SciPy/joblib; M5 freezes all packages | Install explanations **before** A4; no upgrade between stages |

Candidate package versions observed locally:

| Package | Version | Verification limit |
|---|---|---|
| XGBoost | 3.2.0 | Installed; not official full-data training evidence |
| scikit-learn | 1.9.1 | Installed; within `>=1.5,<2` |
| numpy | 2.4.6 | Installed; within `>=1.26,<3` |
| pandas | 2.3.3 | Installed; within `>=2.0,<3` |
| scipy | 1.17.1 | Installed; within `>=1.12,<2` |
| matplotlib | 3.11.2 | Installed; within `>=3.8,<4` |
| joblib | 1.6.0 | Installed; within `>=1.3,<2` |
| PyYAML | 6.0.3 | Installed; within `>=6,<7` |
| nbformat | 5.11.1 | Installed; within `>=5,<6` |
| pytest | 9.2.0 | Installed; within `>=8,<10` |
| SHAP | Not installed | Merged requirement `>=0.46,<1`; exact compatible version unresolved |
| LIME | Not installed | Merged requirement `>=0.2.0.1,<1`; exact compatible version unresolved |

Build tools observed locally are pip 26.3, setuptools 84.2.1, wheel 0.48.0 and
packaging 26.3. These candidate constraints are separate preparation files; they
do not change the merged dependency definitions or scientific protocol. If a
compatible Linux environment cannot satisfy them, retain the failure and review
a new environment profile. Do not call an untested resolution reproducible.

## Canonical dataset and split

| Check | Acceptance criterion | Local result (selected source has identical bytes) |
|---|---|---|
| Input discovery | Exactly one valid binary CSV under read-only `/kaggle/input`, or explicit path resolving ambiguity | Notebook discovery prepared; local canonical CSV exists |
| File name | `diabetes_binary_health_indicators_BRFSS2015.csv` | PASS |
| Full CSV SHA-256 | `19f367e3e3350768f0c144c5d73ee5b355f67a57eaaa86ca7bd8aec594d8b1d0` | PASS |
| Population/schema | 253,680 rows; 21 original features plus `Diabetes_binary`; both binary labels; no missing/nonfinite/invalid domain values | Native loader PASS |
| Label policy | Preserve original labels; binary 1 described as supplied survey label | Preserved; creator clinical dictionary remains unverified |
| Shared NPZ SHA-256 | `26f95eee418ae5510ce7e2f27369f02cf3385104dadb0b327715ef924c11bae3` | PASS |
| Active split manifest hash | Match selected source bytes; do not substitute historical reference manifest | Selected active manifest SHA-256 `34f958e9975a8df8af5bf021f4c230478bdf30fce08e3e85f3c063bb95c36996` |
| Exact counts | Train 177,576; validation 38,052; test 38,052 | PASS |
| Original-row index space | Integer positions, in bounds, unique within each split | PASS |
| Coverage/disjointness | Every original row exactly once; zero cross-split original-row overlap | PASS |
| Membership **and order** | Archive exactly equals B v9 two-stage stratified 70/30 then 50/50 recipe, seed 42, returned order preserved | PASS; recipe reproduction is an in-memory verifier, never a replacement archive |
| `.npy` and ordered-array hashes | Match all six frozen hashes below | PASS |
| Class counts | Train 24,742 positive / 152,834 negative; validation and test each 5,302 / 32,750 | PASS; counts only, no held-out model scores |
| Input stability | Recheck CSV/archive/manifest hashes after verification | PASS locally; required in Kaggle |

| Split | Normalized ordered int64 SHA-256 | Original `.npy` SHA-256 |
|---|---|---|
| Train | `5ea5ac1de34615247c9e124d4a2fddf258ead135cd24bbebcf590ecf515d1b80` | `a38179b95ad36c91e9f854fb04f5b5363ee0a1a914d6aecddad7927d0e06980c` |
| Validation | `56cb4605bdf7b9bf478978472c1f2328430094e5deeeeba7a2eb29a3df887431` | `79f88fe005e85637edf0e9025e577016ce87cfe6cd77afe99d84e85f3b7baedd` |
| Test | `d9f140366835500bb3cf1b73776ea0a2d5d0851300209d4a1d5926ca3e97f08c` | `3fec435659e49612f6e30653c519188d7dc8218cbd398bcdae2f7509ab1d3c87` |

Identical feature vectors across splits do not establish respondent identity.
Do not deduplicate, relabel, replace the primary split with GroupSplit, or use the
completed training-only sensitivity result for primary model selection.

## Outputs and status

- A new UTC timestamp + UUID identifies every preparation run. Evidence files use
  exclusive creation, and official A4/A5 paths must not exist before execution.
- Record source, protocol/amendment, dataset/split, environment/wheel and command
  identities in separate **PREFLIGHT_ONLY** manifests. Commands remain printed.
- Hash all exported files; hash the archive separately to avoid circular hashes.
  Download the archive, index and checksum file; verify them after download.
  Retain the separate final `M5_KAGGLE_READINESS.json`, issued after ZIP/member
  verification. It includes the export identities without circular hashing.
- The Kaggle export includes the complete synthetic compatibility outputs under
  `SYNTHETIC_ONLY_compatibility`; their manifests and plots remain toy evidence.
- Mark **READY FOR OFFICIAL RELEASE REVIEW** only after every target preflight
  check passes. Native PENDING authorization may be correctly enforced and still
  requires separate scientific approval before official execution.
- Any missing source, failed lookup, dependency/compatibility failure, input
  mismatch, regression failure or incomplete replay keeps status **BLOCKED**.

The local [evidence summary](evidence/local_validation_summary.json) records the
295 source regressions, preparation safety checks, exact inputs, environment
limitations and preservation checks. It is separate from the unexecuted Kaggle
acceptance checklist.

