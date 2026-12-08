# M5 execution-readiness report

Date: 25 November 2026, Asia/Ho_Chi_Minh.

**Status: BLOCKED — NOT READY FOR OFFICIAL RELEASE REVIEW.**
Preparation is bound to the user-designated V3 source, but live upstream
verification and actual Kaggle preflight remain outstanding. No official A4/A5, held-out model
evaluation, official SHAP/LIME run, commit, push or merge was performed.

## Source verification and changed repository state

| Reference | Exact identity | Interpretation |
|---|---|---|
| Active branch | `fix/revert-pr5-main` | Preserved without checkout/reset |
| HEAD | `da30ab612fb4ade10602327824e8135babc8da13` | Reverts PR #5 integration |
| Local main | `d3ca70d0f86d22a634c12bbf0a2d3d1201e18712` | Preserved PR #5 merge |
| Cached origin/main | `0e39f5c2fbdb007393597e9585ccb7a279ea35b0` | PR #8 merged the revert; tracked tree is empty |
| Latest live origin/main | Unverified | Default lookup failed DNS; elevated read-only lookup was not executed because automatic approval review failed with service error 503 |
| User-designated M5 source | `614ff78e25af65502bb20b995b003dcca922b75c` | Cached `origin/Hưng`; PR #7 V3 merge; complete tree available |

The user designated the PR #7 V3 merge on Hưng. It has exactly the same complete
62-file tracked tree as the tested PR #5 reference:
`e5517d9bba83479174f7921e6cc84044a4e6d43f`. The read-only diff is empty.
Software, dataset and protocol checks on that identical tree apply to the selected
source; official experiments were not rerun.
The existing checkout, ignored datasets, historical documents and sealed real
training-only sensitivity artifacts were preserved.

## Inspected V3 scientific and software contract

The merged root/component READMEs, `A2_protocol_v3.yaml`,
`PROTOCOL_AMENDMENTS_V3.json`, source identity, canonical split verifier and native
release gate were inspected from the byte-identical V3 reference and verified
against the selected tree. Native protocol validation passed. It retains original rows/labels, exact shared split, training
AP ranking with 3 stratified folds, actual XGBoost B3, validation F2 with smallest
exact-tie threshold, weighted B3-configured fold-local exact-k gain selection,
validation final selection, and three fixed same-run paired AP bootstrap pairs.
SHAP stays 500/100 and LIME 1,000 samples/case. None was changed by M5.

| Selected V3 identity | SHA-256 |
|---|---|
| Native source files | `993961640a66d4eafc7d5c3a34d6ef72c81cc295426e99091e0d8d40e69fa7a1` |
| Complete root source archive | `1e1f00f15939fc6f738a1a43d3d0404631f3fdc47a38ed4dce7cc977e00e90dd` |
| Source snapshot manifest | `20f561f998d2374e2d01d1316244752ca357e635c4f27b843e7615d08e40ecae` |
| V3 YAML | `77cc4f865fd74ab8a3704d54b69a471c613dffff4efd912017a4f4eb159b758c` |
| V3 amendments | `92301e9ccb561cee06c7d94b3247295fe534a7c90133bb17ddb5c1763a7c6add` |
| Canonical CSV | `19f367e3e3350768f0c144c5d73ee5b355f67a57eaaa86ca7bd8aec594d8b1d0` |
| Canonical NPZ | `26f95eee418ae5510ce7e2f27369f02cf3385104dadb0b327715ef924c11bae3` |
| Active shared manifest | `34f958e9975a8df8af5bf021f4c230478bdf30fce08e3e85f3c063bb95c36996` |

Historical amendments' `reference_input_sha256` fields identify earlier reference
inputs. They are not replacements for the current active manifest/source hashes.
Prior training-only sensitivity source identity is likewise historical; it is not
reused as the identity of a new official A4/A5 run.

The native `decisions.official_run_release.status` remains **PENDING**. Calling
`require_official_release()` refused without fitting/scoring or altering the
amendment. Software implementation approval and real training-only sensitivity
authorization do not authorize official training or held-out evaluation.

## Preparation deliverables

- `M5_Kaggle_Preparation.ipynb`: executable preparation cells for standard-library
  runtime setup, complete source discovery/copy, byte identities, live upstream
  lookup, isolated root installation, exact dependency lock/wheelhouse/offline
  replay, CSV discovery, canonical split verification, dependency checks, synthetic
  compatibility, regressions, command preparation, manifests and artifact export.
  It has empty outputs and no executable official A4/A5 invocation.
  Actual Kaggle notebook/session/image identities and declared time/output quotas
  must be supplied; the final seal refuses readiness when these are missing.
  The final target readiness report is issued separately after ZIP/member hash
  verification, with export identities and no circular archive hash.
- `m5_preflight.py`: source/environment/dataset/gate/synthetic compatibility checks
  and an unexecuted official argument plan. Canonical data enters only verification;
  compatibility fits use constructed synthetic rows.
- `build_m5_bundle.py`: reproducible complete root archive and bound notebook from
  an explicit available Git commit; reads objects without Git mutations or network.
- `requirements-kaggle-core.constraints.txt` and tool constraints: exact locally
  observed candidate versions, outside the locked protocol/source package.
- `ENVIRONMENT_DATASET_CHECKLIST.md`: complete acceptance criteria, package status,
  frozen original-row/array identities and target runtime checks.
- `OFFICIAL_A4_A5_EXECUTION_PLAN.md`: explicit scientific release scope, intact
  native gate, full unexecuted commands, stage order and artifact contract.

The complete root source bundle is bound to the supplied commit and its file
identities. The notebook uses this immutable source even if branch heads advance;
latest origin/main is recorded separately. The local checkout is preserved.

## Verification and practical limits

The exact tracked tree of the selected V3 source passed **295 regression tests** on the local Mac
in 458.94 seconds. Local `pip check` reported no broken requirements. Canonical
full-byte and shared split verification passed again: **253,680 rows**, exact
**177,576 / 38,052 / 38,052** split counts, complete original-row coverage, zero
cross-split row overlap, original `.npy` hashes and exact two-stage membership and
returned order. No held-out model performance was computed by these checks.

Local synthetic compatibility passed for native XGBoost, sklearn clone/3-fold CV,
the exact-k V3 selector and trusted model serialization using constructed data.
Local Python is 3.11.15; XGBoost is 3.2.0 and scikit-learn is 1.9.1. SHAP and LIME
are not installed; their exact versions and compatibility cannot be claimed.
Their merged bounded requirements are resolved only in the prepared isolated
Kaggle workflow, then recorded, hashed and replayed before acceptance. Linux
installation, full dependency resolution, actual native-callback XAI compatibility
and target regressions remain unverified. Toy success, when available, establishes
only software compatibility; it cannot establish the official 500/100 SHAP run or
full-data compute/time capacity.

Notebook compilation, source identity agreement, native gate refusal, helper
verification, execution safety and artifact integrity are checked locally and
recorded as preparation evidence. Any failures are retained and corrected in
preparation code; the locked V3 source and scientific choices remain unchanged.

All **9 preparation safety/integrity checks pass**, including empty notebook
outputs, bound helper/archive/manifest identities, refusal of both official
entry points, native gate enforcement, write-once evidence, existing-output
refusal and incomplete-source/wheelhouse rejection. The initial empty-tree
builder error is retained in the evidence history; preparation code now rejects
that source explicitly. The source regressions remain **295 passed**; unchanged
modeling regressions and synthetic fits were not repeated for notebook-only edits.

The final local environment check uses the shipped helper and passes the merged
Python requirement and all installed core requirements. Its only failures are
the missing SHAP/LIME imports and distributions. Historical synthetic evidence
records its original helper digest; it is not relabeled as a new experiment.
Four export fixture checks passed, including corrupt-member rejection before a
final readiness report and retention of a BLOCKED preflight status. All **38
protected existing files** retained their SHA-256 values; the observed Git refs,
branch, HEAD and empty staging state are unchanged.
See [local validation evidence](evidence/local_validation_summary.json) and the
included JUnit/results files. The bundle's separate
`preparation_artifact_checksums.json` indexes every packaged file and its ZIP.

## Exact remaining blockers

| Blocker | Needed to resolve it |
|---|---|
| Live origin/main and source-ref state are unverified | Successful authorized read-only lookup; approval-review service/network must work, or provide independently verifiable current remote evidence. User-designated source stays fixed at PR #7 on Hưng; no branch repair is required |
| SHAP/LIME and transitive environment unverified | Resolve within unchanged merged bounds, import actual packages, pass native V3 synthetic callbacks; retain exact versions |
| Kaggle reproducibility checks unexecuted | All target setup/install/hash/split/dependency/compile/regression checks, hashed Linux wheelhouse and successful offline replay |
| Kaggle session/context and quota evidence missing | Record actual notebook version, session/image identifiers, CPU/RAM/disk and time/output limits before preflight can pass |
| Full-run resource review incomplete | Review measured resources and declared Kaggle quotas against the unchanged full protocol before official execution; recording them does not establish full-data capacity |
| Official scientific release PENDING | Separate genuine authorization for A4 training **and** held-out scoring and the fixed A5 analysis, recorded in a reviewed source revision; then rebuild identities and rerun preflight |

Only after **every preflight acceptance check passes** may the target report say
**READY FOR OFFICIAL RELEASE REVIEW**. Correctly enforcing a PENDING native gate
is a preflight success, but scientific authorization is still required before any
official command. This report does not grant it.

Historical LightGBM test exposure and unverified clinical label semantics remain
interpretation limits. Optional C imports and extra bootstrap pairs remain excluded
and do not require approval for the unchanged core execution plan.

Automatic approval review failed for the read-only live GitHub lookup with a 503
review-service error; the lookup was not executed. This was not an unsafe-action
determination. Its unresolved effect is that latest remote state remains unknown.
