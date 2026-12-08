# Official A4/A5 execution plan — prepared, not executed

Status: **BLOCKED**. Source is bound to user-designated V3 commit
`614ff78e25af65502bb20b995b003dcca922b75c` (cached `origin/Hưng`, PR #7). Live
upstream verification and actual Kaggle preflight remain pending. The selected
source scientific release gate is **PENDING**. No command in this plan has been executed by M5.

## Source binding and preparation

1. Use user-designated source `614ff78e25af65502bb20b995b003dcca922b75c`. Its
   complete tracked tree is available locally and exactly equals the tested PR #5
   tree. The full root source archive is bound to this immutable commit.
2. Record branch/HEAD, cached and live origin/main and the selected source ref.
   The user explicitly selected the V3 source on Hưng while main is reverted.
   A live lookup remains required; source stays frozen if moving refs advance.
3. Use `build_m5_bundle.py` with that explicit commit to create a complete root
   archive, source manifest and bound notebook. The builder refuses component-only
   or incomplete V3 trees. Never assemble a source bundle from leftover untracked
   directories or a mixture of branches.
4. Attach the preparation bundle privately to Kaggle and mount the original CSV
   separately. Fill cell 1's actual Kaggle context and quota fields, then run all
   **preparation** cells. Package installation, data discovery,
   byte hashes, exact canonical split verification, dependencies, offline lock
   replay, synthetic compatibility, and all 295 regressions must pass there.
5. Export the preflight evidence and review the source, environment and session
   resources. A review-ready status is not scientific permission to train or score.

The Python package lives at root `src/diabetes_research/`. Protocol assets,
amendments, scripts, tests and historical documents are in
`research/lead_modeling/a4_a5/`; canonical split assets are in root `shared_splits/`.
The source archive must preserve this complete layout. All package operations and
commands use that root. A Python wheel or research-component-only copy is insufficient.

## Required scientific authorization

The exact native gate is:

```text
research/lead_modeling/a4_a5/config/PROTOCOL_AMENDMENTS_V3.json
  decisions.official_run_release.status == APPROVED
src/diabetes_research/provenance.py: require_official_release()
```

Current selected V3 decision:

```json
{
  "status": "PENDING",
  "reason": "No authorization for official full-dataset A4 training or held-out scoring; primary selector implementation is ready subject to synthetic validation"
}
```

Before official execution, the accountable scientific reviewer must record a
genuine decision authorizing the following scope. Record reviewer identity,
decision/date/timezone, source commit and file identity, protocol/amendment
identity, dataset/split hashes, environment lock, paired run IDs, and permitted
training/evaluation/analysis scope. These fields are a review record recommendation;
the existing native machine check remains the exact status check above.

- Official full-population A4 training **and held-out scoring**, with all frozen
  V3 decisions and the 10-trial/3-fold plan. A4 is not a training-only entry point:
  it scores held-out cases after writing its pre-test selection lock.
- A5 on that same completed A4 run: exactly three same-run paired AP comparisons,
  1,000 bootstrap attempts, fixed seed 42 and marginal 95% percentile intervals,
  plus SHAP 500 explained / 100 training-background rows and LIME 1,000 samples/case.
- Acknowledgment that historical B v9 LightGBM test scores have already been seen.
  This run cannot establish an untouched confirmatory test, clinical diagnosis,
  causal explanation, or XGBoost provenance for those historical LightGBM scores.

The implementation approval and prior training-only GroupSplit authorization do
not authorize these official experiments. A user-designated approved **software**
commit also does not infer official scientific execution permission.

M5 does not edit the YAML/amendments or create approval signatures. A later,
separately authorized reviewed source revision must carry the real release
decision. Changing its bytes changes source identity: rebuild the bundle and
rerun target preflight before A4. Do not flip PENDING in Kaggle, monkeypatch the
gate, use `--demo`, `--quick` or `--allow-smoke`, or invoke a fit helper to evade it.
No commit, push or merge is authorized by this preparation task.

## Frozen behavior

| Stage | Preserved V3 behavior |
|---|---|
| Population/split | All 253,680 original rows/labels; exact archived original-row split 177,576 / 38,052 / 38,052; no deduplication or relabeling |
| Baselines/search | Internally fit B0, scaled unweighted B1 LR, unweighted B2 RF and actual unweighted B3 XGBoost; AP ranking; 10 requested trials/family; shuffled stratified training CV, 3 folds, seed 42 |
| Weighting/threshold | A1 adds fold/full-training label-local class weighting; A2 shares fitted scores and uses validation positive-class F2, beta 2, ascending 199-point `linspace(0.01,0.99)`; exact ties choose smallest threshold |
| Features | Fold-local weighted B3-configured XGBoost gain SelectFromModel; exact k=21/15/10/5; original-column ties/order; smallest validation-eligible k within 0.01 AP of locked A2; A2 fallback |
| Final model | Highest validation AP; exact ties follow B1, B2, B3, A2, selected primary A3; no held-out selection |
| Lock/evaluation | Source/fit/fold/feature/threshold decisions written and bound by `selection_lock.json` before test scoring |
| A5 | Validate bytes/source/environment/cases/labels/locked decisions before trusted pickle loading; recompute probabilities; no fit, tuning or model/feature/threshold selection |
| Bootstrap | Exactly B2−B1, B3−B1, FINAL−B3; same A4 and original test cases; 1,000 attempts; seed 42; paired common draws; exclude single-class draws without replacement |
| Explanations | SHAP permutation, 500/100, chunk 25, prediction batch 2,048; LIME separately 1,000 perturbations/case |
| Sensitivity | Prior real GroupSplit result stays separate training-only evidence; no new sensitivity run or primary-selection use |

ANOVA remains secondary QA; C baseline import and additional bootstrap pairs
remain outside this execution plan. Creator-level clinical label semantics are
unverified, so use the supplied survey-label wording and original labels.

## Official commands — do not execute during M5

The bound notebook's `plan` cell produces exact argument arrays and shell commands
using the sealed interpreter, discovered canonical CSV and fresh paths. The
following shows the complete command shape. Replace placeholders only with those
source-bound generated paths after review; these are **unexecuted templates**.

```bash
"$FROZEN_PYTHON" "$REPO_ROOT/research/lead_modeling/a4_a5/scripts/run_a4.py" \
  --data "$DATA" \
  --output-dir "$A4_OUTPUT" \
  --trials 10 --cv 3 \
  --shared-split-indices "$REPO_ROOT/shared_splits/shared_split_indices.npz" \
  --shared-split-manifest "$REPO_ROOT/shared_splits/shared_split_manifest.json"

"$FROZEN_PYTHON" "$REPO_ROOT/research/lead_modeling/a4_a5/scripts/run_a5.py" \
  --data "$DATA" \
  --a4-dir "$A4_OUTPUT" \
  --output-dir "$A5_OUTPUT" \
  --bootstraps 1000 --shap --lime \
  --shap-samples 500 --shap-background-samples 100
```

Working directory is `$REPO_ROOT`. `$FROZEN_PYTHON` is the new offline-replayed
venv's `bin/python`. Paths share a new `m5_<UTC timestamp>_<UUID>/official/` parent;
stage names include the native source digest. The notebook allocates the parent
run root and records the two intended output paths without creating stage outputs.
It uses a refusal guard against running the official entry points.

After separate authorization, an operator must recheck the native gate and all
source/dataset/environment identities, confirm both stage paths do not exist,
execute A4 once, inspect its completed native manifest and selection lock, and
then execute A5 from exactly that A4 directory. Install SHAP/LIME before A4;
do not change packages or source between stages. A5 rejects mixed source/model
environments. Failed or partial stage directories remain preserved; retries use
new paths. A5 completion requires its final manifest and requested SHAP/LIME
artifacts, not merely some bootstrap files written before a later error.

## Runtime manifests and artifact export

The preparation export records:

- Setup/platform/hardware and live source lookup; full source archive and tracked
  file/native identities; exact dataset and ordered split identities.
- All package versions, pip check/freeze/inspect, build-tool versions, wheel
  hashes/tags, exact hashed lock and successful offline replay.
- Native release-gate inspection, synthetic-only compatibility results, regression
  logs/JUnit counts, complete synthetic output directories, printed command plan
  and final preflight status.
- A per-file artifact index and a separate final ZIP SHA-256; neither manifest
  attempts to hash itself circularly.

The ZIP contains the pre-export checklist. The separate final
`M5_KAGGLE_READINESS.json` is created only after ZIP membership and every member's
hash pass. Download it with the ZIP, index and checksum file. A missing final
report means export verification did not complete.

For a future official pair, retain **both complete stage directories**. A4 must
retain `manifest.json`, `runtime_config.json`, `source_identity.json`,
`versions.json`, protocol/amendment/exposure snapshots, CSV/split/source-row/fold
identities, CV/selector artifacts, validation/F2/feature selection, fitted models,
`a2_reference_lock.json`, `selection_lock.json`, and test predictions/reference
metrics. A5 must retain `manifest_a5.json`, its source A4 binding and artifact
verification, analysis/source/environment manifests, bootstrap table/summary/
exclusions, subgroup/error/case artifacts, and complete SHAP/LIME outputs.

Download all outputs before the Kaggle session is discarded. Verify the ZIP
checksum, then every indexed file; retain notebook version, logs and image/session
identity. Keep the artifacts private for release review. A prepared command plan,
preflight ZIP, or toy compatibility success is not an official experiment result.

