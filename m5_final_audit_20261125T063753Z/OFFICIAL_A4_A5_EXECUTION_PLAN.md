**Official A4/A5 plan — PREPARED, NOT EXECUTED; scientific authorization PENDING.**

The final preparation notebook prints commands from the unchanged audited native planning helper. The preparation capture guard refuses official runner commands. The native `require_official_release()` gate also remains unchanged; no source/protocol/amendment/selection setting is altered here.

Before either template can be used, require an independently verified clean Kaggle preflight/export, actual session/image/quotas and capacity review, group protocol/FINAL alignment review, and explicit training **and** held-out authorization. Current A4 trains, selects on validation, freezes `selection_lock.json` and then scores the held-out test in the same invocation. It cannot be released with training-only permission. A5 also requires held-out authorization. The aggregate native release decision must reflect genuine separate approvals in a reviewed source revision; do not edit PENDING to APPROVED inside Kaggle. Rebind source/archive/notebook hashes and rerun preflight after that authorized source change.

The immutable path contract is:

```text
/kaggle/working/<new RUN_ID>/UET.CS2046_7_Nhom5/
/kaggle/working/<new RUN_ID>/venv_frozen.<unique suffix>/bin/python
/kaggle/working/<new RUN_ID>/official/a4_v3_993961640a66/
/kaggle/working/<new RUN_ID>/official/a5_v3_993961640a66/
```

These current-source stage paths are reserved conceptually and remain absent during preparation. A source revision changes the source identity suffix. Retain partial/failed runs and use a new paired root on retry. A4 and A5 must use the same complete source, exact Python/profile and all frozen distribution versions; no intervening package installation or refit is permitted.

The following are **blocked templates**. Their placeholder variables are resolved and printed by cell 10; no shell execution cell is supplied:

```bash
"$M5_FROZEN_PYTHON" "$M5_REPO/research/lead_modeling/a4_a5/scripts/run_a4.py" \
  --data "$M5_DATA" --output-dir "$M5_A4_OUTPUT" --trials 10 --cv 3 \
  --shared-split-indices "$M5_REPO/shared_splits/shared_split_indices.npz" \
  --shared-split-manifest "$M5_REPO/shared_splits/shared_split_manifest.json"

"$M5_FROZEN_PYTHON" "$M5_REPO/research/lead_modeling/a4_a5/scripts/run_a5.py" \
  --data "$M5_DATA" --a4-dir "$M5_A4_OUTPUT" --output-dir "$M5_A5_OUTPUT" \
  --bootstraps 1000 --shap --lime --shap-samples 500 --shap-background-samples 100
```

Exact historical prepared command arrays are in `original_export/evidence/plan.json`; fresh source-bound arrays and paths will be in the revised run's numbered native plan and `runtime_manifest.json`. Do not run the historical paths. The approved current CSV/split hashes are `19f367e3e3350768f0c144c5d73ee5b355f67a57eaaa86ca7bd8aec594d8b1d0` and `26f95eee418ae5510ce7e2f27369f02cf3385104dadb0b327715ef924c11bae3`.

After genuine release, the operator sequence is:

1. Confirm current reviewed source/lock/input hashes, absent stage paths, recorded approvals and unchanged native gate behavior. Confirm resource/export capacity for both stages.
2. Execute A4 once outside the preparation notebook. Preserve all native manifests, original-row/fold IDs, CV traces, selector models/rankings, threshold curves, fitted models, selection lock and prediction artifacts. Stop if incomplete; do not proceed to A5.
3. Confirm completed A4 integrity and selection lock before trusted artifact loading. A5 verifies source/library identities, exact cases/order/labels, XGBoost/selector internals, locked thresholds and scores. It performs no refit or selection.
4. Execute A5 once using the same source/environment and completed A4 directory. Preserve all 1,000 attempted paired draws/exclusions, exact B2−B1/B3−B1/FINAL−B3 comparisons, official SHAP 500/100 metadata/arrays/plots, and LIME 1,000-per-case evidence.
5. Export both complete stage directories and the runtime/source/protocol/amendment/exposure/environment manifests to a new archive. Index/hash every file and verify every archived member. Hash the ZIP externally to avoid circular checksums. Preserve failed/partial outputs and provider version/session provenance.

Locked science remains original rows/labels and split order; AP ranking with 10 configurations/family and three training folds; unweighted B3 XGBoost and controlled A1 weighting; fold-local B3-configured weighted gain ranking for k=21/15/10/5; smallest eligible k within 0.01 validation AP of A2; validation positive-class F2 with smallest exact-tie threshold; prespecified FINAL candidate/tie order; three same-run paired AP comparisons and 1,000 attempts. No quick/demo/allow-smoke flags, lower-level fitting escape, reduced official budgets, C historical metric imports or extra bootstrap pairs are authorized.

For group alignment, require identical prediction original-row IDs **and order**, labels, source/run identity, population, learner settings, feature schema and threshold provenance. A4's internal baselines currently support the three locked pairs; C import/secondary pairs stay PENDING. C's preserved S4 source hashes match its QA record, which used B v15 synthetic data. B v16 identity and common FINAL interoperability are unverified. Ordinary SMOTE can create fractional binary/ordinal codes, and stacking requires resampling isolation within inner folds; resolving this is a reviewed scientific task, not a change made in M5.
