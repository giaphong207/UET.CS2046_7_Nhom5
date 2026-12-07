# A4 V4 final remediation review — DEV approval pending

This package is for team review, not authorization. FINAL release is PENDING. No canonical-data DEV training, held-out scoring, held-out bootstrap, or official A5 was executed in this remediation cycle. The complete proposed subject is `authorization_subject.json`; it supersedes all earlier subjects. Explicit team confirmation is required for the REDUCED 1e-12 numerical tolerance, the scientific decisions in the amendments, and the alternative provenance described below. An authorization record must bind the exact new subject and have real approver, time and reference; see `A4_DEV_AUTHORIZATION_REQUEST.md`.

## Decision and measurement contract

`v4_support/protocol_v4.json` records all ordered values and fixed estimator settings; `v4_support/ordered_tuning_grids.json` enumerates 32 configurations. The code evaluates all folds and chooses using unrounded means and first exact tie. FINAL uses highest unrounded validation AP, then fewest features, then B1, B2, B3, A2, A3-15, A3-10, A3-5. A3-21 is diagnostic only. REDUCED chooses the smallest eligible k in 5, 10, 15 against A2, with AP tolerance 0.01 plus 1e-12 numerical tolerance; otherwise A2. The 1e-12 requires explicit team confirmation.

The five prospective paired comparisons are B2_minus_B1, B3_minus_B1, A1_minus_B3, REDUCED_minus_A2 and FINAL_minus_B3. The future held-out procedure is 1000 attempted resamples with replacement, seed 42, shared indices for all comparisons, single-class draws excluded without replacement, and a 95% linear percentile interval over valid draws. Identical aliases have exact zero differences and interval. This is a specification only: DEV does not run a held-out bootstrap.

The validation threshold grid is `np.linspace(0.01, 0.99, 199)`, maximizing positive-class F2, selecting the smallest threshold on exact ties, and predicting positive at probability >= threshold. Reference metrics use 0.5. Output includes F1-macro, MCC, balanced accuracy, TP, TN, FP, FN, and the other measures listed in the protocol. Precision, recall, F1, F2 and F1-macro use zero for undefined denominators; sklearn MCC returns zero in its degenerate case. Specificity and ROC AUC are NaN when undefined. Threshold search requires both classes. A1's primary validation report uses the reference 0.5; the search is recorded for each arm, including A1/A2 aliases.

## Capacity and provenance

Actual code performs 96 baseline CV fits (30 LR, 30 RF, 36 XGBoost), three full-training baseline refits, one B0 dummy fit, and one weighted full-training XGBoost A1 fit (A2 aliases A1). A3 has four k values and three folds: 12 ranker fits plus 12 downstream weighted XGBoost fits, followed by four full-training ranker fits plus four downstream refits. Thus 133 estimator fits total including the dummy; 70 are XGBoost fits, 33 weighted (one A1 plus 16 rankers and 16 downstream). Selection, validation predictions, threshold curves, tables, compressed model serialization and hash-verified ZIP export add time and disk. These are counts, not timing measurements.

Prior measured environment: effective CPU quota 4 cores, cgroup memory limit 30 GiB, approximately 17 GB free disk, two worker threads, Python 3.13.18 and XGBoost 3.2.0. These are measurements from the previously reviewed evidence, not guarantees for a future session. Kaggle's official [Notebooks documentation](https://www.kaggle.com/docs/notebooks) describes 12 hours for CPU/GPU notebook sessions and 20 GB autosaved `/kaggle/working` space; actual session/account constraints can vary and should be checked at execution. Session limit, free space, memory and output quota are different quantities. No real-data workload timing or artifact-size measurement establishes completion within limits. Runtime is unknown; full-run feasibility is unproven. If a runtime estimate is necessary for approval, prepare a separately approved bounded training-only benchmark, with predefined sample, fits, time and resource cap; do not run it under this authorization request.

Do not invent Kaggle session identity, image ID, quota or time-limit fields. M5 preflight records missing metadata as blocked in its own readiness report. For team acceptance as alternative provenance, retain actual saved-version ID/URL when available, exact input dataset identities and hashes, source and transport hashes, package/environment evidence, UTC timestamps and execution logs, resource readings and output inventory. These do not prove an unavailable session identity or account quota; acceptance is a team decision. Capture any missing fields honestly.

## Execution and caveats

The revised notebook accepts the source input as its ZIP or Kaggle-unpacked directory, checks manifest, encoded and decoded payload hashes and each extracted source member, then runs synthetic tests and prints the subject. Set the authorization input only after explicit human approval. Each run uses a new uniquely named immutable working directory; the result path must not exist. Use Save & Run All after inputs and approval are attached. The M5 startup diagnostic records a known nonfatal base `sitecustomize`/missing `wrapt` warning; do not install wrapt to silence it. The original audited 48-package profile remains unchanged; do not install imbalanced-learn. A clean Kaggle Save & Run All replay of this revision has not been performed here. The notebook's M5 readiness may still show missing provider metadata as blocked, even where V4 can proceed with separately accepted evidence.

## Approval checklist

- [ ] Independently verify `SHA256SUMS` and the source bundle / notebook checksums; compare the emitted subject with `authorization_subject.json`.
- [ ] Review ordered grids, fixed settings, synthetic test log, decisions and five prospective comparisons.
- [ ] Explicitly confirm the 1e-12 REDUCED numerical tolerance and all amendment decisions.
- [ ] Review resource evidence, unknown runtime and provider limits; approve a separate bounded benchmark if needed.
- [ ] Accept alternative provenance explicitly or obtain the actual missing provider metadata; never fabricate it.
- [ ] Issue a real human DEV-only approval binding the exact new subject, then attach as read-only input.
- [ ] Confirm held-out scoring, held-out bootstrap and official A5 remain unauthorized; FINAL release remains PENDING.
