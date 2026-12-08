# Cross-branch research protocol alignment audit

**Audit timestamp:** 2026-11-18 11:10:24 +07:00 (Asia/Ho_Chi_Minh); 2026-11-18 04:10:24 UTC.

**REQUIRES TEAM DECISION — Recommendation: keep the official A4 run blocked.** Freeze the population, label definition, exact splits, boosting family, feature-ranking procedure and statistical comparisons before official training. Current A4 is a traceable implementation of part of A's available plan, but it is not aligned with B's experiment and cannot be certified against the absent approved proposal. B's existing results must not determine which methodology becomes primary.

## 1. Scope, provenance and limits

| Item | Audited identity / finding | Status |
|---|---|---|
| A working branch | `feature/lead-modeling-a`; clean tracked working tree at inspection | CONFIRMED |
| A HEAD | `2b8036d2f22401ceb57472de8e9572d7b897f4af` | CONFIRMED |
| B inspected ref | Locally cached `origin/Thành`, full commit **`3e72683caf5cefcd4c05becacd152b2cff7afb9b`**, commit date 2026-11-13 22:16:47 +07:00 | CONFIRMED |
| Remote freshness | **NOT VERIFIED.** This cached ref is not claimed to represent the latest GitHub state. | POTENTIAL RISK |
| Fetch limitation | Both scoped fetch attempts were prevented from executing by automatic approval-service failures: first HTTP 503, then a `content-blocked` service error. A read-only `git ls-remote` failed to resolve GitHub. These were review/service failures, not a determination that fetching was unsafe. The user subsequently authorized completion against the cached commit and prohibited further fetching. | CONFIRMED |
| Official proposal | `De_cuong_Diabetes (1).pdf` was not found in the inspected project files, cached B/main/QA trees or reachable PDF/Word history. A's YAML names it, but marks itself `research_plan_only`. Secondary documents quoting it do not authenticate approval. | CONFIRMED |
| Local CSV | Present as an ignored file; inspected read-only, including full-file SHA-256 and population checks | CONFIRMED |
| A research outputs | `research/lead_modeling/a4_a5/results/` contains only `.gitkeep`; no official A4/A5 output was available there | CONFIRMED |
| Work performed | Source/report inspection, PDF/Word text extraction, in-memory preprocessing and split reconstruction, binary split-array inspection, and a six-row preprocessing example. No model fitting, full experiment or notebook execution. Only this new audit document is written. | CONFIRMED |

Status labels throughout: **CONFIRMED** means directly established for the inspected bytes or the stated in-memory check; **POTENTIAL RISK** means an implication or validity concern whose extent is not established; **REQUIRES TEAM DECISION** means a proposed scientific choice or approval that this audit does not enact. Remote freshness uses the additional verification marker **NOT VERIFIED**.

### Evidence key

Local line numbers refer to the inspected A HEAD. Every B link below is pinned to the full cached commit, not a moving branch URL. PDF citations use page, section and, where specified, per-page text lines extracted by `pypdf`; PDFs do not have native source line numbers.

| Key | File |
|---|---|
| A-YAML | [A2_protocol_v2.yaml](../config/A2_protocol_v2.yaml) |
| A-NOTES | [METHODOLOGY_NOTES.md](METHODOLOGY_NOTES.md) |
| A-CORE | [core.py](../src/diabetes_research/core.py) |
| A-MODEL | [modeling.py](../src/diabetes_research/modeling.py) |
| A-ANALYSIS | [analysis.py](../src/diabetes_research/analysis.py) |
| A-PROV | [provenance.py](../src/diabetes_research/provenance.py) |
| A-VERIFY | [artifact_validation.py](../src/diabetes_research/artifact_validation.py) |
| A-DATA | [data/README.md](../data/README.md) |
| A1-PDF / A2-PDF / A3-PDF | [A1.pdf](../../../../docs/lead-modeling/A1.pdf), [A2.pdf](../../../../docs/lead-modeling/A2.pdf), [A3.pdf](../../../../docs/lead-modeling/A3.pdf) |
| B-SP1 | [report/SP1_survey_report.md](https://github.com/giaphong207/UET.CS2046_7_Nhom5/blob/3e72683caf5cefcd4c05becacd152b2cff7afb9b/report/SP1_survey_report.md) |
| B1-R | [report/B1_EDA_report.md](https://github.com/giaphong207/UET.CS2046_7_Nhom5/blob/3e72683caf5cefcd4c05becacd152b2cff7afb9b/report/B1_EDA_report.md) |
| B23-R | [report/B2_B3_experiment_report.md](https://github.com/giaphong207/UET.CS2046_7_Nhom5/blob/3e72683caf5cefcd4c05becacd152b2cff7afb9b/report/B2_B3_experiment_report.md) |
| B4-R | [report/B4_feature_selection_report.md](https://github.com/giaphong207/UET.CS2046_7_Nhom5/blob/3e72683caf5cefcd4c05becacd152b2cff7afb9b/report/B4_feature_selection_report.md) |
| B23-C | [code/b2_b3_pipeline.py](https://github.com/giaphong207/UET.CS2046_7_Nhom5/blob/3e72683caf5cefcd4c05becacd152b2cff7afb9b/code/b2_b3_pipeline.py) |
| B4-C | [code/b4_feature_selection.py](https://github.com/giaphong207/UET.CS2046_7_Nhom5/blob/3e72683caf5cefcd4c05becacd152b2cff7afb9b/code/b4_feature_selection.py) |
| B-README | [README.md](https://github.com/giaphong207/UET.CS2046_7_Nhom5/blob/3e72683caf5cefcd4c05becacd152b2cff7afb9b/README.md) |
| B23-OUT / B4-OUT | [report/results/B2_B3/](https://github.com/giaphong207/UET.CS2046_7_Nhom5/tree/3e72683caf5cefcd4c05becacd152b2cff7afb9b/report/results/B2_B3), [report/results/B4/](https://github.com/giaphong207/UET.CS2046_7_Nhom5/tree/3e72683caf5cefcd4c05becacd152b2cff7afb9b/report/results/B4) |

For reproducible B text inspection, use `git show origin/Thành:<path> | nl -ba` against the recorded cached ref; use `git show 3e72683caf5cefcd4c05becacd152b2cff7afb9b:<path>` to pin the evidence after refs change. No checkout is needed.

## 2. Comparison matrix

These rows establish differences or agreements; their scientific implications and proposed resolutions follow separately.

| Dimension | A4/A5 | B1–B4 / SP1 | Conclusion and evidence | Status |
|---|---|---|---|---|
| Input file and schema | Exact binary target and 21 named numeric features; research mode requires named 253,680-row CSV | Same nominal binary filename; target discovery also accepts other/fallback target names | Nominal source agrees, schema enforcement differs. A-YAML L7–12; A-CORE L34–71; A-MODEL L173–177; B23-C L23–24, L114–123; B4-C L69–78. | CONFIRMED |
| Modeling population | Preserve all 253,680 survey rows and original labels | Deduplicate full `(X,y)` rows, relabel conflicts, collapse again: 227,908 rows | Different observation units and empirical distributions. A-DATA L5–6; A-NOTES L13–15; B23-C L128–154; B23-R L19–28. | CONFIRMED |
| Class distribution | Local raw prevalence 13.933% | Reconstructed processed prevalence 14.713%; report repeatedly describes approximately 13.9% | B's transformed distribution differs from its raw-dataset description. In-memory checks below; B23-R L11, L43–46. | CONFIRMED |
| Conflicting labels | Audit/disclose `same_X_different_y`; do not auto-repair | Default majority mode is applied after full-row deduplication | Binary conflicts become a tie, resolved to 0; this is not a vote weighted by original respondent multiplicities. A-CORE L74–85; B23-C L132–151; B4-C L86–102. | CONFIRMED |
| Split recipe | Hold out rounded 15% test first; select rounded 15% validation from remaining rows; sort indices | Split 70% train / 30% temporary first; split temporary set 50/50; retain returned order | Same seed and ratios do not yield the same partitions, even on unchanged input. A-CORE L88–101; B23-C L357–372. | CONFIRMED |
| Split identity and provenance | Original-source positional mapping plus split archive, full checksum, run/critical-artifact hashes | Saved positions refer to reset-index processed population; no original-row membership map; input digest covers only first 1 MiB and is truncated to 16 hex characters | B indices cannot be substituted into A's raw CSV. A-MODEL L169–180, L209–214; B23-C L104–112, L133, L151, L370–374. | CONFIRMED |
| Training CV | 3-fold shuffled stratified CV; AP-based randomized hyperparameter search | 5-fold shuffled stratified outer CV over model × imbalance strategies; mostly fixed model parameters; stacking has a separate 3-fold inner CV | Fold count, search question and search effort differ. A-YAML L30–38; A-MODEL L90–135, L216–225; B23-C L14, L270–320, L395–427. | CONFIRMED |
| Boosting and imbalance | Unweighted XGBoost B3; A1 reuses B3 parameters and adds train-derived positive weight | LightGBM primary; CV selects strategy using an F1-macro eligibility gate, then AP/recall; selected strategy is applied to other baselines too | Different families and baseline treatment. A-YAML L43–58; A-MODEL L227–231; B23-C L258–300, L414–445. | CONFIRMED |
| Feature methods | ANOVA `SelectKBest(f_classif)`; k=21/15/10/5; full-train fits, no A3 CV | Variance/correlation/MI/ANOVA and two named model-importance methods, fitted inside 5-fold train CV | A uses a narrower method and lacks B's fold-wise feature evaluation. B's wrapper/gain names need correction. A-MODEL L239–249; B4-C L135–179, L246–273. | CONFIRMED |
| Feature-count decision | Smallest k with validation AP loss ≤0.01 relative to A2/full weighted model | Current code selects smallest eligible k using **mean training-CV AP**, not reserved validation AP | Same nominal tolerance, different selection set. A-MODEL L250–256; A-YAML L74–82; B4-C L345–370; B4-R L43–54. | CONFIRMED |
| Threshold | Exact score-boundary F1 search; highest threshold for ties within 1e-12 | 199-point grid in [0.01,0.99]; lowest grid threshold for exact F1 ties | Both use validation, but threshold procedure differs. A-CORE L166–174; A-YAML L64–73; B23-C L223–235; B4-C L202–209, L392. | CONFIRMED |
| Metrics and uncertainty | Exact sklearn AP; positive-class F1; only FINAL−B3 paired AP CI; exclude single-class bootstrap samples | Same AP implementation, rounded reported metrics; F1-macro used in selection; several paired comparisons; single-class bootstrap samples assigned zero delta | Shared AP name does not make the existing experiments comparable. A-CORE L177–189; A-ANALYSIS L26–67, L292–297; B23-C L206–218, L237–250, L462–476. | CONFIRMED |
| Report provenance | Notes explicitly distinguish current implementation, QA and research completion | Reports claim a common team experiment, but current code, narratives and saved artifacts disagree | Cross-branch alignment and B post-fix reproducibility are not established. A-NOTES L37–47, L67; B23-R L3, L9–15; B4-R L8–17, L47–75; §7 below. | CONFIRMED |

## 3. Dataset population, label handling and exact splits

### 3.1 Read-only population verification

**CONFIRMED — Local input identity and transformations.** The inspected file is `research/lead_modeling/a4_a5/data/diabetes_binary_health_indicators_BRFSS2015.csv` (header at CSV L1), 22,738,154 bytes, full SHA-256:

`19f367e3e3350768f0c144c5d73ee5b355f67a57eaaa86ca7bd8aec594d8b1d0`

| Population | Rows | Negative | Positive | Positive prevalence |
|---|---:|---:|---:|---:|
| Original local CSV, used by normal A4 | 253,680 | 218,334 | 35,346 | 13.933% |
| After B default preparation on this same CSV | 227,908 | 194,377 | 33,531 | 14.713% |

The raw file has zero missing cells, 24,206 duplicate full rows, 25,772 duplicate X rows, 227,908 unique X vectors and 1,566 X groups with conflicting labels. Extracting only B23-C's `prepare()` through Python AST and applying it in memory produces 229,474 rows after the first deduplication, 1,566 changed labels, and 227,908 rows after the second collapse. No B module was imported: its import-time GPU probes and directory writes were not executed.

**POTENTIAL RISK — Changed estimand.** A evaluates classification of original survey observations, with repeated answer patterns retaining their empirical frequency. B evaluates one retained/pseudo-labeled observation per unique X pattern. Neither identical X nor identical `(X,y)` proves the same person was recorded twice: there is no respondent identifier here. Deduplication changes observation weights, class prevalence and the target; disagreement is not proof of incorrect labels. A raw-row AP and B unique-vector AP answer different questions. AP depends on test prevalence as well as score ordering; ROC-AUC also does not establish comparability across altered populations.

**CONFIRMED — Label-description inconsistency requires verification.** A-NOTES L13, A1-PDF p.2 L10–11 and B-SP1 L120–122 describe binary label 1 as combined prediabetes/diabetes. B1-R L15–18 says the three-class diabetes count alone equals the binary positive count, 35,346; L53 gives an additional 4,631 prediabetes records. The local binary file does contain 35,346 positives. These statements cannot establish the claimed combined mapping together. The binary file alone cannot reveal its mapping from the three-class/source survey codes, and this audit did not authenticate the dataset-construction code.

**REQUIRES TEAM DECISION — Freeze a verified label definition.** Obtain the dataset creator's exact mapping and version, reconcile the source/proposal wording and preserve the input labels. Do not silently recode the binary CSV to make its labels fit a narrative. Until verified, describe the outcome as “the supplied `Diabetes_binary=1` survey label,” without an unsupported combined-label or clinical/future-incidence claim. A-YAML L127–133 requires exact label meaning.

### 3.2 Split reconstruction

**CONFIRMED — B's committed split arrays are internally disjoint and reproducible on the local input after B preprocessing.** Binary arrays were read from `git show` into `BytesIO` with `np.load(..., allow_pickle=False)`. All are `int64`, each has unique positions, they have zero pairwise intersection, and their union is exactly positions 0…227,907. Reconstructing B23-C L357–361 on the local processed labels reproduces each saved array **exactly, including order**.

| Partition | A reconstructed original-row split: rows / positives | B reconstructed and saved processed-row split: rows / positives |
|---|---:|---:|
| Train | 177,576 / 24,742 | 159,535 / 23,472 |
| Validation | 38,052 / 5,302 | 34,186 / 5,029 |
| Test | 38,052 / 5,302 | 34,187 / 5,030 |

A counts are in-memory reconstruction of A-CORE L88–101, **not saved official A4 artifacts**. B's matching index arrays support its split recipe, but do not prove that the teammate trained on byte-identical data: no recorded full input checksum or authenticated run manifest was found.

| Cached B23-OUT artifact | SHA-256 of committed binary file |
|---|---|
| `idx_train.npy` | `2b14bf9c5419304cc5c5f22c8de4f3aa0a5bfacc6500dbac8209a7a438e6955c` |
| `idx_val.npy` | `73f961989600a531c62d657ef3820ab93e8faa2a72b57656ad8d94bb2334c4ce` |
| `idx_test.npy` | `40dbc615c8fcde32d1e05514f7ad256ebd58e9b45b3b8e5865e2fa0a06b81e28` |

**CONFIRMED — Seed equality is insufficient even without preprocessing.** Applying B's two-stage split recipe to the unchanged raw local CSV gives the same nominal counts as A, but train, validation and test membership all differ. Only 18,994 of the 38,052 test positions overlap. This isolates the split-order difference from the population difference. A-CORE L93–101 and B23-C L358–361 are the executable evidence.

**CONFIRMED — Reconstructed A partitions share exact X patterns.** Train/validation share 3,876 unique vectors; train/test share 3,715; validation/test share 1,481. There are 4,829 test rows whose vector also occurs in train. These are descriptive overlap counts from the raw data and A's split, not performance measurements. A-CORE L133–152 defines the diagnostics and explicitly avoids interpreting X as a respondent ID.

**POTENTIAL RISK — Identity and dependence.** B's reset-index positions cannot identify A's original rows, and a full raw membership map would be needed to track every retained, removed or collapsed observation. A's vector overlap may make evaluation on familiar combinations easier than evaluation on previously unseen combinations; it does not by itself prove person-level leakage. A vector-group sensitivity experiment can address this difference. Ordinary row bootstrap also does not automatically account for dependence if some observations are correlated; vector-group resampling would be a separately declared sensitivity analysis, not proof of respondent clustering.

## 4. Majority-vote preprocessing and leakage

**CONFIRMED — The implemented binary default is tie-to-zero after deduplication.** B23-C L132–147 and B4-C L86–99 first retain one copy of each full `(X,y)` row. A conflicting binary X group then has one row for y=0 and one for y=1. `s.mode().iloc[0]` chooses the smallest mode, 0, and the subsequent deduplication collapses those two rows. Original label frequencies have already been discarded.

The same six-row example was executed with only each source file's AST-extracted `prepare()`:

```text
X=7: labels [1, 1, 1, 1, 0]  -> full-row dedup -> [1, 0]
                            -> mode tie -> 0 -> one retained row (7, 0)
X=8: labels [1]              -> one retained row (8, 1)
```

Both implementations return `X=[7,8], y=[0,1]`. This confirms the operation's semantics; it is a preprocessing check, not a fitted-model experiment. Calling it original-observation majority voting is misleading.

**CONFIRMED — Outcome-dependent construction happens before splitting.** B23-C L340–355 prepares the full labeled CSV before L357–364 splits it; B4-C L282–288 does likewise before L291–317. The later fold-local scaler, resampling or selector cannot undo this target/population transformation.

**POTENTIAL RISK — Distinguish direct leakage from target redefinition.** In B's actual default processed population, the local reconstruction contains exactly one row per unique X. Consequently, a conflicting X group cannot be split between final train and test. The code alone therefore does **not** establish direct transmission of a final held-out group's labels into a different final training group. A genuinely predeclared group-level aggregate outcome, with all original members of each group confined to one partition, would be a different scientific task; it still would not evaluate the original survey label.

Direct target leakage **would** occur if this global vote were adopted while preserving A's row-level split and a group's train labels were repaired using validation/test members' labels. The “dedup + keep” variant also leaves conflicting X patterns that can span folds. Hash collisions or missing-value handling are further implementation considerations, but no such cross-group effect was demonstrated here. Do not claim a measured amount or direction of AP inflation from this audit.

**POTENTIAL RISK — The preprocessing ablation is not an isolated performance effect.** B23-C L379–386 independently rebuilds each population and its train split. The “nodup+noise-majority” path still calls `drop_duplicates()` after noise handling (L150–151), so it is not a genuinely no-dedup control. Switching dedup also changes the votes because multiplicities survive until the second collapse in that variant. Changing populations, targets and partitions together prevents attribution of the reported AP deltas solely to deduplication or noise correction. B23-R L19–28 and B-SP1 L85–94, L143–144 present stronger causal interpretations than this design supports.

**REQUIRES TEAM DECISION — Primary policy.** Preserve original labels and row frequencies in the primary protocol; report conflicts and overlap. Any training-only noise intervention needs a prespecified rationale, fit scope and behavior for unseen X, while validation/test outcomes remain original. Any unique-vector or aggregate-label experiment needs its own explicitly defined outcome, membership mapping and split; label it secondary and do not pool it with original-row results. A group-based split with unchanged labels is the cleaner initial sensitivity analysis.

## 5. Cross-validation, boosting and decision rules

### 5.1 Three folds versus five

**CONFIRMED — The outer CV protocols differ.** A-YAML L30–38 specifies 3-fold stratified AP selection and 10–15 configurations per family. A-MODEL L109–135, L216–225 executes a finite randomized search and full-train refit. B23-C L14, L305–320 uses 5-fold evaluation; its matrix varies imbalance strategies with mostly fixed learner settings (L270–300), not A's comparable hyperparameter searches. B's stacking `cv=3` at L293–295 is an inner stacking split, not evidence that its outer protocol matches A.

**POTENTIAL RISK — Implications.** At the same outer train population, 3-fold fits use approximately 2/3 of train and 5-fold fits approximately 4/5. Under a 70% train partition, that is about 46.7% versus 56% of the full population per fit. Five folds increase fits per candidate from 3 to 5, about 67% more before refit, and change the internal validation size. They do not guarantee lower estimator variance or better official test AP: folds overlap in training observations, and selection uncertainty is not captured by treating fold scores as independent samples. Existing CV means from different populations/fold counts/search spaces are not a common model ranking.

**REQUIRES TEAM DECISION — Freeze 3-fold as proposed primary.** Retain A's documented resource budget and proposal-derived plan provisionally, subject to reviewing the real proposal. Freeze the actual candidate draws, fold membership and search counts. Use 5-fold only as a separately labeled sensitivity run on the same input and outer partitions, with the same candidate configurations and no use of test results to select the preferred fold count.

### 5.2 XGBoost versus LightGBM

**CONFIRMED — SP1 and A specify different boosting families.** A-YAML L47–58 and A2-PDF p.3 §4 name XGBoost B3 and weighting/threshold/reduction ablations. B-SP1 L71–81, L142 selects LightGBM; B23-C L258–300 constructs it with 300 estimators and learning rate 0.08, or substitutes Random Forest when LightGBM is absent. A-MODEL L90–105 searches XGBoost parameters. B4-C L230–241 also has an RF fallback and hardcodes `STRATEGY='class_weight'` at L19 instead of consuming B2/B3's recorded winner.

**POTENTIAL RISK — Existing test outcomes cannot choose an architecture.** Both algorithms are tree boosting systems, but their tree growth, regularization, implementation and search spaces differ. Here population, labels, partitions, tuning effort, baseline weights, CV and threshold rules also differ. A's B1/B2 are unweighted tuned baselines; B23-C L433–445 fits them with the primary model's selected strategy. A5 cannot pair a saved B LightGBM score vector with A XGBoost predictions merely because both use seed 42. Differences in runtime must also be qualified by backend and environment.

**CONFIRMED — SP1 includes retrospective model-choice justification.** D4 at B-SP1 L142 cites B's held-out bootstrap differences to choose LightGBM and dismiss stacking; L77–79 and B-README L53–54 repeat that logic. This is not evidence of a pre-test protocol amendment. There is also an internal citation mismatch: the LightGBM discussion cites [9] at L73–76, whereas reference [9] at L197–200 describes a feature-extraction work. This audit does not authenticate the external bibliography.

**REQUIRES TEAM DECISION — Provisional primary XGBoost; secondary LightGBM comparison.** This recommendation follows A's available protocol and controlled-ablation scope, not either pipeline's test performance. To compare families, rerun LightGBM and the relevant baselines on the frozen primary population/splits with declared comparable search effort, identical evaluation rules and recorded library/backend identity. Predeclare that comparison before any new test scoring. If the team instead adopts LightGBM as primary, approve and implement a versioned protocol amendment across A/B/C; do not rename old B results as the new A4 run. An official run must fail clearly if the selected learner is unavailable rather than silently substitute RF.

### 5.3 Selection and thresholds

**CONFIRMED — Different selection rules are implemented.** A selects hyperparameters by CV AP and final model by validation AP, with exact ties ordered B1, B2, B3, A2, selected A3 (A-MODEL L113–115, L257–262). B first gates strategies by CV F1-macro ≥ maximum−0.01 and then ranks by AP/recall (B23-C L414–427). Positive-class F1 and macro F1 are different objectives. A's exact score-boundary/highest-tie rule differs from B's lowest-tie grid rule (matrix evidence).

**POTENTIAL RISK — Claimed guarantees and final parsimony.** Validation's AP-loss ≤0.01 rule is an observed selection criterion, not a guarantee of test noninferiority. After choosing a small eligible k, A still chooses FINAL by highest AP across models including the full A2; therefore FINAL may retain 21 features even when reduction qualifies. That behavior is documented at A-NOTES L27–29 and is not an implementation contradiction, but it must not be reported as a rule requiring the smallest feasible final model. B23-R L15's claim that F1 goes to zero at both grid endpoints is also not generally true; low thresholds can predict all positives and have nonzero F1.

**REQUIRES TEAM DECISION — Adopt one rule set.** Proposed primary: AP for CV/final model selection; positive-class F1 on reserved validation to select threshold; score-boundary candidates and highest-threshold tie rule; retain 0.5 reference rows. Separately report the selected reduction arm even if FINAL is another model. A change to macro-F1 gating, recall-priority ties, clinical constraints or parsimony-based final selection requires approval before training/test evaluation.

## 6. Feature-selection comparison and protocol compliance

| Method | What is actually implemented | Scientific limitation / implication | Status |
|---|---|---|---|
| A ANOVA SelectKBest | Univariate `f_classif`, full-train fit for each k with weighted XGBoost; validation chooses k; no A3 CV | It does not use model-based or permutation ranking. A-MODEL L239–256. | CONFIRMED |
| B variance filter | Remove zero-variance variables, then rank raw variances for top k | Scale/code range can dominate; large raw variance is not predictive importance. B4-C L141–148. | POTENTIAL RISK |
| B correlation filter | Drop later columns for absolute correlation ≥0.95, then raw-variance top k | Depends on column order and scale; effective count can be less than nominal k. B4-C L117–133, L149–155. | POTENTIAL RISK |
| B mutual information | `mutual_info_classif(..., discrete_features=False)` | Treats binary/ordinal codes as continuous; requires an explicit representation decision and may affect ranking. B4-C L156–159. | POTENTIAL RISK |
| B ANOVA | Calls `f_classif`, replaces NaN and positive infinity with zero, ranks scores | Same broad filter family as A, but score/tie handling and fit/evaluation scope differ. B4-C L160–164; A-MODEL L241–243. | CONFIRMED |
| B named `lgbm_gain` | One model fit, rank `feature_importances_`; constructor does not request `importance_type='gain'` | Name is unsupported by the explicit settings. Under LightGBM 4.5.0's default this property represents split counts; RF fallback uses impurity importance. B4-C L165–176, L230–241; B `requirements.txt` L10. | CONFIRMED |
| B named `rfe_lgbm` | Same single fit and same top-k ordering as `lgbm_gain`; only the description changes | No iterative removal/refitting is implemented; this is not a separate RFE wrapper. B4-C L165–176. | CONFIRMED |
| B permutation importance | Fit final selected model on train; evaluate AP permutation loss on validation, 15 repeats | This is descriptive importance, not the selector used to produce feature sets. B4-C L452–465. | CONFIRMED |

**POTENTIAL RISK — ANOVA assumptions and interpretation.** ANOVA ranks marginal mean differences; it can miss interactions and redundancy important for nonlinear prediction. Binary and ordinal codes do not support a blanket continuous/Gaussian interpretation. Predictive filtering does not require turning F statistics into valid clinical hypothesis tests, but p-values and “clinical importance” must not be overinterpreted. A2's model-based/permutation alternatives ask a different relevance question. Correlated features can share information, so low marginal permutation loss does not prove no predictive contribution.

**CONFIRMED — B's selectors are fold-local, but the upstream label operation is global.** B4-C L250–267 fits selectors on each fold's training subset and evaluates held-out fold predictions. This is the correct local boundary for that selector. It does not establish that the entire original-label pipeline is leakage-free. B4-C L335–336 also records the requested k as `n_features_kept`, without measuring fold-specific actual counts returned by variance/correlation filters. L255–261 can omit failed folds after printing a warning, while L270–273 returns aggregate scores without a successful-fold count. Actual selected counts and successful fold counts need explicit reporting before claiming comparable method budgets.

### A4 compliance verdict

| Authority or requirement | Assessment of current A4 | Status |
|---|---|---|
| YAML training-only ranking and no test selection | Satisfied by A3's full-train fitting and validation-only k choice. A-YAML L74–82; A-MODEL L239–256. | CONFIRMED |
| YAML ranking algorithm | YAML does not name ANOVA, permutation importance or SelectFromModel. It cannot establish approval of ANOVA by itself. A-YAML L58–63, L74–82. | CONFIRMED |
| Available A2 PDF §7 | Specifies permutation importance within training CV **or** SelectFromModel fitted within train folds, chosen before running. Current ANOVA is outside these alternatives. A2-PDF p.3 L41–44; A-NOTES L9. | CONFIRMED |
| Fold-wise feature evaluation/stability | Not executed by A3. A3-PDF p.4 L19–25 describes fold-local selection and saving each fold's columns; current A4 saves full-train sets only. A-MODEL L239–249, L264–267; A-NOTES L9, L26. | CONFIRMED |
| YAML “no feature selection before CV” | No A3 CV is performed, so there is no observed A3 CV score contaminated by a selector fitted before it. However, current code does not demonstrate the fold-wise reduction evaluation described by the PDFs; copying a full-train selector into future CV would violate that boundary. A-YAML L130; A-MODEL L239–249. | POTENTIAL RISK |
| Methodology notes and software fixes | Notes reconcile descriptions with code and expressly do not authorize a research-method change. Passing implementation QA cannot establish protocol approval. A-NOTES L7–9, L47, L67. | CONFIRMED |
| Approved proposal / team authorization | Approved proposal is unavailable; no authenticated team amendment resolving this conflict was found in inspected evidence. Official compliance cannot be certified. | REQUIRES TEAM DECISION |

**REQUIRES TEAM DECISION — Required resolution.** Prefer an explicitly configured model-based, training-fold selector consistent with A2's `SelectFromModel` alternative, using a declared importance definition and frozen ranking-estimator settings. Evaluate each k inside training CV, retain fold-specific selected names/counts, refit the selector on full train, and apply the reserved-validation loss rule to choose k. A training-only internal-holdout permutation selector is another allowed design if its details and cost are frozen. If the team intentionally retains ANOVA/full-train-only reduction, approve a documented amendment and accurately limit claims; documenting existing code is not that approval.

Changing the selector also requires coordinated changes to runtime metadata and A5 validation: A-VERIFY L171–178 currently explicitly requires `SelectKBest` with `f_classif`. Those changes are future work, not edits made by this audit.

**POTENTIAL RISK — XAI is not an independent experiment across branches.** B4's validation importance comes from a differently trained LightGBM/possibly RF model on a changed population, while A5 explains the frozen A FINAL pipeline. Comparing rankings can be qualitative, but it cannot validate A's model or replace its model-specific importance. B4-R L89–110 calls this independent confirmation and links agreement to clinical correctness; neither different importance methods on reused validation data nor agreement with EDA establishes independent/causal/clinical validation. Low permutation scores do not justify deleting variables after test inspection.

## 7. Mixed experiments and stale artifacts

**CONFIRMED — Common-team-experiment claims exceed the evidence.** B23-R L3 calls results co-owned with A/C, and L9 calls its protocol common to all four members. B-SP1 L75–76 declares LightGBM the group's primary model; B4-R L3 says its outputs serve A's XAI. Those statements conflict with A's preserved-row, XGBoost, 3-fold implementation. No artifact-level import of B results was found in A-MODEL/A-ANALYSIS or the inspected A notebooks, which call A's own scripts. The confirmed mixing is in presentation/authority claims, not a demonstrated hidden numerical merge in A code.

| Inconsistency in cached B evidence | Evidence | Status |
|---|---|---|
| Report/current code k=21/15/10/5 versus old committed k=21/18/14/10/6 | B4-R L16–17, L31–39; B4-C L17; B4-OUT `b4_feature_selection_cv.csv` L2–32 | CONFIRMED |
| Current “smallest k within AP loss” rule versus saved older maximum-AP/macro-F1 rule selecting baseline21 | B4-C L350–370; B4-R L47–61; B4-OUT `b4_selected_config.csv` L1–2 lacks current tolerance/reference columns | CONFIRMED |
| Report describes `k15_vs_k21` CI, but committed bootstrap CSV contains only zero-delta selected-versus-full self-comparison | B4-R L92–101; B4-C L413–448; B4-OUT `b4_bootstrap_ci.csv` L1–2 | CONFIRMED |
| “15 features” accompanied by “remove 3,” while older README describes k=18; these are different reductions | B4-R L98, L117–118; B-README L55–58; B4-OUT CV table | CONFIRMED |
| B4 report describes canonical reuse or a fresh split and no separate B4 index archive; code also accepts legacy B4 indices as a fallback and saves fresh indices to the canonical B2_B3 location | B4-R L10–13; B4-C L293–314 | CONFIRMED |
| B4 existing-indices path has a static runtime failure: `src_dir` is a dictionary but logging accesses `src_dir.parent` | B4-C L294–302; the canonical index files are present in the cached tree. This would raise before B4 CV; `main()` was not executed. | CONFIRMED |
| Report attributes threshold differences to nondeterminism and promises post-fix equality, while code paths have different determinism/backend settings | B4-R L70–75, L112–116; B4-C L234–239 versus B23-C L258–267. B4 still specifies `n_jobs=2`, not single-thread training. Rounded AP/AUC equality cannot prove identical scores. | POTENTIAL RISK |
| Claimed experiment log is only logging instructions, and newly described predictions/group/subgroup artifacts are absent from cached outputs | B23-OUT `run_log.txt` L1–9; B23-R L96–100 acknowledges some missing outputs; cached tree has no `test_predictions.npz`, `group_split_sensitivity.csv` or `subgroup_age_sex.csv` | CONFIRMED |
| D7's revised reduction rule and SP1 task mapping “no selection k=21” are not reconciled | B-SP1 L145 versus L170; B4 saved selection still uses the old rule | CONFIRMED |

**POTENTIAL RISK — B's added duplicate sensitivity does not test the intended concern.** B23-C L520–543 creates groups on the already collapsed default population `d`, where the local reconstruction has one row per X. GroupKFold therefore cannot enforce additional duplicate containment; its contrast with StratifiedKFold mainly changes fold assignment/stratification. Both CV loops also use `X_all/y_all`, including original B validation/test partitions, after those test results were scored. This must be labeled a separate exploratory full-corpus CV analysis, not an extension preserving B's held-out-test boundary. Its output is absent in the cached artifacts.

**REQUIRES TEAM DECISION — Presentation and provenance repair.** Keep existing B results as a labeled historical/secondary experiment tied to their known limitations and older configurations. Reconcile report claims with actual artifacts before shared SP2 submission. Do not overwrite historical outputs during alignment, use rounded score equality as proof of common runs, or put A and B test rows into one primary leaderboard. Any aligned reruns require new immutable directories, full hashes, source/run IDs and the same frozen protocol. Existing results are cited here only to audit provenance and retrospective claims, never to justify the primary method.

## 8. Paired-bootstrap methodology and missing A5 comparisons

**CONFIRMED — A5 currently performs only FINAL−B3.** A-ANALYSIS L26–67 correctly uses the same sampled test positions for both score vectors, exact sklearn AP, 1,000 attempts, a 95% percentile CI, and exclusion without replacement of single-class samples. L292 calls that helper only with FINAL and B3; L64 hardcodes the comparison label. A-NOTES L45–47 acknowledges the missing baseline comparisons. A5 otherwise verifies the frozen run's hashes, splits, source rows, score vectors and metrics before statistics (A-VERIFY L281–335).

| Comparison | Current A5 coverage / reason | Required disposition | Status |
|---|---|---|---|
| **B2 Random Forest − B1 Logistic Regression** | Missing; A1-PDF p.3 L56–64 and p.4 RQ1 request nonlinear-versus-linear uncertainty; A2-PDF p.4 §9 requires model-comparison CI | Add to the predeclared core comparison list; predictions already saved by A4 | CONFIRMED |
| **B3 XGBoost − B1 Logistic Regression** | Missing for the same research question; FINAL−B3 does not answer it | Add to the core list before official A4/A5 | CONFIRMED |
| FINAL − B3 | Present; if FINAL=B3, the AP difference is identically zero | Retain as a labeled comparison and explicitly identify self-comparisons | CONFIRMED |
| A1 weighted XGBoost − B3 unweighted XGBoost | Not separately bootstrapped; needed if the team claims uncertainty for the weighting effect | Predeclare as a secondary ablation CI; retain same B3 hyperparameters and 0.5 decision metrics | REQUIRES TEAM DECISION |
| Selected A3 − A2/full weighted model | Not separately bootstrapped; directly measures the selected reduction's held-out AP change | Predeclare secondary reduction CI; use only the validation-selected k, not all unselected test arms | REQUIRES TEAM DECISION |
| FINAL − B1, FINAL − B2, boosting-family comparisons or FINAL − B0 | Not covered by the sole helper call; some are analogous to B's broader comparisons | Explicitly scope any additional comparisons and multiplicity; they are not all mandatory named pairs in the YAML | REQUIRES TEAM DECISION |
| A2 − A1 AP | Same fitted model and scores, different threshold; AP difference must be zero | Report frozen-threshold F1/recall/precision/specificity/confusion changes; do not claim an AP gain. Paired uncertainty for those secondary metrics would need its own plan. | CONFIRMED |

**CONFIRMED — B uses pairing but a different bootstrap edge policy.** B23-C L237–250 and B4-C L211–225 set single-class draws to delta=0 rather than excluding them. B23-C L462–476 compares primary−Logistic, primary−RF, primary−stacking and, in current code, primary−Dummy; B4-C L413–450 adds a fixed k=15 versus full and selected versus full. The cached B4 output contains only the old degenerate selected/full row. B's helpers return bootstrap mean delta, while A separately records the observed AP difference; these should be distinguished even when close.

**POTENTIAL RISK — CI interpretation.** These intervals condition on fixed fitted models and a particular test population; they do not include tuning, training-seed or validation-selection uncertainty. B's doubled bootstrap sign-tail quantity is not automatically a calibrated null-hypothesis p-value, and nominal 95% CIs across many pairs do not supply simultaneous 95% coverage. CI containing zero is lack of clear evidence for a difference, not proof of equivalence or AP loss ≤0.01. In particular, B4-R L98's claimed acceptance of reduction cannot follow simply from a zero-crossing CI; the cited k15 comparison is absent anyway.

**REQUIRES TEAM DECISION — Statistical freeze.** Use same-case resampling of every frozen model on identical original test rows/labels, 1,000 attempts, seed 42, percentile 95% intervals, explicit attempted/valid/excluded counts, observed point delta and generic comparison IDs. Prespecify the core RF−LR and XGB−LR family, any ablation pairs, and whether additional intervals are descriptive or require multiplicity-adjusted inference. Do not pair A scores with B's existing processed-population predictions. A5 must not add unselected test models after seeing test scores.

## 9. Proposed canonical primary and separated secondary experiments

**REQUIRES TEAM DECISION — Proposed primary protocol, pending proposal and team review.** Adopt one versioned shared protocol implementing:

1. The locally inspected original imbalanced binary CSV with the full SHA-256 above, original 253,680 rows, exact 21-feature order and unmodified label values. Authenticate its source/version and verify label semantics before approving it as the official input. Audit duplicates/conflicts without collapsing them.
2. One authoritative archive of original-source train/validation/test positions. Provisional recipe: A's test-first stratified 70/15/15 seed-42 split, with integer sizes and sorted positions; distribute and verify that archive across A/B/C. Document positional IDs as file positions, not people.
3. Three-fold shuffled stratified CV inside the fixed training partition, AP selection, 10 distinct configurations per B1/B2/B3 family by default. Freeze search spaces/configuration draws, fold assignment and fixed settings; report actual CV/refit counts. LR's scaler is fitted inside each fold; record numeric ordinal coding.
4. Dummy B0, unweighted LR B1, unweighted RF B2, unweighted XGBoost B3. Controlled A1 reuses B3's selected hyperparameters and changes only train-derived positive weighting; A2 changes only the validation-F1 threshold. Any separately retuned weighted model is a different secondary arm.
5. A2-consistent, explicitly configured training-fold model-based feature ranking, or a fully specified training-only permutation alternative; k=21/15/10/5. Evaluate selectors inside train CV, save fold sets/counts, refit on train only, and select smallest k with reserved-validation AP loss ≤0.01 relative to full weighted A2. Keep full features as fallback. Freeze ranking ties and estimator settings.
6. Select FINAL by validation AP with the declared candidate/tie order, separately report the selected reduction arm, choose positive-class-F1 threshold on validation with the highest-threshold tie rule, and record all choices before scoring test. Preserve no train+validation refit unless a separately approved design specifies how thresholds remain valid.
7. One locked primary test evaluation session for all prespecified arms; AP via `average_precision_score` primary, ROC-AUC and threshold metrics secondary. Run A5's predeclared paired comparisons without refitting or changing thresholds. Calibration, errors, subgroup analysis and optional XAI are descriptive.
8. New immutable run directories, full input/source/protocol/artifact hashes, dependency/backend versions and linked A4/A5 manifests. Research status must reflect the frozen approved protocol, not merely filename/row-count checks or successful software execution.

This proposed feature procedure requires future implementation work or an approved ANOVA amendment; it does not describe current A4 as already compliant. The proposal is grounded in governance, observation fidelity and controlled comparison, not B's reported model ranking.

| Secondary / sensitivity experiment | Keep separate from primary | Status |
|---|---|---|
| Exact-X group-aware split | Preserve original labels and row frequencies; group by X only; segregate whole groups across outer partitions and training folds; disclose achieved ratios/class prevalence, group counts and uncertainty unit. Use its own frozen archive. | REQUIRES TEAM DECISION |
| Five-fold sensitivity | Same primary raw input/outer split and frozen candidate configurations; different CV folds only. Separate run ID/table; do not choose 3 versus 5 from test AP. | REQUIRES TEAM DECISION |
| LightGBM versus XGBoost | Same primary population/splits/evaluation, declared comparable tuning effort and controlled weighting. Separate prespecified arm with exact backend/fallback policy. | REQUIRES TEAM DECISION |
| Filter/embedded/true-wrapper comparison | Evaluate on primary training data with fold-local selection; fix MI representation, explicit gain, actual iterative RFE and count accounting; use reserved validation for final choice. ANOVA can serve as a secondary filter if model-based ranking is primary. | REQUIRES TEAM DECISION |
| SMOTE/ADASYN/undersampling | Training-fold only; preserve validation/test distributions; declare handling of binary/ordinal features and ensure resampling respects stacking's inner folds. Do not use synthetic fractional category codes without a stated design. | REQUIRES TEAM DECISION |
| Unique-vector / label-noise variants | Explicitly different target or sampling estimand, original-member mappings and independent split/provenance; retain original-label evaluation where testing a training intervention. Historical B default remains labeled separately. | REQUIRES TEAM DECISION |
| Three-class and balanced-file checks | Different dataset/target or prevalence; no concatenation or direct AP leaderboard with binary primary. Do not describe the related 50/50 file as independent external validation without establishing independence. | REQUIRES TEAM DECISION |
| Stacking, Optuna, SHAP/LIME | Preserve optional scope; no replacement of core arms without an approved amendment. Importance/explanations are model-specific associations, not clinical/causal validation. | REQUIRES TEAM DECISION |

**POTENTIAL RISK — Prior test exposure cannot be undone.** B has published results on an overlapping source corpus, and SP1 explicitly uses some held-out results for decisions. Calling a later rerun “new” or changing seed does not erase that exposure. Document pilot/history exposure, prohibit using it to pick methods, and avoid claiming a wholly blind confirmatory study. A stricter confirmatory claim would require an independently reserved, genuinely unexamined evaluation design approved by the team.

## 10. Proposed freeze decision table

Every row below requires an explicit recorded team decision before the official run. Suggested owners are roles, not a claim that anyone has already approved. The audit has not contacted team members.

| ID | Decision to freeze | Proposed resolution | Approval / evidence required | Status |
|---|---|---|---|---|
| F01 | Authoritative proposal and protocol version | Recover approved proposal; resolve A2/SP1 disagreements into one dated version | Team lead + affected members; proposal identity, approval date, decision record | REQUIRES TEAM DECISION |
| F02 | Dataset unit, exclusions and exact labels | Original survey rows/labels primary; no automatic dedup/voting; verify binary mapping | Data owner + modeling/baseline owners; full CSV hash, label mapping, exclusion policy | REQUIRES TEAM DECISION |
| F03 | Exact shared partitions | A's provisional test-first archive on original rows; identical positions/order/labels across members | A/B/C acknowledge archive hash and source mapping; no reliance on seed alone | REQUIRES TEAM DECISION |
| F04 | CV folds and search effort | 3-fold / 10 configurations primary; 5-fold sensitivity only | Frozen folds, spaces, sampled configs and actual budget; approved overrides | REQUIRES TEAM DECISION |
| F05 | Boosting family and fallback | XGBoost primary provisionally; LightGBM secondary; fail if required library missing | Modeling owner + team; reconcile SP1 D4 without retrospective test justification | REQUIRES TEAM DECISION |
| F06 | Imbalance and baseline comparability | Unweighted baselines; controlled weight-only A1; separate any retuned/resampled arms | A/B/C approve same ablation labels, weighting scope and learner parameters | REQUIRES TEAM DECISION |
| F07 | Ranking algorithm, fold scope and k rule | A2-consistent model-based/permutation ranking, fold-local CV; validation loss ≤0.01; or explicit ANOVA amendment | Modeling/data owners; method/type/ties, fold artifacts, exact reference and selection population | REQUIRES TEAM DECISION |
| F08 | Model/threshold selection and final parsimony | Validation AP FINAL, positive F1 threshold, highest-threshold tie; separate reduced arm | Explicit candidate list/tie rules, threshold candidates, refit policy | REQUIRES TEAM DECISION |
| F09 | Bootstrap family and claims | Core RF−LR and XGB−LR plus retained FINAL−B3; declare secondary pairs and multiplicity | Written analysis plan, sign conventions, draw policy, self-comparison and CI wording | REQUIRES TEAM DECISION |
| F10 | Secondary scope, test boundary and exposure | Separate run IDs/tables; original-label group sensitivity; disclose existing pilot/test exposure | Team agrees which analyses are primary, secondary or exploratory and whether confirmatory claims are permitted | REQUIRES TEAM DECISION |
| F11 | Shared SP2 reporting and provenance | Retire common-run claims for unmatched outputs; preserve historical artifacts; future reruns get new manifests | Report owners reconcile stale B4 k/rule/bootstrap statements and artifact/source identities | REQUIRES TEAM DECISION |
| F12 | Freshness recheck | Audit remains cached-commit-specific until remote is accessible | Reinspect new B SHA and affected evidence under future user authorization; no further fetch in this task | REQUIRES TEAM DECISION |

## 11. Required changes before the official A4 run

These are future action items. This audit does not modify source, protocol, reports or outputs.

| Priority | Action and acceptance condition | Classification |
|---|---|---|
| Gate | Resolve F01–F10 scientific decisions and record one authoritative protocol; verify the proposal and label mapping. Acceptance: a reviewable dated decision record with no contradictory population/model/selector requirements. | REQUIRES TEAM DECISION |
| Gate | Freeze the actual dataset/full hash and shared original-row split archive. A currently generates its own splits rather than loading a team archive, and A5 recomputes A's recipe; implement archive ingestion or require all members to use and verify A's exported archive after approval. Acceptance: identical row/label/order checks across A/B/C. A-MODEL L191, L209–210; A-VERIFY L308–313. | REQUIRES TEAM DECISION |
| Gate | Resolve ANOVA versus the A2 ranking alternatives and missing fold-wise reduction evaluation. If the proposed method is adopted, update A4 selector/CV, fold-set artifacts, runtime settings and A5's ANOVA-specific checks together. Acceptance: frozen method matches code and approval, selectors never fit on evaluation folds. | REQUIRES TEAM DECISION |
| Gate | Add generic predeclared A5 paired comparison support for B2−B1 and B3−B1, with accurate comparison IDs and complete draw accounting. Add approved ablation pairs from §8. Acceptance: use existing same-run locked predictions, no test-driven model additions, no fit calls in A5. The present omission is established at A-ANALYSIS L64, L292. | CONFIRMED |
| Gate | Reconcile XGBoost/LightGBM and baseline imbalance treatment in the executable plan and report templates. Acceptance: one primary family/protocol, fair baseline fitting rules, explicit secondary families, no test-based methodological justification. | REQUIRES TEAM DECISION |
| Gate | Bind official research status to the approved choices/overrides and freeze acceptance record. A currently labels normal runs `RESEARCH_TEST_COMPLETE` by mode, and exposes CV/budget overrides; success is not proof of approval. Acceptance: approved effective settings and provenance reviewed before test scoring. A-MODEL L189–190, L311–341; A-PROV L100–120. | REQUIRES TEAM DECISION |
| Verification | Perform targeted software checks for the approved selector, shared splits, comparison sign/pairing and artifact validation before a full run; these checks do not substitute for scientific approval. Acceptance: no prefit selector entering CV, exact raw split mapping, generic CI labels and consistent manifests. No new tests or training were run by this document-only audit. | REQUIRES TEAM DECISION |
| Shared-results gate | Correct B4's dictionary `.parent` failure, unsupported RFE/gain labeling, count/fold reporting and any approved data policy in a separately authorized implementation task before relying on an aligned B rerun. Reconcile old B4 artifacts instead of presenting them as current-code results. Acceptance: new immutable run/source identities, verified full hash and matching report/artifact k/rules. This does not require porting all B methods into primary A4. | CONFIRMED |
| Release/report gate | Label historical B tables, A primary, and every sensitivity experiment distinctly; verify F11/F12 and complete factual results/AI-use documentation after authorized runs. Acceptance: no common-experiment claim without identical evaluation identities and no unsupported clinical/equivalence claim. | REQUIRES TEAM DECISION |

## 12. Recheck when the remote becomes accessible

**REQUIRES TEAM DECISION — Reopen the audit under future authorization against a newly verified B SHA.** Do not assume any cached finding persists on GitHub. Recheck:

- B23/B4 preprocessing order, voting/tie semantics, preserved-row/label policy and source membership maps (§3–4).
- Split archive identities, full dataset hashes, CV/search rules, LightGBM/XGBoost choice and threshold rules (§3, §5).
- Real gain/RFE implementations, fold-local selection, actual feature counts and the population used for the AP-loss rule (§6).
- B4 runtime/index handling, k grids, selected-config schema, bootstrap pairs, logs, predictions and post-fix artifact provenance (§7–8).
- SP1 decision-log wording, evidence of team/proposal approval, common-SP2 claims and any newly available authoritative proposal (§1, §5, §10).

**CONFIRMED — Durable scope of this audit.** The recorded local CSV measurements, A source assessment, cached B source/artifact findings and SHA-pinned citations remain statements about the bytes inspected here. Their applicability to later branch versions is unverified until reinspection. Neither post-fix B results nor external-source label semantics are authenticated by this audit.

### Local document evidence fingerprints

| File | SHA-256 at inspection |
|---|---|
| A-YAML | `5328711de3652ca2c4da4a66b2429dbebd10941ed47765ba36e9de2ac4889bf1` |
| A-NOTES | `82a9a9ac388b2d5f0ffff4103be367555d367a91b562c86627c6e1ecd0550791` |
| A2-PDF | `8e20a47680bdcb95ac153455cdd24c102d08b2ed2a56c71c96e58f59420fc98c` |

**REQUIRES TEAM DECISION — Final run recommendation: remain blocked pending the freeze decisions and corresponding implementation/verification changes above.** A's existing integrity checks are valuable, but they do not resolve the missing proposal, cross-branch population/split disagreement, ranking-method authorization or missing core bootstrap contrasts. Proceed only once the official protocol is agreed and executable; preserve B's cached results as a separate historical experiment.
