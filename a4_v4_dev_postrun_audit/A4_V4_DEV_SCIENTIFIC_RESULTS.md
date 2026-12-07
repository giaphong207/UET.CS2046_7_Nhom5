# A4 V4 DEV — validation scientific results

These results are exploratory validation results from an Interactive run as reported by the requester. The execution mode is not independently established by a same-run provider record in the result ZIP. Validation was used to tune thresholds and select candidates, so these are not unbiased final performance estimates. No held-out predictions, paired bootstrap intervals, or significance claims are available. Feature-selection CV reused the B3 tuning folds and is not nested CV. The original A1 document framed RQ3 around F1; the amended frozen V4 protocol uses positive-class **F2**, and the findings below use F2.

## RQ1: nonlinear baselines versus logistic regression

Validation AP is 0.404169 for B1 logistic regression, 0.423056 for B2 random forest and 0.425754 for B3 XGBoost. B2 exceeds B1 by 0.018887 and B3 exceeds B1 by 0.021585; B3 exceeds B2 by 0.002698. The prior-only B0 AP is 0.139336, equal to validation prevalence (5,302/38,052). B3 has the largest validation AP among the frozen FINAL candidates and is the candidate, not a released FINAL. These observed differences are not evidence of statistical significance or generalization; the prespecified held-out comparisons and CIs were not run.

## RQ2: class weighting at the same threshold

At the fixed 0.5 reference threshold, B3 (unweighted) has precision 0.5614, recall 0.1637 and specificity 0.9793; A1 (weighted) has precision 0.3030, recall 0.7920 and specificity 0.7050. Counts (TP, TN, FP, FN) are B3 (868, 32072, 678, 4434) and A1 (4199, 23090, 9660, 1103). On this validation set weighting trades many fewer false negatives for many more false positives and lower precision/specificity. Weighting does **not** improve AP: A1 is 0.424755 versus B3 0.425754, a difference of -0.000999. The common threshold isolates the fixed-threshold comparison, but weighting can change the probability scale; this result does not establish calibration or a causal population benefit.

## RQ3: validation F2 threshold versus 0.5

For B3, the selected F2 threshold is 0.113939 and the validation F2 rises from 0.190736 at 0.5 to 0.603338; recall rises from 0.1637 to 0.8399, while precision falls from 0.5614 to 0.2837 and specificity from 0.9793 to 0.6567. False negatives decrease from 4434 to 849 and false positives rise from 678 to 11242. This is an in-sample threshold-selection comparison on validation, not a test improvement estimate. For A1 the stored search winner is 0.455455, while A1's applied primary row deliberately uses 0.5; A2 uses that same prediction vector at the searched threshold. The A1/A2 difference in thresholded metrics is threshold choice, not retraining.

## RQ4: feature reduction

A2's AP is 0.424755. A3-15 achieves 0.424146 (loss 0.000609), A3-10 0.422151 (loss 0.002604), and A3-5 0.358293 (loss 0.066463). Both 15 and 10 satisfy the prespecified 0.01 margin and 5 does not, so REDUCED chooses A3-10. This removes 11 of 21 features (52.38%) with a 0.002604 absolute validation AP loss, approximately 0.61% relative to A2. A3-21 is diagnostic only and reproduces A2 AP. Full-training A3-10 input order is HighBP, HighChol, CholCheck, BMI, HeartDiseaseorAttack, HvyAlcoholConsump, GenHlth, DiffWalk, Sex, Age. Gain rankings are model-derived associations, not causal explanations. Full and fold-specific lists, scores and row hashes are in the feature verification output.

A3-10 uses the same selected B3 hyperparameters as A2, but its feature-selection ranker and classifier were each refit. Its optimized validation F2 is 0.600262; comparing it to A2's optimized 0.603226 uses thresholds optimized separately on the same validation set. The fit times saved in CV are hardware- and fold-specific; the artifacts do not establish deployment latency or statistical noninferiority.
