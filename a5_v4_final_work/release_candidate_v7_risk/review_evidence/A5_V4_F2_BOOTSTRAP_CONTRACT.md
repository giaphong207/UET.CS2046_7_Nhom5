# Proposed amended F2 bootstrap contract — user-reported reviewer decision

The user reports that independent reviewer Ngân selected all three secondary F2 contrasts below. Original reviewer communication and authority are not in the inspected evidence; this is a reported decision, not authenticated approval or an implemented FINAL release. Prespecify and independently confirm before protocol freeze.

1. `F2_A1_minus_B3_at_reference_threshold`: A1 and B3 both use 0.5, a common-threshold weighting comparison; B3's primary applied threshold is unchanged.
2. `F2_A2_minus_A1`: A2 uses its frozen validation-selected applied threshold 0.45545454545454545, A1 uses 0.5. Require exact A1/A2 probability-array identity; this compares thresholds on shared probabilities.
3. `F2_REDUCED_minus_A2`: REDUCED (A3-10) uses 0.4307070707070707 and A2 uses 0.45545454545454545, their frozen validation-selected applied thresholds. This is a joint model/feature-set and potentially different-threshold comparison; it is not an isolated causal effect of feature reduction.

F2 = 5TP/(5TP+4FN+FP), zero denominator gives 0, classify positive when p >= threshold. Draw 1,000 attempted paired with-replacement bootstrap samples of N positions with numpy default_rng(42), a shared draw matrix for all AP and F2 contrasts; exclude single-class draws without replacement and record attempted, valid, excluded, draw indices and mask. Use 95% percentile intervals with numpy method=linear. Thresholds are fixed throughout, with no threshold reoptimization. All three are secondary; present explicit multiple-comparison caveat and no multiplicity-adjusted inference.

The five primary AP comparisons remain `B2_minus_B1`, `B3_minus_B1`, `A1_minus_B3`, `REDUCED_minus_A2`, `FINAL_minus_B3`; the last is an identity sanity check, not improvement evidence. The historical `amendment_v1/bootstrap_amended.py` implements only the prior two-F2 candidate; it is not yet updated for the third contrast or integrated into FINAL. Version implementation and scientific protocol, perform synthetic and independent release QA, and obtain authenticated approval before any execution. FINAL remains PENDING.

These threshold values are recorded in `lime_v1_qa_preapproval_handover_20261204/DEV_selection_lock.json` (SHA256 `24e897514905fab09af9be29b81df355dce2397f15fafa807232a8ffeb95201d`). The lock also lists an A1 searched threshold, but A1 is applied at the reference threshold 0.5 for this contract.
