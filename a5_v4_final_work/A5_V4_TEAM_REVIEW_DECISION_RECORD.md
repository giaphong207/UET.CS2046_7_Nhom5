# Team review decision record — amendment pending

Evidence: the two screenshots supplied with the 2026-12-03 request, transcribed by the requester in this session. No authentic reviewer names, timestamps, source conversation links, signatures or approval reference are available. This is a record of content, not a signed authorization; the screenshots do not authorize held-out execution.

Accepted: FINAL=B3, REDUCED=A3-10; three-fold CV, frozen selection, 1,000 paired draws, numerical tolerance atol=1e-7 rtol=0 and general bootstrap contract. FINAL_minus_B3 is an identity sanity check, not evidence of improvement. A's exact reproduction is reported in the screenshots; the independently inspected adapter evidence also reports exact validation equality for both models.

Required changes: prespecify two F2 contrasts at applied thresholds; benchmark permutation SHAP on real B3 validation features at 1, 4, 16; prespecify sampling, background and local-case rules; preserve low local R²; document named provenance exceptions; enforce independent approval and one official result. AP cannot change solely by altering a threshold for fixed scores; training class weights can change the ranking and AP.

Conditional acceptance: ordinal features treated categorically by LIME only with limitations and feature-space verification; provenance requires explicit named exceptions and acceptance, not a generic missing-metadata statement. The reported 76 PASS is a team statement, not verified independent evidence here.

Proposals requiring confirmation: 4 vs 16 strict rank rule and fallback; capacity limits; inclusion of A3-10; one median vs median plus maximum-probability case per category; low-fidelity cutoff and handling. Median/highest selection examples and fallback 4 are illustrative proposals, not settled rules. D must approve the study and amendment with an authentic dated reference. FINAL remains PENDING.

## Subsequent team update — supersedes earlier open options

The latest request reports team agreement to include both B3 and A3-10 in the proposed validation benchmark, apply the two-model strict ranking rule and the median-plus-category-extreme case rule, and adopt the internal LIME fidelity warnings. The two F2 contrasts are replaced as specified in `A5_V4_F2_BOOTSTRAP_CONTRACT.md`; their final group confirmation is still required. The study itself still needs an authentic independent benchmark approval from Ngân, including actual reviewer identity, UTC timestamp, reference, custody and access restrictions. The supplied prompt is not that approval.

Operational assignments supplied: Hưng is FINAL operator and original A4/A5 output custodian; Thành integrates into the shared repository; Ngân independently reviews hashes, manifests and QA; Phong synthesizes SP2 using verified outputs. No original outputs may be overwritten. Preserve each retry's logs and reason and apply the stricter existing retry procedure. No FINAL approval is created by this record.
