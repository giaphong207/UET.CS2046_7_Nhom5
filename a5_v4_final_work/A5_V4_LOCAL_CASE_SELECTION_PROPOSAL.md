# Team-updated local-case selection and fidelity convention

For each model independently, classify by its frozen applied threshold (positive iff p>=threshold). For each available TP, TN, FP and FN category, select the observation closest to the numeric median probability; ties resolve to the smallest canonical row ID. Also select the largest probability for TP/FP, smallest probability for TN/FN, with smallest ID on ties. Deduplicate coincident representatives and record roles, ID, probability, category and candidate count. Mark missing categories explicitly. Maximum eight cases per model; use the identical selected IDs for both SHAP and LIME. Never choose or replace cases based on their explanations.

Retain all local weighted R² values and explanations. The team's internal convention is: R²>=0.5 no warning under this criterion; 0<=R²<0.5 low fidelity warning; R²<0 severe warning; nonfinite values are explicitly flagged. This is an internal warning convention, not a universal LIME reliability standard. No low-fidelity explanation is discarded. Maintain ordinal-as-categorical limitations, feature-space validation and noncausal interpretation.

The standalone `amendment_v1/case_selection_proposal.py` and its synthetic checks implement these rules; production XAI is not yet changed or released.
