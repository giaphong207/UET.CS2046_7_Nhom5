# Local M5 preparation evidence

Status: **BLOCKED — NOT READY FOR OFFICIAL RELEASE REVIEW**.

`local_validation_summary.json` is the current index. The 295 local regressions
ran on the byte-identical PR #5 reference tree; the user designated PR #7 commit
614ff78e25af65502bb20b995b003dcca922b75c with exactly that same 62-file tree.
Nine final preparation safety checks and four export fixture checks pass.

`preparation_safety_validation_initial.json` retains the historical initial
empty-tree builder error. The final result is in
`preparation_safety_validation_final.json`, bound to the shipped code hashes.
`prior_preflight_run_metadata.json` preserves the original helper identity for
source/data/gate/plan and constructed-data compatibility evidence. The shipped
helper's final environment result is separate; only SHAP/LIME are missing.

Local plan paths are historical preparation paths, not Kaggle execution paths.
The notebook generates fresh Kaggle commands and output paths. Source archives
contain all tracked root files; the CSV, original models and sealed sensitivity
outputs are not copied into this preparation bundle. Existing-file hashes record
38 preserved inputs/documents/sensitivity artifacts.

No official A4/A5, held-out model evaluation, official SHAP/LIME, or Git
commit/push/merge was performed by M5. No actual Kaggle preflight is established.
