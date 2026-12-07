# Remediation changes

- Recorded all ordered grid values and exported 32 configurations; the runner rejects mismatched values, grid order and FINAL candidate order. Fixed estimator parameters are retained.
- Documented full-precision grid and FINAL selection, REDUCED eligibility and pending numerical-tolerance confirmation; existing decision behavior retained. Added focused boundary, tie, protocol, metric and threshold tests.
- Recorded all five prospective bootstrap comparisons and the threshold/metric contract; no held-out computation was run.
- Revised V4 source transport to accept a ZIP or automatically unpacked Kaggle input while preserving checksum checks; preserved the audited 48-package environment and unique result path.
- Documented the full fit count, provider limits, capacity uncertainty, warning, and proposed alternative provenance. Regenerated source bundle, notebook and authorization subject.

See `evidence/synthetic_tests.log` and `evidence/test_context.txt` for actual checks and limitations, and `A4_V4_FINAL_REVIEW.md` for the approval checklist. No approval is represented by this package.
