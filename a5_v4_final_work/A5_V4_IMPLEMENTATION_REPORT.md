# A5 V4 implementation status

Input integrity passed locally; see `input_integrity_report.json`. The original archive, authorization, manifest, source subject and every source file, protocol, environment lock, dataset, split, inventory, and selection-lock bindings were checked against actual bytes. No registry was deserialized. The registry replay is prepared but has not been executed in the required Linux/Python 3.13.18 environment, so its behavior remains unverified.

Implemented: input integrity CLI; validation-only replay CLI with exact environment check, model/alias/configuration and feature checks, validation prediction comparison (absolute tolerance 1e-7, no relative tolerance), fit guards, and report; synthetic metric and paired-bootstrap primitives; release barrier; transport and notebook scaffolds. Bootstrap draws are returned for export but the official export pipeline is not implemented. Real FINAL consumer, full authorization binding, explanation implementations, plot and manifest exports are incomplete. The FINAL scaffold deliberately always stops, including if an apparently approved record is supplied.

V3-to-V4: V3 `analysis.py` assumes the V3 combined A4 artifact and release contract and cannot be used unchanged. Its paired indices, training background, permutation positive-probability SHAP, 500/100 budgets and LIME approach are useful design references; V4 requires the DEV registry, five comparisons, fixed model aliases, A1 0.5 primary threshold and separately reviewed subject. V3 explanations have not been ported or validated here.

The original DEV was Interactive. C's baseline agreement is not acceptance of that provenance or FINAL release. No held-out scores, outcomes, bootstrap, explanations or retraining were performed.
