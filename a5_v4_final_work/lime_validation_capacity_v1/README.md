# Validation-only LIME capacity benchmark v1 — approval pending

This separate capacity study is proposed for B3 and A3-10; it does not repeat SHAP, read target values, process held-out observations, fit predictive models or produce official explanations. It uses eight deterministic canonical validation IDs (seed 42) shared across models, and **all canonical training feature rows** as the LIME reference, preserving the production candidate's explainer construction. These validation rows are capacity probes, not confusion-category cases. For each case a fresh `LimeTabularExplainer` is constructed, seeded 42; 5000 perturbations, at most 10 features, class 1, quartile discretization, categorical binary/ordinal semantics and selected-space adapter match the current candidate. LIME's local Ridge surrogate fit is allowed; predictive fitting is blocked. Each model runs in an isolated process. Store IDs, local contributions and attributions privately.

Before execution, an independent reviewer must approve the exact `lime_protocol.json` digest and data/model scope and provide an authentic `LIME_CAPACITY_APPROVAL_PENDING.json` replacement with schema `A5_V4_LIME_CAPACITY_APPROVAL_1`, status `APPROVED`, both models, scope and unchanged digest, real reviewer, UTC timestamp, reference, output custody and access restrictions. Structural checks are not identity authentication. Do not run using the pending template.

## Kaggle attachments and configuration

1. Attach existing M5 audited preparation dataset `humanormalife/uet-diabetes-v3-m5-revised` (or `../../m5_final_audit_20261125T063753Z/revised/package_final/m5_kaggle_preparation_revised_bundle.zip`, SHA256 `b0073a91de0f841b43679aedcf98d0c8b7ce097eb855b594f756536789f90ada`).
2. Attach existing `humanormalife/uet-diabetes-a5-v4-m0-byte-preserved`, file `A5_V4_M0_Kaggle_Input_Bundle.zip.base64.txt`.
3. Attach canonical `alexteboul/diabetes-health-indicators-dataset`, file `diabetes_binary_health_indicators_BRFSS2015.csv`, SHA256 `19f367e3e3350768f0c144c5d73ee5b355f67a57eaaa86ca7bd8aec594d8b1d0`.
4. Attach `A5_V4_LIME_Capacity_v1_Source.zip.base64.txt`, the authentic separately approved capacity record, and a config named exactly `lime_capacity_runtime.json` copied from `lime_capacity_runtime.template.json` with their exact `/kaggle/input/...` paths and both models. The proposed source dataset slug is `humanormalife/uet-diabetes-a5-v4-lime-capacity-v1`; runtime slug `humanormalife/uet-diabetes-a5-v4-lime-capacity-runtime-v1`. These are proposed, not created or verified. No FINAL approval is attached.
5. Import `A5_V4_LIME_Capacity_v1_Kaggle.ipynb`. Supply provider session/notebook/image and quota information if known; record unknowns as unknown. Run only after authentic independent approval.

The notebook uses M5 offline environment, checks protocol-bound approval before recovering byte-preserved DEV, uses unique run directories and two isolated workers, and inventories complete results. Per-case results include explainer initialization, explanation time, perturbation throughput and weighted local R², retained contributions, and model-specific memory peak. Process wall time includes cold imports/model/reference loading; first case gives cold explainer cost, other seven give subsequent measurements. Storage observation is for pre-environment worker output and must not be mistaken for final evidence size. Retain failed outputs and logs without a completion claim; apply team retry/custody policy.

`/kaggle/working/m5_<timestamp>_<uuid>/lime_capacity_output/` contains protocol, approval, source ZIP, canonical split IDs, model reports, logs, M5 evidence and inventory. Independently verify with audited Python and the trusted source ZIP hash from this package's `SHA256SUMS`:

```
/kaggle/working/m5_<timestamp>_<uuid>/venv_frozen.<id>/bin/python \
  /kaggle/working/m5_<timestamp>_<uuid>/lime_source/lime_verify.py \
  /kaggle/working/m5_<timestamp>_<uuid>/lime_capacity_output \
  --source-sha256 <trusted-LIME-source-ZIP-SHA256>
```

Keep source, inventory digest, output, run logs and provider identity in the approved private location. This measures capacity probes only; a separately audited end-to-end FINAL rehearsal must include metrics, bootstrap, SHAP, LIME, plotting, exports, verification and I/O. At least 20% headroom must be reviewed against each applicable time, memory and output quota; unknown limits cannot establish approval. Local synthetic tests: `python3 -m unittest discover -s tests -v`. LIME is not installed locally and no real runtime test has occurred.

A proposed `lime_capacity_runtime.json` is included with the slugs above; check the actual mounts before use. Upload only the runtime JSON and the independently authenticated approval record named `lime_capacity_approval.json` as the runtime dataset; the included pending template must never be relabeled as approved. Upload the source Base64 as the separate source dataset.
