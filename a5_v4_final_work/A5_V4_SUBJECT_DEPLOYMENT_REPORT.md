# A5 V4 subject deployment — PENDING acceptance records

The existing evidence archive `final_v2_deployment_20261203/A5_V4_FINAL_EVIDENCE_V2.zip` is reused unchanged. SHA256 `aae8fff09b2217e02fe59f1da0224167cb3269f705128b41077ae1c4f8074d50`. It contains exactly 194 files, with no duplicate/unsafe members, CRC failures or byte differences from original evidence; `verify_and_stage.py` checked the original and staged recursive inventories: M0 40 entries, targeted XAI 39 and release QA v3 110. The adapter report SHA256 is `d556339fe08abd3301474b7bcff3d0f0b9f69a7ee53fc62b39eeae14a4bd0229`. The extracted upload root is `final_v2_deployment_20261203/evidence_dataset`; it contains the three evidence trees, validation report and exact reviewed notebook. The verification script `verify_uploaded_evidence.py` checks all nested bytes after staging or upload. It has passed against local staging. No Kaggle upload or mounted-file check has occurred in this work; do not assume provider transport preserved bytes until verifying the mount.

Exact identities: original policy SHA256 `338d0bc400e3df477a85e3101eeaedf465f91b5cc79351e02bb96564b16b7886` (one permutation, proposed), scientific ZIP SHA256 `61ad309049e8725e4999b10eba336e4a53f6e77cb540a4e99bcd81959f949dcc`, and notebook SHA256 `d5e502151a642b123ad88ad90dd8f0b4b3dda56f20f6b2f5e8413bebd2c7ea01`. The M0 Base64 payload decodes to ZIP SHA256 `b20a79dd9d67f191c0adf7b0c05586cf6eebd11d25d8dbd6e86ae387f7610805`. The original M5 preparation bundle is `m5_kaggle_preparation_revised_bundle.zip`, SHA256 `b0073a91de0f841b43679aedcf98d0c8b7ce097eb855b594f756536789f90ada`.

## Team records — missing

The user reports review is complete, but no actual decision record, identities, dates or references accompanied the request or was found in the workspace or a targeted Drive search. Therefore no TEAM_ACCEPTANCE.json or EXECUTION_ACCEPTANCE.json has been created and no acceptance is inferred. Both original templates remain unchanged. The user has been asked for the actual record. Before populating the two required files, obtain:

- Team reviewer identity, acceptance timestamp and reference; recorded acceptance or rejection of exact XAI policy digest and one-permutation budget, ordinal-categorical LIME semantics and limitations, M0 absolute 1e-7/relative 0 tolerance, DEV and QA provenance limitations, unified A/B/C contract and bootstrap contract.
- Execution reviewer identity, acceptance timestamp and reference; evidence and provenance review references; explicit capacity and feature-semantics review, operator and output custodian, storage/retention arrangement, single-run controls and a specific retry procedure. The team and execution reviewers may be the same only if the real record says so.

`final_consumer.acceptance` requires ACCEPTED status, reviewer, accepted_at, reference and the interactive DEV provenance, M0 numerical policy, unified contract and bootstrap booleans. `require_explanation_policy` additionally requires xai_policy true and exact policy digest. `release_runner.build_subject` requires an ACCEPTED execution record, reviewer/date/reference, true interactive_provenance, single_execution_policy, retry_policy, synthetic_qa_provenance, capacity_review and feature_semantics_review, the exact XAI digest, and nonempty accepted_single_execution_and_retry_details and evidence_and_provenance_review_references. Operator/custodian and the other scientific decisions must be recorded faithfully in those details or associated reviewed record even though the code does not separately enforce each. A record cannot be validated or marked accepted without that evidence.

## Runtime configuration

`final_v2_deployment_20261203/runtime_subject/a5_final_runtime.json` is the separate subject-mode runtime file. It contains no FINAL approval path or acceptance placeholders. The paths below reuse the existing requested dataset names; mount paths and availability have not been verified in Kaggle and must be corrected in this external JSON if the actual account/slug differs. Do not edit the reviewed notebook.

```json
{
  "action": "subject",
  "m0_input": "/kaggle/input/datasets/humanormalife/uet-diabetes-a5-v4-m0-byte-preserved/A5_V4_M0_Kaggle_Input_Bundle.zip.base64.txt",
  "release_source": "/kaggle/input/datasets/humanormalife/uet-diabetes-a5-v4-final-release-source-v1/A5_V4_FINAL_Release_Source_v1.zip.base64.txt",
  "release_notebook": "/kaggle/input/datasets/humanormalife/uet-diabetes-a5-v4-final-evidence-v2/A5_V4_FINAL_Release_v2_Kaggle.ipynb",
  "data": "/kaggle/input/datasets/alexteboul/diabetes-health-indicators-dataset/diabetes_binary_health_indicators_BRFSS2015.csv",
  "m0_evidence": "/kaggle/input/datasets/humanormalife/uet-diabetes-a5-v4-final-evidence-v2/m0_registry_evidence_20261202",
  "xai_evidence": "/kaggle/input/datasets/humanormalife/uet-diabetes-a5-v4-final-evidence-v2/xai_qa_evidence_20261203",
  "release_qa": "/kaggle/input/datasets/humanormalife/uet-diabetes-a5-v4-final-evidence-v2/release_qa_v3_evidence_20261203",
  "validation_report": "/kaggle/input/datasets/humanormalife/uet-diabetes-a5-v4-final-evidence-v2/validation_adapter_report.json",
  "team": "/kaggle/input/datasets/humanormalife/uet-diabetes-a5-v4-final-runtime/TEAM_ACCEPTANCE.json",
  "execution_acceptance": "/kaggle/input/datasets/humanormalife/uet-diabetes-a5-v4-final-runtime/EXECUTION_ACCEPTANCE.json"
}
```

## Kaggle handoff

1. Upload the **contents** of `evidence_dataset` as dataset `humanormalife/uet-diabetes-a5-v4-final-evidence-v2`, preserving the three directory trees and every nested `.npz`, PNG, PDF, JSON and inventory file. Alternatively unpack the existing ZIP locally and upload its contents. The notebook requires unpacked directories, not an attached unopened ZIP. The dataset slug is the requested mount, not a claim that this upload already exists. After upload, run the separate standard-library `verify_uploaded_evidence.py /kaggle/input/datasets/humanormalife/uet-diabetes-a5-v4-final-evidence-v2` in a separate inspection session; this verifies every nested file and the notebook/report hashes. A separate inspection session avoids contaminating the FINAL notebook's required ordered cell history.
2. Attach the original M0 input dataset `humanormalife/uet-diabetes-a5-v4-m0-byte-preserved`, scientific source dataset `humanormalife/uet-diabetes-a5-v4-final-release-source-v1`, the existing M5 preparation dataset `humanormalife/uet-diabetes-v3-m5-revised`, and the canonical `alexteboul/diabetes-health-indicators-dataset`. If a provider mount differs, change only the external runtime JSON; notebook and reviewed source remain unchanged. Attach the exact v2 notebook separately as the notebook to execute and as the evidence-dataset file that is hashed in the subject.
3. Once genuine records exist, put them as `TEAM_ACCEPTANCE.json` and `EXECUTION_ACCEPTANCE.json` beside `a5_final_runtime.json` and upload those three files as `humanormalife/uet-diabetes-a5-v4-final-runtime`. No `FINAL_APPROVAL.json` is needed for subject mode. Preserve review references and the exact uploaded bytes. Ensure exactly one `a5_final_runtime.json` is attached.
4. Only then run `A5_V4_FINAL_Release_v2_Kaggle.ipynb` in a clean audited session with `action: subject`, preserving actual session and notebook provenance, execution-history identity, logs and emitted subject. No audited v2 subject execution has occurred yet. Review and bind the exact subject in a separate authentic human approval before any possible future run mode.

## Boundary checks

Source inspection shows subject mode calls `build_subject`, which hashes and verifies the DEV archive/manifest/authorization, canonical CSV and split bytes, M0 and QA inventories, validation report, accepted records, code/policy and attached notebook identities. Hashing the canonical CSV reads the file as bytes but does not parse records. Subject mode does not call `real_loader`, deserialize the registry, score held-out rows, perform bootstrap or run SHAP/LIME. A synthetic subject-mode loader-boundary regression passed; `tests/test_release_qa.py` passed 4 tests and 4 subtests locally. These tests do not substitute for audited v2 subject execution. The notebook compares Jupyter raw cell history to the attached reviewed notebook before invoking the runner; this is not provider-signed attestation and cannot establish all provider metadata.

FINAL remains PENDING. No original evidence, templates or scientific policy were modified; no A4 retraining, M0 replay, real held-out evaluation, official bootstrap or explanation was run.
