# Provenance exception register — all decisions pending

Named exceptions cover the inspected materials; historical provider records are incomplete, so exhaustiveness across unavailable history cannot be asserted. Locations below are relative to `evidence/` unless a numbered report is named.

## P01 — A4 DEV interactive execution
**Evidence location:** `a4_context/A4_V4_DEV_POSTRUN_AUDIT.md; A5_V4_PROVENANCE_EXCEPTION_REGISTER.md first table`. **Known:** Interactive is reported; committed run evidence missing. **Unknown:** Path and same-session identity unknown. **Impact:** Weaker execution provenance. **Mitigation and reviewer decision:** Retain source/archive and replay; reviewer accept/reject.

## P02 — A4 approver H and author
**Evidence location:** `A5_V4_PROVENANCE_EXCEPTION_REGISTER.md first table`. **Known:** Same person reported. **Unknown:** Identity and authority unauthenticated. **Impact:** Original approval independence uncertain. **Mitigation and reviewer decision:** Authenticate distinct reviewer; accept/reject historical exception.

## P03 — A4 remaining decisions handover
**Evidence location:** `a4_context/A4_V4_REMAINING_DECISIONS.md; A5_V4_PROVENANCE_EXCEPTION_REGISTER.md first table`. **Known:** File exists in work tree; not in original DEV inventory. **Unknown:** Prior recipient package unavailable. **Impact:** Review context may have been incomplete. **Mitigation and reviewer decision:** Include file and decide historical exception.

## P04 — A4 test logs
**Evidence location:** `A5_V4_PROVENANCE_EXCEPTION_REGISTER.md first table`. **Known:** 295 V3 and 16 V4 passes reported. **Unknown:** Same-run bound IDs unavailable. **Impact:** Pass counts cannot be independently assigned. **Mitigation and reviewer decision:** Inspect original provider evidence or accept uncertainty.

## P05 — XAI targeted QA recovery
**Evidence location:** `A5_V4_PROVENANCE_EXCEPTION_REGISTER.md first table`. **Known:** Interactive recovery reported, fixed paths can overwrite. **Unknown:** Invocation and overwrite history unknown. **Impact:** Runtime source and continuity uncertain. **Mitigation and reviewer decision:** Preserve JUnit/logs and review subsequent QA.

## P06 — Original QA figures
**Evidence location:** `A5_V4_PROVENANCE_EXCEPTION_REGISTER.md; A5_V4_V6_QA_TECHNICAL_CLOSURE.md`. **Known:** Some earlier figure provenance is unresolved; v6 synthetic output exists. **Unknown:** Missing original artifacts and completeness unknown. **Impact:** Cannot independently assess absent originals. **Mitigation and reviewer decision:** Locate original QA export or accept limitation; do not substitute synthetic figures.

## P07 — LIME v2 extraction recovery
**Evidence location:** `A5_V4_LIME_V2_DEPLOYMENT_EXCEPTION_REPORT.md`. **Known:** Benchmark notebook manifest extraction defect and interactive recovery documented. **Unknown:** Uninterrupted committed execution not established. **Impact:** Archive content integrity does not prove execution path. **Mitigation and reviewer decision:** Review recovery, source, inventory; explicit acceptance.

## P08 — Execution-count evidence
**Evidence location:** `candidate_v7_subject_evidence_20261206/production_attempt.log; release_candidate_v7_risk/DEPLOYMENT_RUNBOOK.md`. **Known:** Logs/subject are available. **Unknown:** Executed notebook cell counts and provider trace not supplied. **Impact:** Sequence cannot be independently attested. **Mitigation and reviewer decision:** Obtain provider history or explicitly decide limitation.

## P09 — Notebook/session/image identifiers
**Evidence location:** `SHAP_BENCHMARK_V2_EVIDENCE_BINDING.json; candidate_v6_qa_evidence_20261205/evidence/setup.json; candidate_v7_subject_evidence_20261206/production_attempt/subject.json`. **Known:** Older runs show null provider fields; v7 subject contains configured version. **Unknown:** Actual v7 session and provider image/version not independently attested. **Impact:** Cannot tie bytes to actual session. **Mitigation and reviewer decision:** Obtain provider evidence; reviewer accept/reject.

## P10 — Provider limits and quotas
**Evidence location:** `candidate_v6_validation_capacity_evidence_20261206/provider_runtime_observations.json; release_candidate_v7_risk/final_authorization_preparation/reviewed_capacity_evidence.json`. **Known:** Some cgroup/disk snapshots and general documentation available. **Unknown:** Applicable final-session limit, parent, timeout and quota unknown. **Impact:** Reserve and retry cannot be demonstrated. **Mitigation and reviewer decision:** Verify actual limits and independently decide residual risk.

## P11 — Historical team exposure
**Evidence location:** `lime_v1_qa_preapproval_handover_20261204/A5_V4_PRIOR_HELDOUT_EXPOSURE_LIMITATION.md`. **Known:** Prior shared test exposure is documented; attribution/dates reported. **Unknown:** Influence on selection unknown. **Impact:** Untouched-team-test claim unsupported. **Mitigation and reviewer decision:** Disclose limitation and obtain scientific decision.

## P12 — SHAP draft failure and approval
**Evidence location:** `A5_V4_SHAP_BENCHMARK_V2_TECHNICAL_CLOSURE.md`. **Known:** Failed draft reported; structured approval exists. **Unknown:** Failure log and authenticated approval missing. **Impact:** Failure history and decision authenticity uncertain. **Mitigation and reviewer decision:** Obtain records or accept unknown.

## P13 — LIME approval and custody
**Evidence location:** `A5_V4_LIME_BENCHMARK_V2_TECHNICAL_CLOSURE.md`. **Known:** Approval fields contain y and content verification reported. **Unknown:** Identity, authority and custody not authenticated; original ZIP inaccessible. **Impact:** Scientific acceptance and archive recheck uncertain. **Mitigation and reviewer decision:** Supply original ZIP and authenticated decision.

## P14 — V7 evidence deployment mismatch
**Evidence location:** `05_ARTIFACT_HASH_VERIFICATION.md`. **Known:** Prepared and deployed QA/capacity bytes differ. **Unknown:** Future mounted bytes and genuine decision unknown. **Impact:** Gate will reject if bound hashes differ. **Mitigation and reviewer decision:** Stage matching bytes after review and attest all five runtime files.

## P15 — Protected-attempt history
**Evidence location:** `07_HISTORICAL_RUN_LEDGER.md`. **Known:** Local evidence and no authenticated external history. **Unknown:** Prior attempts and concurrent execution unknown. **Impact:** Cannot assert empty history. **Mitigation and reviewer decision:** Reviewer obtains register/provider history and determines eligibility.

## P16 — V7 SUBJECT_ONLY run binding
**Evidence location:** `candidate_v7_subject_evidence_20261206/SHA256SUMS; production_attempt.log`. **Known:** Three files match inventory; expected run ID is supplied by task. **Unknown:** Run ID not in preserved evidence. **Impact:** Run attribution not independently verified. **Mitigation and reviewer decision:** Obtain provider-linked export and attest identity.

## P17 — QA startup warnings
**Evidence location:** `A5_V4_V6_QA_TECHNICAL_CLOSURE.md; candidate_v7_subject_evidence_20261206/production_attempt.log`. **Known:** wrapt startup warning, other synthetic warnings recorded. **Unknown:** Effect in future session unknown. **Impact:** Environmental fragility. **Mitigation and reviewer decision:** Review frozen environment diagnostics and monitor; stop on new failures.
