# Pre-FINAL QA checklist — PENDING

Status labels: VERIFIED means reproduced local evidence/content checks, not human authentication. REPORTED is an assertion awaiting original evidence. PROPOSED means not yet approved or integrated. PENDING means no completed evidence; UNKNOWN means applicable fact/limit unavailable. Do not complete unchecked boxes based on this document alone.

- [x] VERIFIED: LIME v2 archive, sidecar, 48 inventory entries, source identity and original verifier CONTENT_VERIFIED; 16 validation cases, 80,000 prediction rows. Evidence binding and technical closure contain exact hashes and limits on what can be inferred.
- [x] VERIFIED: SHAP v2 archive/inventory and original independent verifier CONTENT_VERIFIED for 18 configurations; 4 vs 16 global rank criterion passed, subject to capacity and human acceptance. Local attribution stability is not established.
- [x] VERIFIED: Original real-benchmark notebook manifest-extraction defect reproduced; separately proposed corrected notebook and local synthetic extraction regression prepared. Original evidence and notebook are retained. Review of changed notebook is pending.
- [x] VERIFIED: Synthetic smoke notebook extracts all ZIP entries including manifest; 35 package inventory hashes and M5 bundle hash match. Local extraction/compilation tests pass with a mocked subprocess; this is not an M5 smoke run.
- [ ] PENDING: Standalone smoke is NOT_EXECUTED — WAIVER_REQUESTED by the operator; independent review of the waiver remains pending. Run the consolidated candidate v4 M5 synthetic regression and rehearsal, including migrated real-library checks; preserve logs and do not infer a smoke PASS.
- [ ] PENDING: Authenticate original LIME approval, reviewer identity/authority, substantive scope, custody/access restrictions and acceptance of reported interactive recovery. The record passes the technical gate but its `reference`, `output_custody` and `access_restrictions` are `y`. The successful run was interactive, not an established uninterrupted Save & Run All.
- [ ] REPORTED: Ngân selected three F2 contrasts; authenticate underlying decision, exact thresholds and multiplicity caveat. PROPOSED: four SHAP permutations and local case and LIME fidelity policies; independently confirm exact interpretation and implementation before freeze.
- [ ] UNKNOWN: provider limits, full runtime and memory/storage output under exact production conditions, >=20% reserve, and separately budgeted infrastructure retry. Follow `A5_V4_KAGGLE_RESOURCE_EVIDENCE_CHECKLIST.md`; the 49.620 s mixed partial XAI sum is not full runtime.
- [ ] PENDING: Address historical team-level held-out exposure and prior provenance exceptions. No untouched-team-test claim is supported; no further held-out processing now.
- [ ] PENDING: Complete versioned integration, required tests, independently reviewed subject/source/policy, attempt governance, synthetic release QA, resource closure, authenticated independent authorization and custody, as specified in `A5_V4_FINAL_INTEGRATION_CHECKLIST.md`.

FINAL remains PENDING. No original fitted model was deserialized or held-out data processed for this QA package.
