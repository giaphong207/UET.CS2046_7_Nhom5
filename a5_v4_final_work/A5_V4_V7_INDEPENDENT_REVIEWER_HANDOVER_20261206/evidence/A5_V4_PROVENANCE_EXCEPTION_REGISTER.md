# Provenance exception register — all acceptance pending

| Exception and actual evidence | Impact / mitigation / remaining uncertainty | Status |
|---|---|---|
| A4 Interactive instead of Save & Run All, requester-reported; postrun audit lacks same-run provider attestation | Execution path cannot be independently proven; archive and source hashes plus M0 replay mitigate scientific risk, not custody uncertainty. | Pending explicit acceptance |
| Original approver H is also author, as reported by team; authorization records H | Independence not established; require distinct D for new FINAL subject. Identity/authority of H not authenticated. | Pending |
| A4 notebook version, session and image IDs unavailable | Provider execution identity unverified; retain original logs, manifests and hashes; no substitute attestation. | Pending |
| A4 same-run time/output quotas and CPU/cgroup peak missing | Capacity not assured; use new measured study and actual provider records. Reported duration and process RSS are not quotas. | Pending |
| Targeted XAI Interactive recovery reported, not independently logged; fixed log/XML paths permit overwrite; pytest invocation and overwrite count unknown | Exact runtime source and full history not independently established. Retained source/inventory/JUnit verify only their stated scope; run new audited QA. | Pending |
| M0, XAI QA, release QA v3 and validation adapters have missing provider version/session; image also absent for latter three | Hashes and replay support artifact integrity but not provider attestation; record identifiers where available in new runs. | Pending |
| A4 reported 295 V3 and 16 V4 passes lack conclusively same-run bound logs | Cannot verify same-session test execution; use available tests within their scope and new changed-code QA. | Pending |
| `fitted_models.joblib` reported omitted in D handover | Original archive inventory independently records member SHA256 d6a3bcb5fad6b67cb57414aa37f4a290018fd3084359721bc044d1ba61bbe2eb; M0 and validation adapter evidence loaded it. D's received package is unavailable, so its exact omission and package cannot be established. Do not claim global absence. | Investigation open |
| `A4_V4_REMAINING_DECISIONS.md` reported omitted | Present at `../a4_v4_dev_work/A4_V4_REMAINING_DECISIONS.md`; not listed in original DEV result archive inventory. D's received package is unavailable; which handover omitted it remains unknown. | Investigation open |
| Team screenshot reports D's 76 PASS | No corresponding identifiable D audit evidence inspected; do not count as verified. Request audit package and run identity. | Open |

See `../a4_v4_dev_postrun_audit/A4_V4_DEV_POSTRUN_AUDIT.md`, `A5_V4_M0_TECHNICAL_CLOSURE.md`, `A5_V4_XAI_QA_TECHNICAL_CLOSURE.md`, `A5_V4_RELEASE_QA_V3_TECHNICAL_CLOSURE.md` and adapter closure for detailed evidence. All acceptance status is unknown, not implied by this register.

## Subsequent SHAP v2 evidence

| Exception | Impact / mitigation / remaining uncertainty | Status |
|---|---|---|
| Separate failed draft extraction reported by requester; no matching draft log or separate provider run ID located in inspected archive/workspace | Cause, scope and relation to completed run cannot be established; retain and independently inspect original failure logs and IDs if supplied. Do not merge it into the completed run. | Open |
| SHAP v2 provider notebook version, session and image IDs and time/memory/output quotas are null in setup | Local hashes, output inventory, independent recomputation and environment evidence support integrity, not provider execution attestation or committed Save & Run All. Capture original provider records if available. | Pending review |
| SHAP v2 approval JSON structurally accepted; cryptographic identity and reviewer authority not verified | It is evidence of a recorded approval, not authenticated signature; obtain independent confirmation of approval/custody. | Pending review |

## 2026-12-04 newly disclosed prior held-out exposure

| Exception | Impact / evidence / remaining uncertainty | Status |
|---|---|---|
| Independent reviewer reports member B evaluated an earlier LightGBM pipeline on the same shared test partition during 21–22 November 2026. | Existing read-only split manifest and V3 historical audit document matching split and earlier LightGBM test exposure, but do not independently authenticate the newly supplied dates or attribution. Frozen current selection is validation-based; the team-level exposure could indirectly influence decisions, but causation is unproven. Current member A DEV and validation work is distinct. Do not claim an untouched team-level test. | Disclosure recorded; independent review pending |

See `lime_v1_qa_preapproval_handover_20261204/A5_V4_PRIOR_HELDOUT_EXPOSURE_LIMITATION.md`. No held-out outcomes were accessed or recomputed for this update.

## 2026-12-04 independent QA follow-up — explicit dispositions

All reviewer acceptance statuses below remain **PENDING/unknown**; earlier entries and evidence are preserved. Reported facts are attributed, not authenticated merely by inclusion here.

| Exception and supporting evidence | Impact | Mitigation and remaining limitation | Acceptance |
|---|---|---|---|
| DEV Interactive rather than committed Save & Run All, requester report; `../a4_v4_dev_postrun_audit/A4_V4_DEV_POSTRUN_AUDIT.md` | Same-run execution path cannot be attested | Preserve archive/source and M0 replay; they cannot establish provider run mode. | Pending |
| H recorded as DEV approver and team reports H is also author; postrun audit and prior register | Independence of original approval unestablished | Distinct reviewer for exact new FINAL subject; historical identity and authority not authenticated. | Pending |
| DEV provider notebook version, session, image identifiers not available in postrun audit | Same-run identity unresolved | Retain evidence, record future IDs; old identifiers remain missing. | Pending |
| DEV time/output quotas and memory/cgroup peak not available, see postrun audit and capacity review | Capacity cannot be inferred from timing or process RSS | Capture new-session limits and end-to-end measurements with reserve; unknown provider limits remain unknown. | Pending |
| Targeted QA Interactive recovery reported, no independent full run log; fixed output paths may overwrite history (`A5_V4_XAI_QA_TECHNICAL_CLOSURE.md`) | Exact runtime source and history uncertain | Retain original logs/JUnit; fresh changed-code QA; original missing execution history remains unresolved. | Pending |
| Reviewer reports previous QA package omitted `fitted_models.joblib`; received package unavailable | Reviewer could not inspect identity from that handover | Original archive actually contains this member; direct manifest-bound hash `d6a3bcb5fad6b67cb57414aa37f4a290018fd3084359721bc044d1ba61bbe2eb` verified; private copy now available. Exact previous omission cannot be independently established. | Open |
| Reviewer reports previous package omitted `A4_V4_REMAINING_DECISIONS.md` | Incomplete review context | File exists in `../a4_v4_dev_work/`; it is not an original DEV output ZIP member; received package unavailable, so exact omission remains unconfirmed. | Open |
| Failed SHAP draft extraction reported by requester; no separate identified log/run | Cause and relation to successful run uncertain | Retain failure logs if supplied; completed v2 evidence is separately bound, do not infer failure details. | Open |
| Reviewer reports B evaluated earlier LightGBM on shared held-out partition 21–22 Nov 2026; split manifest and V3 integration report independently document LightGBM and earlier exposure, not reported dates or attribution | Team-level untouched confirmatory test cannot be asserted; indirect influence possible, unproven | Explicit SP2 limitation, keep frozen validation selection and split; no basis to quantify or dismiss influence. | Pending |
