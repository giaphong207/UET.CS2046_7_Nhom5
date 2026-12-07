# Short controlled deployment sequence — FINAL PENDING

1. Do not repeat the completed probe. Review `CAPACITY_DECISION.md`, obtain exact applicable time/memory/storage/output limits and defensible full-workflow upper estimates and prove >=20% reserve. If essential costs cannot be bounded using existing evidence, use the one focused validation-only exercise described there; never use held-out rows or retrain. Reviewer finalizes `runtime/reviewed_capacity_evidence.json` and records its exact SHA256.
2. Independently authenticate reported agreement to version-binding amendment, manual governance, TEST_STARTED definition and probe; decide all remaining scientific, waiver, provenance, capacity and exact-subject issues using `REVIEWER_APPROVAL_CHECKLIST.md`. Confirm actual Kaggle session identity and dataset snapshot can be attested before cell 8; otherwise stop. `config.notebook_version` remains the legacy subject reference only if that narrow amendment is genuinely accepted; do not describe it as actual provider version.
3. Independently authorized reviewer completes `authorization.json`: exact subject and QA hash already filled; replace capacity evidence hash after finalization; fill six authentic decision booleans, identity, UTC, custody/restrictions, provider reference and four verified positive limit/upper-estimate pairs, each <=0.8. Set APPROVED only after all decisions. Verify real previous attempt history; replace `register.json` `prior_attempts: null` with true history. No PENDING value is an approval.
4. Only when protected single-attempt launch preparation actually begins, under accepted TEST_STARTED definition, record genuine RESERVED and TEST_STARTED in external register; fill `register.json` with matching subject, reviewer/operator/reference, real timestamps, controls and custody. Attempt is consumed if setup fails; preserve evidence and require separately authorized infrastructure-only retry. Do not fabricate or predate records. Change runtime `mode` to `AUTHORIZED_FINAL` only after this genuine authorization and register snapshot exist.
5. From `a5_v4_final_work`, review all five files in `v6_final_capacity_closure/runtime/`, then upload exactly one private runtime dataset version (metadata file is CLI configuration, not one of the five runtime payload files):

```bash
kaggle datasets version -p v6_final_capacity_closure/runtime -m 'Reviewed exact-subject single attempt' -r skip
kaggle kernels push -p v6_final_blocker_resolution/offline_kernel --no-run
```

Before executing those write commands, confirm existing dataset `humanormalife/a5-v4-v6-runtime`, destination, privacy, current Kaggle CLI options and reviewer-controlled contents. Capture runtime dataset version and independent downloaded file hashes, actual resulting notebook provider version, source references, privacy, CPU and internet=false. The notebook update is a single controlled save, not a run; `--no-run` itself does not prove what a later session mounts.
6. The sole operator starts one reviewer-observed private CPU/offline interactive session, executes exact original cells 1–7 in order, then pauses **before cell 8**. Do not insert extra code cells: history guard requires eight original cells. Reviewer obtains provider-authenticated session/notebook identity and runtime dataset version/actual five mounted file hashes through provider UI or separate external process, binds them to subject hash and attempt in the external register, and confirms source code, sources, privacy, offline, exclusive operation and custody. If any fact or identity cannot be independently established for that exact running session, stop before cell 8. Only after exact-subject authorization and all conditions does reviewer decide whether to allow the operator to run cell 8 once. No FINAL execution is requested or performed by this preparation.

Read-only checks before any write:

```bash
python3 v6_final_blocker_resolution/audit_provider_notebook.py --download v6_provider_verified_20261205_232806
python3 v6_final_blocker_resolution/audit_provider_notebook.py --download v6_final_blocker_resolution/offline_kernel --require-offline
python3 v6_final_capacity_closure/check_runtime_pending.py
```
