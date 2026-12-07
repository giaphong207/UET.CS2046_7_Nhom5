# Successor v7 — PENDING independent review and FINAL authorization

Work from this directory. Source schema and several filenames intentionally retain v6 internal version labels for compatibility; the source ZIP bytes and successor subject are new. The code has not established reviewer authenticity or actual provider session identity. Do not run FINAL until the independent controls below are complete. The operator-reported agreement is not authenticated approval.

1. Verify local package and source transport:

```bash
LC_ALL=C shasum -a 256 -c SHA256SUMS
python3 verify_release.py
cat targeted_qa.log
```

2. Check `deploy/source/dataset-metadata.json` and `deploy/runtime/dataset-metadata.json` match your Kaggle owner and unused private dataset slugs. Make datasets private at creation and verify privacy. With an authenticated Kaggle CLI:

```bash
kaggle datasets create -p deploy/source
```

If CLI/account defaults cannot guarantee private creation, use the Kaggle UI private dataset upload instead and verify the two source files. Do not publish either dataset publicly. The source metadata and runbook use `humanormalife`; if owner or actual mounts differ, update metadata, notebook metadata and runtime paths before proceeding.

3. Configure `deploy/runtime/a5_final_runtime_v6.json`: set real mounted file paths, a unique run identity and the exact intended Kaggle notebook version. Keep `mode` SUBJECT_ONLY. Source digest is prefilled. Attach the original M0 and canonical data and M5 listed in `deploy/notebook/kernel-metadata.json`. Review actual dataset snapshot versions. Create the private runtime dataset, then import `deploy/notebook/A5_V4_Official_FINAL_Kaggle.ipynb` in Kaggle, or push without running:

```bash
kaggle datasets create -p deploy/runtime
kaggle kernels push -p deploy/notebook --no-run
```

Verify private CPU, internet OFF, source datasets and actual mounts; ensure the attached notebook bytes match the executed notebook and the configured version is correct. If the provider cannot establish the needed version/session identity, stop. Execute all eight code cells in order in SUBJECT_ONLY mode. It hashes full input files, but does not parse held-out rows or deserialize the registry. Preserve logs and download `production_attempt/subject.json` from that session.

4. Extract successor identity, independently inspect subject fields and compare source/protocol/input hashes. Do not reuse v6's old identity:

```bash
python3 -c 'import hashlib,json,sys; x=json.load(open(sys.argv[1])); print(hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()).hexdigest())' /PATH/TO/subject.json
LC_ALL=C shasum -a 256 /PATH/TO/subject.json
```

The first digest is the canonical subject identity used by the validator; the second hashes the file bytes. Send the genuine evidence through the established independent review procedure. Complete `REVIEWER_DECISION_FORM.md`. Reviewer must authenticate exact amendment terms and examine targeted QA and earlier evidence. Populate `authorization.json` only from authentic approved records, with the complete successor subject, its canonical digest, verified applicable provider limits, risk acknowledgments, genuine decision reference, and hashes of the reviewed QA and capacity evidence files. The capacity evidence JSON is a draft; augment it with authenticated records and references before review. Compute hashes with:

```bash
LC_ALL=C shasum -a 256 deploy/runtime/reviewed_qa_evidence.zip deploy/runtime/reviewed_capacity_evidence.json
```

5. After all decisions and at the genuinely approved attempt start, the reviewer reserves the attempt and records TEST_STARTED in the independently controlled external register, with real chronology, then transcribes its snapshot into `deploy/runtime/register.json`. Do not create a premature record. Set runtime `mode` to AUTHORIZED_FINAL only after approval. Preserve identical subject-bound inputs, run identity and notebook version; deploy the five runtime files as a private version:

```bash
kaggle datasets version -p deploy/runtime -m 'Independently authorized successor attempt' -r skip
```

6. In the actual private CPU/offline execution session, run cells 1–7 in order and pause before the final eighth code cell. Independent reviewer must authenticate the real provider session/version, notebook cells, attached source snapshot and all five runtime-file hashes, and enforce sole operator and custody. The local validator cannot establish this attestation or prevent concurrency. If unavailable, STOP; do not run cell 8. After authenticated clearance, run cell 8 exactly once. The register must already contain the true TEST_STARTED event. No automatic retry; preserve partial files and logs on failure, and obtain independent classification and authorization before any infrastructure-only retry.

7. Download `production_attempt` including `final_custody_export.zip`, `.sha256`, `independent_verification.json`, `capacity_decision.json`, subject, register snapshot, resource observations and logs. Verify archive and retain separately:

```bash
cd /PATH/TO/production_attempt
LC_ALL=C shasum -a 256 -c final_custody_export.zip.sha256
unzip -t final_custody_export.zip
python3 /PATH/TO/release_candidate_v7_risk/verify_final_export.py final_custody_export.zip
```

Reviewer independently verifies the production verification result and updates external custody/register. Do not represent successful hash checking as an independent scientific recomputation. Preserve failed runs and seek review; no automatic retry.
