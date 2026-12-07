# Candidate v7 controlled FINAL

The five files in this directory are preauthorization drafts. `authorization.json` remains PENDING, `register.json` remains PENDING and the config remains SUBJECT_ONLY. Do not upload these as an approved runtime. In the validator schema `verified_limit` is a required field name; its prefilled values are general documented/operator-reported limits, not proof of the actual session's ceilings. All upper estimates remain null.

Review the exact subject, `reviewed_qa_evidence.zip` and `reviewed_capacity_evidence.json`. The [reviewer decision draft](reviewer_decision_draft.json) uses the authorization schema and prepopulates proposed technical terms; its status remains PENDING and acceptance fields remain false. Ngan and Hung are operator-reported identities, not authenticated decisions. Ngan must independently record the actual decision, exact evidence hashes, references, approval UTC, custody and access restrictions, and all individual acceptance fields including historical exposure. `verified_limit` is a required validator field name, not proof of this session's ceiling. All upper estimates remain null.

At the genuine approved protected-attempt start, Ngan records RESERVED then TEST_STARTED in the independently controlled external register, with approval <= reservation <= test start. The [register draft](external_register_draft.json) is a transcription template, not a register entry. After the real events, supply a faithful JSON snapshot in its schema, including the actual attempt history and control attestations. Never fill in an event before it occurs. Retain authenticated records under their stated custody; remove `draft_context` from finalized records if desired.

From the candidate directory, run the wrapper and select the authenticated decision JSON and actual register snapshot when prompted (or supply `--decision /path/to/decision.json --register /path/to/register.json`):

```bash
python3 final_authorization_preparation/finalize_and_prepare.py
```

The wrapper compares the records with locally established technical values, invokes the unchanged governance validator and the existing `prepare_final.py`, and asks you to confirm independent authentication and faithful transcription. Its checks do not authenticate records or prevent concurrency. It creates `ready_runtime` only after all gates pass. It prints five hashes for independent retention. The sixth file is dataset metadata.

Only after the wrapper succeeds, verify the Kaggle account and existing runtime dataset privacy, then upload:

```bash
kaggle datasets version -p final_authorization_preparation/ready_runtime -m 'Independently authorized successor attempt' -r skip
```

Verify the resulting dataset version and privacy. The source, reviewer decision and external register retain separate custody.

Attach the exact resulting runtime dataset version and all other approved input versions to the exact notebook version. Confirm private CPU, internet OFF, and a clean session. Execute original cells 1–7; pause. The independent reviewer must attest the actual session identity and notebook version/cells, attached source and all five mounted runtime file hashes against the script's output, private/offline settings, exclusive operator control, and actual applicable resources. Obtain genuine reviewer clearance, then execute original cell 8 exactly once. Do not use Save & Run All: it would bypass the pause. On failure preserve all partial outputs and logs; no automatic retry.

Download `production_attempt` including the archive, checksum, independent verification result, capacity decision, subject, register snapshot, resource observations and logs. From the downloaded `production_attempt` directory:

```bash
LC_ALL=C shasum -a 256 -c final_custody_export.zip.sha256
unzip -t final_custody_export.zip
python3 ~/Projects/UET.CS2046_7_Nhom5/a5_v4_final_work/release_candidate_v7_risk/verify_final_export.py final_custody_export.zip
```

Reviewer independently reviews the production verification and records completion and custody in the external register. Archive integrity is not an independent scientific recomputation.
