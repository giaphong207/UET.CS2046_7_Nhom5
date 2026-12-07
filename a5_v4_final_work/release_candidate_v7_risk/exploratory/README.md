# A5 exploratory execution

Status: **EXPLORATORY_NOT_INDEPENDENTLY_APPROVED**. This is a separate pathway; it provides no independent reviewer authorization and does not alter the Official FINAL gate. It reuses the frozen candidate source, original models and locked analysis, including the existing input-integrity and output-content checks. The M5 offline environment setup is reused, not rerun as a benchmark. No training or benchmark is requested.

Hung authorized this exploratory held-out use in the conversation as the stated team data-access decision maker. The verbatim authorization and its SHA-256 are included in the private permission dataset. His authority is self-attested, not independently verified. The exact message timestamp was not available to the agent; the permission record distinguishes this from its recording time. The dataset contains a permission reference and outputs contain row-level predictions; keep all inputs, logs and outputs private.

The notebook records preparation access before M5 setup and records the start of full-file hashing and held-out parsing before those operations. Preserve `preparation_access_log.jsonl`, the entire `exploratory_attempt` directory and notebook log even on failure. Hashing reads the full canonical file as bytes; the parser subsequently reads held-out observations. Prior team-level held-out exposure is already documented in the protocol. This run is another exposure: results are exploratory and this same set cannot be presented as a fresh untouched team test for future confirmatory claims. Use an independently protected new evaluation set for confirmation.

## Deploy and run

From `release_candidate_v7_risk`, with the authenticated Kaggle CLI and the listed account and existing datasets accessible, after real permission has been recorded:

```bash
python3 verify_release.py
kaggle datasets create -p exploratory/deploy/source
kaggle datasets create -p exploratory/deploy/runtime
kaggle kernels push -p exploratory/deploy/notebook
```

The metadata uses owner `humanormalife`. If the account differs, edit both dataset metadata IDs and notebook metadata ID and sources consistently before creation. For an existing private dataset use `kaggle datasets version -p exploratory/deploy/source -m 'Exploratory runner' -r skip` or `kaggle datasets version -p exploratory/deploy/runtime -m 'Team permission' -r skip`, as appropriate. Create datasets privately and verify their visibility; if CLI defaults cannot guarantee private creation, use the Kaggle UI private upload instead. Do not publish. Existing source, M0, canonical data and M5 dataset snapshots must be attached as specified by notebook metadata. Confirm actual snapshot versions, notebook bytes, private visibility, CPU and internet OFF in the Kaggle UI. The push submits a run; alternatively run all notebook cells once in order in a fresh Kaggle session. The notebook must also be attached in the runner dataset, so the executed cells can be checked against that copy. Resource limits may terminate a run; preserve partial evidence. There is no automatic retry.

The permission gate runs before preparation. The private notebook output contains a uniquely named run directory. Download the **whole** run directory, including `preparation_access_log.jsonl`, `exploratory_attempt.log`, and `exploratory_attempt/`. Successful output includes `exploratory_export.zip`, its checksum, `verification_report.json`, access log, predictions, metrics, 1,000 paired bootstrap draws and eight contrast intervals, SHAP and LIME data and plots. The verification report checks output content against the frozen contract and independently recomputes metrics and intervals from saved predictions; it is not independent reviewer approval or a fresh inference from original data. Verify the downloaded archive:

```bash
cd /PATH/TO/exploratory_attempt
LC_ALL=C shasum -a 256 -c exploratory_export.zip.sha256
unzip -t exploratory_export.zip
```

The code verifies technical inputs before model loading and held-out parsing, checks output identities, metrics, paired bootstrap draws, cases, SHAP additivity and LIME metadata, and refuses incomplete verification. Permission records are assertions by the operator, not a substitute for real team permission.
