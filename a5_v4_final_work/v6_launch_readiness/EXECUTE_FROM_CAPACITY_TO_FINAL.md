# One operator sequence — validation capacity to FINAL

## 1. Run the prepared capacity notebook

From `~/Projects/UET.CS2046_7_Nhom5/a5_v4_final_work`, verify the input bundle and notebook before upload:

```bash
shasum -a 256 v6_launch_readiness/A5_V4_V6_Validation_Capacity_Input_Bundle.zip
shasum -a 256 v6_launch_readiness/A5_V4_V6_Validation_Capacity_Kaggle.ipynb
```

Expected bundle `84925500ef1dd72dead84420da686adfd22981ebfde99a80bd4fdd6ef809bf1e`, notebook `603a988e86445c87242e3927de3f9ba8cbb959db64c632b0b74b92dbbf4eccf6`. Import the `.ipynb` as one new private Kaggle notebook (the ZIP also contains the auditable script and inventory). Set accelerator CPU, internet OFF. Attach exactly the existing four datasets:

- `humanormalife/uet-diabetes-v3-m5-revised`
- `humanormalife/a5-v4-v6-source`
- `humanormalife/uet-diabetes-a5-v4-m0-byte-preserved`
- `alexteboul/diabetes-health-indicators-dataset`

Confirm the latter two have exactly one `A5_V4_M0_Kaggle_Input_Bundle.zip.base64.txt` and `diabetes_binary_health_indicators_BRFSS2015.csv`. Do not attach the FINAL runtime or authorization datasets. Run all eight cells in order, once. It replays the M5 setup and verifies source, loads the frozen registry, verifies data byte hashes and partition disjointness, and parses feature columns only for canonical validation positions. Synthetic labels are used; no real target values or held-out observations are parsed, no model fit occurs and completed bootstrap and XAI benchmarks are not repeated. Hashing the canonical file necessarily reads all bytes. The run measures real-model loading and full validation inference, synthetic-label metrics, output serialization, 34 synthetic plots, non-bootstrap independent metric/inventory checks, synthetic payload/custody export, disk and peak memory. A 304,416,000-byte random payload is a conservative incompressible stand-in, not a bootstrap rerun. It does not execute the entire production verifier or prove worst-case time/memory. Temporary validation predictions and model copies are private and deleted on success; on failure, retain the complete private run folder and restrict access, as temporary copies can remain. No FINAL scores are exported.

Download the printed `m5_<timestamp>_<id>_VALIDATION_CAPACITY_EVIDENCE.zip` and its `.sha256` sidecar. Verify locally (replace the shown paths with the exact downloaded filenames):

```bash
printf 'Paste the full path of the downloaded evidence ZIP: '
IFS= read -r CAPACITY_ZIP
python3 v6_launch_readiness/verify_capacity_export.py "$CAPACITY_ZIP" \
  --sidecar "$CAPACITY_ZIP.sha256" \
  --output v6_launch_readiness/validation_capacity_verified.json
```

Paste the exact ZIP path printed by the notebook. Preserve original evidence ZIP, sidecar, executed notebook with outputs and private session details. Hash/inventory checks support recorded scope but do not authenticate provider identity or establish production capacity.

## 2. Capture provider evidence and complete capacity decision

The export contains `provider_runtime_observations.json`, cgroup current/peak/max and filesystem snapshots, `/proc/self/cgroup`, setup `resources_setup.json` including mount information, Python/platform and session run identity. Capture an authenticated Kaggle session/version record, CPU/internet/private settings, timestamps, account-specific remaining session duration/quota, memory and parent-cgroup/namespace visibility, working-directory free/total and provider output quota from provider UI/documentation. Do not equate the cgroup value with a provider guarantee or assume parent limits are visible. Use `provider_limits_template.json` to record exact evidence references and UNKNOWN where unavailable; Kaggle's public documentation is `https://www.kaggle.com/docs/notebooks`. Record whether working and output limits share space, and idle timeout and infrastructure retry window. No unknown value can satisfy the current four-pair validator.

Reviewer combines the new non-bootstrap stage observations with previous 157.961 s bootstrap, 41.269 s draw write, 135.445 s verifier bootstrap, existing real-model SHAP/LIME benchmarks and setup evidence. Avoid counting the synthetic stand-in draw write/export twice. Establish defensible conservative full-production *upper estimates* with documented uncertainty for all stages, peak memory, simultaneous temporary and final storage and output, then show each estimate <=80% of each applicable verified limit. Observations from one validation session do not alone prove a worst case. Update `runtime/reviewed_capacity_evidence.json` with the complete evidence, exact provider references, estimates and uncertainty. If genuine bounds cannot be defended, FINAL remains blocked; the separate `CAPACITY_RISK_ACCEPTANCE_AMENDMENT_PROPOSED.md` requires a reviewed validator/source change and new subject/QA, and is not an available v6 bypass.

## 3. Obtain one review and stage the single attempt

Use `REVIEWER_DECISION_FORM.md` for all independent decisions, authentic identities, source/protocol, QA, smoke waiver, historical exposure, LIME recovery, manual/version governance, four-SHAP and three F2 contrasts, case selection/fidelity, capacity and exact-subject authorization. Record operator-reported prior agreements only as reports until authenticated. Subject canonical hash remains `12ad7711870e277488246386c15fdda4ba2483a96490bc796d2ca9f1ce96e576` under the proposed legacy-version amendment. That amendment and manual governance require authentic acceptance; before starting, prove Kaggle will allow independent actual provider session/version and mounted runtime verification before final cell 8.

Populate `runtime/authorization.json` using exact subject, final capacity evidence digest (command below), QA digest, actual decisions, identities, UTC, verified provider limits and conservative estimates. No approval field is prefilled. Complete `runtime/register.json` only from the real reviewer-controlled external register, including true prior attempts. At the authentically accepted protected-attempt start, reserve and record TEST_STARTED with real timestamps before model access; the attempt is consumed even if setup fails. Set mode in `runtime/a5_final_runtime_v6.json` to `AUTHORIZED_FINAL` only after these conditions. Prepare one private upload containing the five existing filenames and CLI metadata.

```bash
shasum -a 256 v6_launch_readiness/runtime/reviewed_capacity_evidence.json
shasum -a 256 v6_launch_readiness/runtime/reviewed_qa_evidence.zip
kaggle datasets version -p v6_launch_readiness/runtime -m 'Reviewed exact-subject single attempt' -r skip
kaggle kernels push -p v6_final_blocker_resolution/offline_kernel --no-run
```

Run the two Kaggle write commands only after the reviewer-approved files and genuine register record are complete; confirm dataset owner/private status and CLI options first. Capture actual provider notebook version and runtime dataset snapshot; no-run creates a version but does not establish the identity of a later execution session. One authorized operator runs cells 1–7 in one private CPU/offline interactive session, pauses, and the independent reviewer verifies actual provider session/version, exact code cells, five source references, all five mounted runtime-file hashes, sole-operator/custody and external register before cell 8. Do not add notebook code cells: the history guard requires the eight original code cells. If provider identity or mounted snapshot cannot be authenticated for that session, stop. Only genuine exact-subject authorization and reviewer clearance permit cell 8 once; retain output and independently update custody/register. No FINAL execution has been performed by this preparation.
