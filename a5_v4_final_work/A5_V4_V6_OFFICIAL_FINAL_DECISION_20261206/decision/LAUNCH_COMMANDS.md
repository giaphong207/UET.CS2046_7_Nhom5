# Required provider check and controlled launch — do not run FINAL yet

Before making the real register reservation, use authenticated provider UI to capture private notebook ID/version, actual interactive session identity, CPU/internet-off status and account-specific duration/output/working-space limits; confirm parent cgroup visibility and any smaller parent/account quota. Authenticate these facts for the **exact session** in which cells 1–7 will execute. Use Kaggle's provider documentation `https://www.kaggle.com/docs/notebooks` for stated limits; do not infer that a historical session's limit applies to a future one. In that same session's terminal or separately controlled external process (not an extra notebook code cell), capture actual runtime mounts and hashes; adjust only if Kaggle reports a different mount:

```bash
cat /proc/self/cgroup
cat /sys/fs/cgroup/memory.max
cat /sys/fs/cgroup/memory.high
cat /sys/fs/cgroup/memory.peak
df -B1 /kaggle/working
sha256sum /kaggle/input/datasets/humanormalife/a5-v4-v6-runtime/a5_final_runtime_v6.json /kaggle/input/datasets/humanormalife/a5-v4-v6-runtime/authorization.json /kaggle/input/datasets/humanormalife/a5-v4-v6-runtime/register.json /kaggle/input/datasets/humanormalife/a5-v4-v6-runtime/reviewed_qa_evidence.zip /kaggle/input/datasets/humanormalife/a5-v4-v6-runtime/reviewed_capacity_evidence.json
```

Retain authenticated screenshots/provider records, recorded UTC and actual session/version, plus terminal output; `/proc/self/cgroup` and root max alone cannot prove parent visibility or provider session time/output quotas. Reviewer compares actual bytes against privately approved five files and external register, and records clearance before cell 8. Do not enter extra notebook code cells, which would disturb the history guard.

**Only after reviewer** authenticates all decisions, accepts the manual/version amendment, confirms applicable provider limits, independently justifies four conservative upper estimates with 20% reserve, updates `runtime/reviewed_capacity_evidence.json` and its exact hash in `runtime/authorization.json`, provides authentic APPROVED authorization, confirms the actual attempt history, makes a real external reservation and records TEST_STARTED at the truly authorized protected-attempt start, fill the real `runtime/register.json` and change runtime mode from SUBJECT_ONLY to AUTHORIZED_FINAL. `prior_attempts` must reflect the external register. No filled values here are authorizations. Obtain independently verified custody and sole-operator control. Reviewer must sign/review exact runtime content before upload.

From `~/Projects/UET.CS2046_7_Nhom5/a5_v4_final_work`, after all those conditions, issue exactly one dataset update and one no-run offline notebook save:

```bash
shasum -a 256 v6_official_final_decision/runtime/reviewed_qa_evidence.zip v6_official_final_decision/runtime/reviewed_capacity_evidence.json
kaggle datasets version -p v6_official_final_decision/runtime -m 'Reviewed exact-subject single attempt' -r skip
kaggle kernels push -p v6_final_blocker_resolution/offline_kernel --no-run
```

Capture and independently verify actual resulting dataset version, the five uploaded content hashes, notebook version, privacy, CPU and internet=false. `--no-run` saves, it does not prove a later session executes that snapshot. If Kaggle cannot show the session/version/mount linkage before cell 8, stop. The v6 configured subject notebook-version string remains a legacy reference only under a genuine accepted manual amendment; it is not an actual-version attestation. Do not substitute a new ID as if it were the already approved subject.

## One authorized interactive launch, only after reviewer approval

1. Start a single private CPU session, offline, with the reviewed source, M5, M0, canonical and runtime dataset snapshots. Reviewer verifies provider/session linkage and sole operator.
2. Run original code cell 1: session/bootstrap discovery. Run cell 2: M5 transport. Run cells 3, 4 and 5: resolution bootstrap/install and frozen replay. Run cell 6: environment/source/native gate. Run cell 7: verify/extract v6 source. Never run extra code cells.
3. Pause before cell 8. Independent reviewer checks actual provider session/version, current mounted runtime version and all five SHA256 values, source identities, private CPU/offline state, capacity headroom, external reservation/TEST_STARTED chronology, prior-attempt policy and custody; records real clearance bound to subject/attempt. If any cannot be established, preserve evidence and stop.
4. Only after that clearance may the operator run original cell 8 once. Its existing checks recompute subject and validate exact approval, evidence hashes, 20% capacity pairs and register before model/held-out access. Preserve outputs and failures. No automatic retry; reviewer updates external register/custody. This file is a procedure, not permission to execute FINAL.
