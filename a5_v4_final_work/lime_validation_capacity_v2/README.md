# LIME capacity v2 — review and smoke test pending

This package fixes the v1 implementation defect. It does not authorize a benchmark or FINAL. The capacity protocol is byte-identical to v1; independent acceptance of the new implementation manifest is mandatory. Each worker is single-process/single-threaded for guard purposes: the guard temporarily patches class methods and is not a security sandbox. Do not run concurrent guarded operations in the same Python process.

## Deploy synthetic smoke test first

1. Create a private Kaggle dataset `humanormalife/uet-diabetes-a5-v4-lime-capacity-v2` containing `A5_V4_LIME_Capacity_v2_Source.zip.base64.txt` from this directory. Verify its decoded SHA256 against `SHA256SUMS` and the value embedded in the notebook. These slugs are proposed, not created.
2. Attach that dataset and the existing M5 audited preparation dataset `humanormalife/uet-diabetes-v3-m5-revised` (the verified bundle is `../../m5_final_audit_20261125T063753Z/revised/package_final/m5_kaggle_preparation_revised_bundle.zip`, SHA256 `b0073a91de0f841b43679aedcf98d0c8b7ce097eb855b594f756536789f90ada`). Attach no registry or canonical dataset to the smoke session.
3. Import and run `A5_V4_LIME_Capacity_v2_Synthetic_Smoke_Kaggle.ipynb` in a clean Kaggle session. It replays the audited M5 frozen environment, verifies the exact source and runs real LIME plus XGBoost synthetic tests. Preserve the whole run directory, M5 evidence and `synthetic_lime_v2_smoke.log`. A missing dependency or failed regression is a failure, not a skip. This test is not a real-model benchmark.
4. Independently inspect the correction, test evidence, protocol, exact ZIP, source manifest, notebook, and approval record. The exact manifest digest is in `LIME_CAPACITY_APPROVAL_PENDING.json`; the notebook pins the ZIP. An authenticated reviewer must create a separate `lime_capacity_approval.json` with schema `A5_V4_LIME_CAPACITY_APPROVAL_2`, status `APPROVED`, identical protocol and implementation manifest hashes, both models, scope, real reviewer, UTC timestamp, reference, custody and access restrictions. Do not alter or relabel the pending record as an approval. Structural validation does not authenticate identity.

## Deploy the benchmark only after independent approval

1. Create a separate private runtime dataset `humanormalife/uet-diabetes-a5-v4-lime-capacity-runtime-v2` containing `lime_capacity_runtime.json` and the independently authenticated `lime_capacity_approval.json`. Check paths against actual mounts; do not add a v1 runtime config to the session. Runtime paths reference distinct v2 source and runtime slugs.
2. Attach the v2 source and runtime datasets, the M5 preparation dataset above, existing `humanormalife/uet-diabetes-a5-v4-m0-byte-preserved` containing `A5_V4_M0_Kaggle_Input_Bundle.zip.base64.txt`, and canonical `alexteboul/diabetes-health-indicators-dataset` (CSV SHA256 `19f367e3e3350768f0c144c5d73ee5b355f67a57eaaa86ca7bd8aec594d8b1d0`). No FINAL authorization is implied.
3. Import `A5_V4_LIME_Capacity_v2_Kaggle.ipynb`, record provider session/image/quota context if available, and execute only after authorization. It validates the source ZIP, manifest and v2 approval before recovering the registry. It creates isolated workers for B3 and A3-10 and retains failure evidence. Record any unknown quotas as unknown.
4. Independently verify the output using the reviewed verifier and the trusted source ZIP digest, for example:

```
/kaggle/working/m5_<run>/venv_frozen/bin/python /kaggle/working/m5_<run>/lime_source/lime_verify.py /kaggle/working/m5_<run>/lime_capacity_output --source-sha256 099fcfc4d3300bebe083a3021572d070a7525eaeca4982564566f81ac1964cb2
```

Use the actual frozen venv path printed in the M5 evidence. Retain outputs and logs privately under the approved custody policy. Failed attempts must not be finalized. Eight validation probes per model measure capacity only; they do not establish FINAL capacity. FINAL remains PENDING.

## Local verification

The regression suite uses real LIME and synthetic data. A local macOS run may use the audited pure Python LIME wheel on `PYTHONPATH`; that is not the audited Linux environment. `test_xgboost_guard.py` requires XGBoost. The independent output contract fixture does not claim a real completed output. Check all package files with `python3 -c "import hashlib,pathlib; [(print('OK' if hashlib.sha256(pathlib.Path(n).read_bytes()).hexdigest()==h else 'FAIL', n)) for h,n in (line.split('  ',1) for line in pathlib.Path('SHA256SUMS').read_text().splitlines())]"` from this directory.
