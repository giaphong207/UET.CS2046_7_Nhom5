# LIME v2 synthetic M5 smoke — ready to run, result pending

Use a fresh private Kaggle CPU notebook with accelerator off, no canonical CSV, registry, M0 dataset, benchmark runtime dataset, real held-out observations or real labels attached. The tests generate their own small synthetic labels and fit small synthetic-only classifiers/selectors to exercise the guard; they do not load or retrain original models. Running the smoke does not authorize or rerun either completed benchmark or FINAL.

## Inputs and exact identities

1. Attach existing M5 preparation `humanormalife/uet-diabetes-v3-m5-revised` mounted under `/kaggle/input/datasets/humanormalife/uet-diabetes-v3-m5-revised/`, containing the audited preparation payload and `transport_manifest.json`, or attach `m5_kaggle_preparation_revised_bundle.zip` from `../m5_final_audit_20261125T063753Z/revised/package_final/` (SHA256 `b0073a91de0f841b43679aedcf98d0c8b7ce097eb855b594f756536789f90ada`). The notebook accepts exactly one matching preparation; the pinned transport manifest hash is `83be7208f2f45e8066d11eeb9880873d39c2b404a57dba0c229412932c87e6c1`. Dataset mounts are provider-controlled; check actual paths.
2. Attach the existing private source dataset observed in the completed run as `humanormalife/lime-capacity-v2`, or create a private dataset with the same source file under a distinct chosen slug if unavailable. Required exact filename `A5_V4_LIME_Capacity_v2_Source.zip.base64.txt`, from `lime_validation_capacity_v2/`; Base64 file SHA256 `c551568b804334bc03372947d4b327f9da5e91c17052ff768ce18fc4fe931fe9`, decoded ZIP SHA256 `099fcfc4d3300bebe083a3021572d070a7525eaeca4982564566f81ac1964cb2`, source manifest SHA256 `1246a5e9bfee6223b8af49523b2db568422efec4787bea84e7b349f676fb58bd`. The notebook searches by filename and rejects multiple matches; exact slug is not hardcoded in smoke. Attach only one copy.
3. Import `lime_validation_capacity_v2/A5_V4_LIME_Capacity_v2_Synthetic_Smoke_Kaggle.ipynb`, SHA256 `7225506e7dee281a9a1a5eee6c66058cff4f822bcfd7af480333a9491e137ad3`. The package inventory and notebook cell compilation were verified locally. This smoke notebook extracts all ZIP members including the manifest, so the separate real-benchmark notebook extraction defect does not apply and no smoke-notebook correction is needed. The smoke has not yet been executed on M5.

## Configure and execute

Use a clean session. In the notebook setup cell leave `DATA_OVERRIDE`, `M0_INPUT`, and `DATA_PATH` as `None`. Leave `PREPARATION_INPUT=None` when there is exactly one matching M5 attachment; if discovery is ambiguous, set it to the exact read-only unpacked directory or ZIP path under `/kaggle/input`. Set provider context values only when genuinely known; otherwise leave null. Run cells in order. They verify/extract the M5 transport, rebuild the audited frozen environment, run environment/source/native gates, verify and extract the pinned LIME ZIP including its manifest, and invoke `unittest discover` on the two packaged test modules. No runtime or approval JSON is needed. Single-thread BLAS/OMP/MKL is set for tests.

Expected: six tests, including real LIME initialization and explanation, reproduction of v1 conflict, state preservation/restoration, XGBoost and `ExactTopKSelectFromModel`/`FoldAwareXGB` synthetic guard checks; exit code 0 with `OK` and `Synthetic regression passed; independent review still required.` `source_manifest.json` must exist under `RUN_ROOT/synthetic_lime_v2/`. An import error, missing test, skipped test, nonzero command, unexpected attachment or failed M5 gate is a failure; preserve evidence and investigate. The readiness tests here mocked the test subprocess and do not constitute this smoke result.

## Export evidence

The notebook prints `/kaggle/working/m5_<timestamp>_<id>` as `RUN_ROOT`. Retain the full private run directory until custody is settled. Save/download the executed notebook with outputs and provider run/version/session/image identifiers where available. Include `RUN_ROOT/synthetic_lime_v2_smoke.log`, `evidence/`, `environment/`, `notebook_bootstrap/`, the verified extracted `synthetic_lime_v2/` source/tests and the exact attached source Base64. Preserve the frozen-environment metadata and command logs; record unknown provider identifiers as unknown. Do not publish any evidence or add fitted models or real data.

After the test cell finishes (success or failure), add and execute this export cell; for an earlier bootstrap failure first inspect the variables and retain any partial run directory. The ZIP excludes reproducible venvs and wheelhouses, so retain the full run separately until an auditor accepts the export:

```python
from pathlib import Path
import hashlib, json, zipfile
run = Path(RUN_ROOT)
folders = ['evidence', 'environment', 'notebook_bootstrap', 'synthetic_lime_v2']
paths = [p for name in folders if (run/name).exists() for p in (run/name).rglob('*')
         if p.is_file() and not p.is_symlink() and 'wheelhouse' not in p.parts and '__pycache__' not in p.parts]
log = run/'synthetic_lime_v2_smoke.log'
if log.is_file(): paths.append(log)
source_input = candidates[0]
items = {p.relative_to(run).as_posix(): p.read_bytes() for p in paths}
items['input/A5_V4_LIME_Capacity_v2_Source.zip.base64.txt'] = source_input.read_bytes()
items['export_metadata.json'] = (json.dumps({'run_id':run.name,'scope':'SYNTHETIC_ONLY',
    'test_returncode':r.returncode,'note':'Notebook and provider identity retained separately'},indent=2)+'\n').encode()
assert len(items) == len(paths) + 2
inventory = ''.join(hashlib.sha256(b).hexdigest()+'  '+n+'\n' for n,b in sorted(items.items())).encode()
items['SHA256SUMS'] = inventory
out = Path('/kaggle/working')/(run.name+'_SYNTHETIC_SMOKE_EVIDENCE.zip')
if out.exists(): raise FileExistsError(out)
with zipfile.ZipFile(out,'x',zipfile.ZIP_DEFLATED) as z:
    for name, content in sorted(items.items()): z.writestr(name,content)
digest=hashlib.sha256(out.read_bytes()).hexdigest()
out.with_name(out.name+'.sha256').write_text(digest+'  '+out.name+'\n')
print('Private export:',out,'SHA256:',digest)
```

Download the export, sidecar and executed notebook privately. Independently verify ZIP CRC, safe/unique members, every internal SHA256SUMS entry, test log counts and no skips, exact source/environment identity and no extra inputs. Record any observed nonzero status as failure. Results are PENDING until that inspection; do not claim a clean unattended run without provider evidence.

After private download, from `a5_v4_final_work` run:

```
python3 release_candidate_v3/smoke_deployment/verify_smoke_export.py /absolute/path/to/m5_<run>_SYNTHETIC_SMOKE_EVIDENCE.zip
```

The sidecar must be alongside the ZIP with `.sha256` appended. A successful structural verification is not an authenticated provider attestation; review the M5 replay evidence and executed notebook separately. Do not claim PASS until an actual run and review.
