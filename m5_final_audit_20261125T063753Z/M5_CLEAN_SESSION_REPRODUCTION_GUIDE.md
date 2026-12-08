**M5 clean-session procedure — prepared; actual clean Kaggle reproduction has not been established.**

Use [the final revised notebook](revised/package_final/M5_Kaggle_Preparation_Revised.ipynb), [transport ZIP](revised/package_final/m5_kaggle_preparation_revised_bundle.zip) and [checksums](revised/package_final/preparation_artifact_checksums.json). The old `m5_kaggle/` and superseded first revision under `revised/package/` are evidence, not the final distribution. Source commit `614ff78e25af65502bb20b995b003dcca922b75c`, its complete 62-file tree and the original 48-wheel lock remain immutable.

Verify the downloaded distribution locally without installing or running research code:

```bash
python3 -B m5_final_audit_20261125T063753Z/revised/verify_revised_bundle.py \
  --bundle m5_final_audit_20261125T063753Z/revised/package_final/m5_kaggle_preparation_revised_bundle.zip \
  --checksums m5_final_audit_20261125T063753Z/revised/package_final/preparation_artifact_checksums.json
```

This must report PASS for the ZIP hash, all 61 members, all 49 decoded payloads, the original source archive, 62 tracked source assets, exact wheel inventory/lock and 14 empty-output executable cells. It establishes transport and syntax integrity only.

1. Create or restart a **clean Kaggle CPU session**. Preserve the previous run's working directory and downloads. Import the final notebook unchanged; record its saved version and runtime context. Enable Internet for the read-only Git lookup. Package installation itself is offline.
2. Attach the final ZIP as a private input and the original binary dataset separately: https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset. Kaggle may unpack the ZIP; its nested source and wheels are Base64 text, so their immutable compressed bytes are restored by the notebook.
3. Confirm Python **3.13.18**, Linux x86_64 and compatible manylinux support. A different Python profile stops preparation and requires separately reviewed dependency evidence. Do not edit the lock or install ad hoc packages.
4. In cell 1, enter actual context values for this new session. `PREPARATION_INPUT` and `DATA_OVERRIDE` are optional exact input paths. The five `KAGGLE_CONTEXT` fields require a real saved-version URL, session identity, image identity, time allowance in seconds and output allowance in bytes. Record their evidence sources separately. Do not reuse the prior RUN_ID/version or substitute host/container identifiers. Null fields remain failed checks.
5. Run code cells **1–14 in order**. No manual archive, pip or backend patch is expected. Cell 10 prints official commands; it never executes them. The native scientific gate is called unchanged and remains PENDING.
6. Download the unique export directory's ZIP, `artifact_inventory.json`, `export_checksum.json` and `M5_KAGGLE_READINESS.json`. The ZIP also contains the consolidated `runtime_manifest.json`, resource evidence and all indexed command logs. Preserve the actual saved notebook/version, console logs and context-source evidence with the downloads.
7. Reverify the downloaded export and independently associate its run ID, source and environment hashes with the saved notebook execution. Review capacity and metadata. A clean technical run with null metadata remains BLOCKED; it must not be presented as READY FOR OFFICIAL RELEASE REVIEW.

| Code cell | Expected evidence |
|---|---|
| 1–2 | `evidence/setup.json`, `resources_setup.json`, `transport_verification.json`; source/wheel decode hashes; complete root |
| 3 | `live_source.001.json` and lookup command log; successful main lookup and exact pinned Hưng match |
| 4–6 | Two `--without-pip` creation/bootstrap logs; pip 26.3; hashed offline installations; inventories, freezes and pip-inspect data; `environment_replay.json` |
| 7 | `dependency_import_diagnostic.json`; actual imports and Agg canvas; numbered native source/environment/gate reports; compile log |
| 8 | Discovery hashes; numbered native dataset report; canonical CLI verification of bytes, original membership/order, full coverage and zero overlap |
| 9 | `SYNTHETIC_ONLY_compatibility_*`; 96 synthetic fit rows, 8 synthetic explanation rows, SHAP 4/8 and LIME 1,000; regression XML with 295/0/0/0 |
| 10 | Numbered native plan, absent official stage directories, printed A4/A5 arrays and `official_runtime_environment.json` |
| 11–12 | Base/isolated startup diagnostics, retained warnings/tracebacks, final source and package inventory, drift verification |
| 13 | `evidence/M5_CELL13_RESOURCE_EVIDENCE.001.json`; host/affinity/cgroup/filesystem data and raw nullable ID observations |
| 14 | Verified immutable export; `runtime_manifest.json`; source/dataset/lock IDs, actual versions, evidence paths, checks and blockers |

Critical expected identities remain CSV SHA `19f367e3e3350768f0c144c5d73ee5b355f67a57eaaa86ca7bd8aec594d8b1d0`, split SHA `26f95eee418ae5510ce7e2f27369f02cf3385104dadb0b327715ef924c11bae3` and lock SHA `6864913e08a80c69a6c8aae333bc7cfeb24e8e3264628d56f6346b827eb4b19d`. Counts must be 177,576 / 38,052 / 38,052. A successful new replay must preserve all 48 dependency versions plus root version 0.3.0. Scientific release enforcement is a PASS check when the unchanged PENDING gate refuses official execution.

For a downloaded preflight ZIP, this read-only check verifies its external checksum and every indexed member, including the embedded inventory, without extracting or executing anything:

```python
from pathlib import Path
import hashlib, json, zipfile

download_dir = Path('/Users/humanormal/Downloads')  # Select one new run's downloaded files.
checksum = json.loads((download_dir / 'export_checksum.json').read_text())
inventory_path = download_dir / 'artifact_inventory.json'
inventory = json.loads(inventory_path.read_text())
archive_path = download_dir / checksum['archive']
def digest_file(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''): h.update(b)
    return h.hexdigest()
assert digest_file(archive_path) == checksum['sha256']
assert digest_file(inventory_path) == checksum['artifact_inventory_sha256']
expected = dict(inventory['file_hashes'])
with zipfile.ZipFile(archive_path) as z:
    index_members = [n for n in z.namelist() if n.endswith('/artifact_inventory.json')]
    assert len(index_members) == 1
    expected[index_members[0]] = checksum['artifact_inventory_sha256']
    assert len(z.namelist()) == len(set(z.namelist())) == len(expected)
    assert set(z.namelist()) == set(expected)
    for name, wanted in expected.items():
        h = hashlib.sha256()
        with z.open(name) as f:
            for b in iter(lambda: f.read(1024 * 1024), b''): h.update(b)
        assert h.hexdigest() == wanted, name
ready = json.loads((download_dir / 'M5_KAGGLE_READINESS.json').read_text())
assert ready['run_id'] == inventory['run_id']
assert ready['export'] == checksum
assert ready['official_a4_or_a5_executed'] is False
print(ready['status'], ready.get('preflight_blockers'))
```

If a cell fails, keep its exclusive command log, partial venv/source files and incomplete export. Start a new run/session for the corrected preparation; do not overwrite failed artifacts or patch the official gate. The revised helper attempts a separate BLOCKED export after a fatal step. If disk space prevents export, retain the full working directory and its recorded failure.

The supplied historical saved version is `https://www.kaggle.com/code/humanormalife/uet-diabetes?scriptVersionId=373826547`. Anonymous retrieval returned 404, followed by DNS failures; a private/access-limited version is not thereby proved absent. Its relationship to `m5_20261125T060904805353Z_a50cfefb4a22` remains unverified. The late supplementary JSON corroborates that run namespace but does not bind the version.

Documented Kaggle CLI `kernels pull` supports `owner/slug/vN` (or `/N`, normalized to `vN`) and returns saved code/metadata; `kernels output` supports versioned output retrieval. **N is a per-notebook version label, not global scriptVersionId 373826547.** An unversioned pull/status observes the latest version and cannot establish the supplied version's relationship. Obtain the corresponding version label from the authenticated owner UI, then pull that version into a new empty directory and compare notebook outputs, run ID, archive/lock hashes and export inventory. Current SDK metadata can expose `docker_image` and `machine_shape`; verify that returned settings actually identify the execution being audited. It does not document a guaranteed interactive session UUID or time/output quotas.

If an identifier is genuinely unavailable, retain the failed check and propose a separate human-reviewed contract amendment: bind a provider-confirmed saved version and output inventory, explicitly state session UUID/image provenance unavailable, and retain interpreter/package/build/resource fingerprints plus dated provider/account quota evidence. Neither RUN_ID, the JUnit hostname, kernel ID, a public latest image digest nor a local environment digest is an automatic replacement. This audit does not approve or apply such an alternative.
