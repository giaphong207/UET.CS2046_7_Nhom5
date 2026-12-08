"""Build a separate M5 transport from the independently audited export.

The original source archive, lock and wheel bytes are retained exactly. No Git
mutation, dependency resolution, research fit or official execution occurs.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
from pathlib import Path
import shutil
import textwrap
import zipfile

COMMIT = "614ff78e25af65502bb20b995b003dcca922b75c"
TREE = "e5517d9bba83479174f7921e6cc84044a4e6d43f"
LOCK_SHA = "6864913e08a80c69a6c8aae333bc7cfeb24e8e3264628d56f6346b827eb4b19d"
SOURCE_SHA = "1e1f00f15939fc6f738a1a43d3d0404631f3fdc47a38ed4dce7cc977e00e90dd"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def json_bytes(value):
    return (json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode()


def notebook(manifest, manifest_sha):
    cells = []
    def markdown(source):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": textwrap.dedent(source).strip() + "\n"})
    def code(source):
        cells.append({"cell_type": "code", "metadata": {}, "source": textwrap.dedent(source).strip() + "\n", "execution_count": None, "outputs": []})

    markdown(f"""
        # M5 revised clean-session preparation

        **PREPARATION ONLY. Scientific authorization remains PENDING.**
        Approved root commit: `{COMMIT}`; tree: `{TREE}`. This revision preserves
        the exact source archive and the 48-wheel Linux x86_64 / Python **3.13.18**
        lock validated in the earlier Kaggle run. It uses Base64 text for source
        and wheel transport, two `--without-pip` venvs, a verified pip **26.3**
        bootstrap, offline hashed installation, and `MPLBACKEND=Agg`.

        Verify the revised ZIP/checksums before attachment. Attach the ZIP as a
        private Kaggle input and attach the original BRFSS binary CSV separately.
        Select CPU and enable Internet for the read-only Git ref check. All package
        installation is offline. Import this notebook unchanged and run code cells
        1–14 in order. A different Python profile requires separate review; this
        notebook does not re-resolve or relax the validated lock.

        Enter **actual values for this new session** in `KAGGLE_CONTEXT`. A prior
        saved version or local RUN_ID cannot identify this session. Null identity
        and quota fields retain the existing failed checks. Resource evidence is
        recorded in cell 13; host resources do not establish service quotas or
        full-workload capacity. A failure preserves command stderr and creates a
        separate incomplete export when possible; retain the entire failed run.

        Local software checks have not established an actual clean Kaggle replay.
        This notebook cannot execute the official command templates. It calls the
        native gate unchanged, fits only the existing synthetic compatibility
        fixture and regression fixtures, and reads the canonical data only to
        verify input bytes, split membership/order and labels.
    """)
    helper_sha = manifest["support_hashes"]["m5_portable.py"]
    code(f"""
        # 1. Standard-library setup and verified preparation helper discovery.
        from datetime import datetime, timezone
        from pathlib import Path
        import hashlib, importlib.util, json, os, stat, sys, uuid, zipfile
        INPUT_ROOT, WORKING_ROOT = Path('/kaggle/input'), Path('/kaggle/working')
        PREPARATION_INPUT = None  # Optional exact unpacked input directory or ZIP path.
        DATA_OVERRIDE = None      # Optional exact CSV path under /kaggle/input.
        KAGGLE_CONTEXT = {{
            'notebook_version_url': None,
            'session_identifier': None,
            'image_identifier': None,
            'session_time_limit_seconds': None,
            'output_quota_bytes': None,
        }}
        EXPECTED_TRANSPORT_SHA = {manifest_sha!r}
        EXPECTED_HELPER_SHA = {helper_sha!r}
        if not INPUT_ROOT.is_dir() or not WORKING_ROOT.is_dir():
            raise RuntimeError('This notebook requires a clean Kaggle session; no local fallback.')
        RUN_ID = 'm5_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '_' + uuid.uuid4().hex[:12]
        RUN_ROOT = WORKING_ROOT / RUN_ID
        RUN_ROOT.mkdir(exist_ok=False)
        BOOTSTRAP_DIR = RUN_ROOT / 'notebook_bootstrap'
        BOOTSTRAP_DIR.mkdir(exist_ok=False)
        def matches_manifest(path):
            return path.is_file() and not path.is_symlink() and hashlib.sha256(path.read_bytes()).hexdigest() == EXPECTED_TRANSPORT_SHA
        candidates = [Path(PREPARATION_INPUT)] if PREPARATION_INPUT else [p.parent for p in sorted(INPUT_ROOT.rglob('transport_manifest.json')) if matches_manifest(p)]
        if not candidates:
            candidates = sorted(INPUT_ROOT.rglob('m5_kaggle_preparation_revised_bundle.zip'))
        valid = []
        for candidate in candidates:
            candidate = candidate.resolve()
            if INPUT_ROOT.resolve() not in candidate.parents:
                raise RuntimeError('Preparation must be a read-only Kaggle input')
            if candidate.is_dir():
                manifest_raw = (candidate / 'transport_manifest.json').read_bytes()
                helper_raw = (candidate / 'm5_portable.py').read_bytes()
            else:
                with zipfile.ZipFile(candidate) as z:
                    names = z.namelist()
                    if len(names) != len(set(names)):
                        raise RuntimeError('Duplicate ZIP members')
                    manifest_raw, helper_raw = z.read('transport_manifest.json'), z.read('m5_portable.py')
            if hashlib.sha256(manifest_raw).hexdigest() == EXPECTED_TRANSPORT_SHA and hashlib.sha256(helper_raw).hexdigest() == EXPECTED_HELPER_SHA:
                valid.append((candidate, helper_raw))
        if len(valid) != 1:
            raise RuntimeError('Missing, mismatched or ambiguous revised input; set PREPARATION_INPUT explicitly')
        ATTACHMENT, helper_raw = valid[0]
        HELPER_PATH = BOOTSTRAP_DIR / 'm5_portable.py'
        with HELPER_PATH.open('xb') as f:
            f.write(helper_raw)
        spec = importlib.util.spec_from_file_location('verified_m5_portable', HELPER_PATH)
        portable = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(portable)
        m5 = portable.Session(RUN_ROOT, INPUT_ROOT, ATTACHMENT, EXPECTED_TRANSPORT_SHA, KAGGLE_CONTEXT, DATA_OVERRIDE)
        print('New immutable run directory:', RUN_ROOT)
    """)
    stages = [
        (2, "Decode and hash Base64 payloads; verify/extract the complete root", "transport", "prepare_transport"),
        (3, "Read-only live main and exact pinned Hưng ref lookup", "live_refs", "live_refs"),
        (4, "Create resolution venv without ensurepip; bootstrap verified pip 26.3", "resolution_bootstrap", "create_resolution"),
        (5, "Install the audited hashed profile offline; install root [dev,explain] and verify", "resolution_replay", "install_resolution"),
        (6, "Create a separate frozen venv; bootstrap and replay all hashes offline", "frozen_replay", "replay_frozen"),
        (7, "Actual imports/metadata/Agg rendering, root source and unchanged native gate", "environment_source_gate", "diagnostics_and_gate"),
        (8, "Discover/validate original CSV and exact shared split via both verifiers", "dataset_split", "verify_dataset"),
        (9, "Existing 104-row synthetic compatibility fixture and 295 root regressions", "synthetic_regression", "compatibility_and_regression"),
        (10, "Prepare immutable paired paths and PRINT official commands only", "official_plan", "official_plan"),
        (11, "Preserve base/isolated sitecustomize diagnostics; never install wrapt", "startup_diagnostics", "startup_diagnostics"),
        (12, "Verify final source/data/gate/lock/wheel/package continuity", "final_integrity", "final_integrity"),
        (13, "Capture host resources, affinity, readable cgroups and filesystem separately", "resources", "collect_resources"),
        (14, "Evaluate all preflight checks; export and verify every immutable member", "final_export", "export"),
    ]
    for n, description, label, method in stages:
        if n == 9:
            markdown("Compatibility fits only 96 constructed training rows; 8 constructed rows are reserved for toy explanations. Reduced synthetic SHAP budgets do not change official 500/100 budgets. This cell is a software compatibility check; it is not a full-data benchmark.")
        if n == 10:
            markdown("The printed A4 template trains **and scores the held-out test after locking selection**. It therefore needs both training and held-out authorization before invocation. A5 also requires held-out authorization. The current PENDING native gate refuses either official command. Do not patch it, add smoke/demo/quick flags, run lower-level fitting APIs, or alter locked science. A genuinely approved source revision must be reviewed, rebound and revalidated separately.")
        code(f"# {n}. {description}.\nm5.step({label!r}, m5.{method})")
    markdown("""
        Download the new run's ZIP, `artifact_inventory.json`, `export_checksum.json`
        and `M5_KAGGLE_READINESS.json` from the printed unique export directory.
        Preserve the saved notebook/version and console logs separately. Reverify
        ZIP/member hashes after download. All five runtime context fields must be
        backed by actual session evidence. Complete independent version-to-run
        association and resource/capacity review before scientific release review.
        Do not present this export as an official experiment or result bundle.
    """)
    for i, cell in enumerate(cells):
        cell["id"] = f"m5-revised-{i:02d}"
    return {"nbformat": 4, "nbformat_minor": 5, "metadata": {
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"}, "m5": {"scope": "PREPARATION_ONLY", "approved_commit": COMMIT,
        "transport_manifest_sha256": manifest_sha, "clean_kaggle_replay_established": False, "official_commands_executed": False}}, "cells": cells}


def zip_info(name):
    info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
    info.compress_type = zipfile.ZIP_DEFLATED
    info.create_system = 3
    info.external_attr = 0o100644 << 16
    return info


def build(audit, output):
    audit, output = Path(audit).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new output directory; builds never overwrite existing artifacts")
    original = audit / "original_export"
    base = json.loads((audit / "artifact_integrity_base.json").read_text())
    if base["status"] != "PASS" or base["source_commit"] != COMMIT or base["source_tree"] != TREE:
        raise ValueError("Approved byte audit binding missing")
    source_manifest = json.loads((original / "preparation/source_snapshot_manifest.json").read_text())
    wheel_manifest = json.loads((original / "environment/wheelhouse_manifest.json").read_text())
    if source_manifest["archive_sha256"] != SOURCE_SHA or digest(original / "environment/requirements-kaggle.lock") != LOCK_SHA:
        raise ValueError("Immutable source/lock differs")
    output.mkdir(exist_ok=False)
    local = Path(__file__).resolve().parent
    support_map = {name: local / name for name in ["m5_portable.py", "build_m5_bundle.py", "verify_revised_bundle.py"]}
    support_map["m5_native_preflight.py"] = original / "preparation/m5_preflight.py"
    for name in ["source_snapshot_manifest.json", "requirements-kaggle-core.constraints.txt", "requirements-kaggle-tools.constraints.txt"]:
        support_map[name] = original / "preparation" / name
    for name in ["requirements-kaggle.lock", "requirements-resolved.txt", "wheelhouse_manifest.json"]:
        support_map[name] = original / "environment" / name
    for name, src in support_map.items():
        if original in src.parents and digest(src) != base["extracted_artifact_sha256"][str(src.relative_to(original))]:
            raise ValueError("Audited input changed: " + name)
        with src.open("rb") as source, (output / name).open("xb") as target:
            shutil.copyfileobj(source, target)
    support_hashes = {name: digest(output / name) for name in support_map}
    source_archive = original / "preparation" / source_manifest["archive_filename"]
    payload_inputs = [("source", source_archive, SOURCE_SHA)] + [("wheel", original / "environment/wheelhouse" / item["filename"], item["sha256"])
        for item in wheel_manifest["wheels"].values()]
    payloads = []
    for kind, path, expected_sha in payload_inputs:
        encoded_h, raw_h = hashlib.sha256(), hashlib.sha256()
        encoded_bytes = decoded_bytes = 0
        with path.open("rb") as f:
            for block in iter(lambda: f.read(3 * 262144), b""):
                raw_h.update(block); decoded_bytes += len(block)
                encoded = base64.b64encode(block)
                encoded_h.update(encoded); encoded_bytes += len(encoded)
        if raw_h.hexdigest() != expected_sha:
            raise ValueError("Audited payload changed: " + path.name)
        payloads.append({"kind": kind, "encoded_filename": "payloads/" + path.name + ".base64.txt", "encoded_sha256": encoded_h.hexdigest(),
                         "encoded_bytes": encoded_bytes, "decoded_filename": path.name, "decoded_sha256": raw_h.hexdigest(), "decoded_bytes": decoded_bytes})
    manifest = {"schema": "M5_VERIFIED_BASE64_TRANSPORT_V2", "scope": "PREPARATION_ONLY", "approved_commit": COMMIT, "approved_tree": TREE,
        "original_run_id": base["run_id"], "original_export_sha256": base["original_zip_sha256"], "source_archive_sha256": SOURCE_SHA,
        "source_manifest_sha256": base["source_manifest_sha256"], "lock_sha256": LOCK_SHA,
        "wheelhouse_manifest_sha256": digest(original / "environment/wheelhouse_manifest.json"),
        "profile": {"python_version": "3.13.18", "system": "Linux", "architecture": "x86_64", "observed_glibc": "2.39", "wheel_minimum_glibc": "2.28"},
        "support_hashes": support_hashes, "payloads": payloads, "scientific_release_status": "PENDING",
        "original_source_gate_unchanged": True, "official_a4_or_a5_executed": False}
    manifest_raw = json_bytes(manifest)
    (output / "transport_manifest.json").write_bytes(manifest_raw)
    manifest_sha = hashlib.sha256(manifest_raw).hexdigest()
    notebook_raw = json_bytes(notebook(manifest, manifest_sha))
    notebook_path = output / "M5_Kaggle_Preparation_Revised.ipynb"
    notebook_path.write_bytes(notebook_raw)
    members = dict(support_hashes, **{"transport_manifest.json": manifest_sha,
        "M5_Kaggle_Preparation_Revised.ipynb": hashlib.sha256(notebook_raw).hexdigest()})
    bundle = output / "m5_kaggle_preparation_revised_bundle.zip"
    with zipfile.ZipFile(bundle, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=3, allowZip64=True) as z:
        for name in sorted(members):
            z.writestr(zip_info(name), (output / name).read_bytes(), compresslevel=3)
        for item, (_, source, _) in zip(payloads, payload_inputs):
            with source.open("rb") as f, z.open(zip_info(item["encoded_filename"]), "w", force_zip64=True) as destination:
                for block in iter(lambda: f.read(3 * 262144), b""):
                    destination.write(base64.b64encode(block))
            members[item["encoded_filename"]] = item["encoded_sha256"]
    checksum = {"schema": "M5_REVISED_TRANSPORT_CHECKSUMS_V2", "bundle": bundle.name, "sha256": digest(bundle), "bytes": bundle.stat().st_size,
        "transport_manifest_sha256": manifest_sha, "member_sha256": members, "members": len(members),
        "source_archive_sha256": SOURCE_SHA, "lock_sha256": LOCK_SHA, "clean_kaggle_replay_established": False, "official_execution_performed": False}
    (output / "preparation_artifact_checksums.json").write_bytes(json_bytes(checksum))
    print(json.dumps({k: v for k, v in checksum.items() if k != "member_sha256"}, indent=2))
    return checksum


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.audit_root, args.output)
