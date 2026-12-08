"""Verify revised ZIP, every transported byte, original source tree and notebook syntax.

No extraction into a repository, installation, model deserialization, training or
evaluation occurs. Safe to run after downloading the revised transport.
"""
from __future__ import annotations

import argparse
import ast
import base64
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import stat
import tarfile
import zipfile

EXPECTED_COMMIT = "614ff78e25af65502bb20b995b003dcca922b75c"
EXPECTED_TREE = "e5517d9bba83479174f7921e6cc84044a4e6d43f"
EXPECTED_ARCHIVE = "1e1f00f15939fc6f738a1a43d3d0404631f3fdc47a38ed4dce7cc977e00e90dd"
EXPECTED_LOCK = "6864913e08a80c69a6c8aae333bc7cfeb24e8e3264628d56f6346b827eb4b19d"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def canonical(name, directory=False):
    name = name[:-1] if directory and name.endswith("/") else name
    p = PurePosixPath(name)
    if not name or p.is_absolute() or ".." in p.parts or "\\" in name or "\x00" in name or str(p) != name:
        raise ValueError("Unsafe/noncanonical member name")
    return name


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify(bundle, checksums):
    metadata = json.loads(Path(checksums).read_text())
    require(Path(bundle).name == metadata["bundle"] and Path(bundle).stat().st_size == metadata["bytes"], "Bundle name/size differs")
    require(sha(bundle) == metadata["sha256"], "Bundle SHA256 differs")
    expected = metadata["member_sha256"]
    decoded_checks = []
    with zipfile.ZipFile(bundle) as z:
        seen = set()
        for member in z.infolist():
            name = canonical(member.filename)
            mode = stat.S_IFMT(member.external_attr >> 16)
            require(name not in seen and not member.is_dir() and not member.flag_bits & 1 and mode in (0, stat.S_IFREG), "Unsafe ZIP member")
            seen.add(name)
        require(seen == set(expected) and len(seen) == metadata["members"], "ZIP membership differs")
        raw_manifest = z.read("transport_manifest.json")
        require(hashlib.sha256(raw_manifest).hexdigest() == metadata["transport_manifest_sha256"], "Transport manifest differs")
        manifest = json.loads(raw_manifest)
        require(manifest["approved_commit"] == EXPECTED_COMMIT and manifest["approved_tree"] == EXPECTED_TREE, "Approved source binding differs")
        require(manifest["lock_sha256"] == EXPECTED_LOCK and manifest["source_archive_sha256"] == EXPECTED_ARCHIVE, "Locked source/requirements differ")
        payload_by_name = {x["encoded_filename"]: x for x in manifest["payloads"]}
        require(len(payload_by_name) == 49, "Expected 1 immutable source and 48 wheels")
        source_bytes = None
        for name, expected_hash in expected.items():
            require(re.fullmatch(r"[0-9a-f]{64}", expected_hash) is not None, "Invalid member hash")
            encoded_h = hashlib.sha256()
            decoded_h = hashlib.sha256()
            encoded_bytes = decoded_bytes = 0
            item = payload_by_name.get(name)
            source_capture = io.BytesIO() if item and item["kind"] == "source" else None
            with z.open(name) as f:
                for block in iter(lambda: f.read(4 * 262144), b""):
                    encoded_h.update(block); encoded_bytes += len(block)
                    if item:
                        raw = base64.b64decode(block, validate=True)
                        decoded_h.update(raw); decoded_bytes += len(raw)
                        if source_capture is not None:
                            source_capture.write(raw)
            require(encoded_h.hexdigest() == expected_hash, "ZIP member checksum differs: " + name)
            if item:
                require(encoded_h.hexdigest() == item["encoded_sha256"] and decoded_h.hexdigest() == item["decoded_sha256"]
                        and encoded_bytes == item["encoded_bytes"] and decoded_bytes == item["decoded_bytes"], "Decoded payload differs: " + name)
                decoded_checks.append({"filename": item["decoded_filename"], "bytes": decoded_bytes, "sha256": decoded_h.hexdigest(), "status": "PASS"})
                if source_capture is not None:
                    source_bytes = source_capture.getvalue()
        for name, h in manifest["support_hashes"].items():
            require(expected.get(name) == h, "Support hash mismatch: " + name)
        require(hashlib.sha256(z.read("requirements-kaggle.lock")).hexdigest() == EXPECTED_LOCK, "Validated lock changed")
        snapshot = json.loads(z.read("source_snapshot_manifest.json"))
        require(snapshot["candidate_commit"] == EXPECTED_COMMIT and snapshot["candidate_tree"] == EXPECTED_TREE and snapshot["archive_sha256"] == EXPECTED_ARCHIVE, "Source snapshot differs")
        require(source_bytes is not None and hashlib.sha256(source_bytes).hexdigest() == EXPECTED_ARCHIVE, "Original source archive bytes differ")
        source_files = {}
        with tarfile.open(fileobj=io.BytesIO(source_bytes), mode="r:gz") as tar:
            seen_tar = set()
            for member in tar.getmembers():
                name = canonical(member.name, member.isdir())
                require(name not in seen_tar and (member.isdir() or member.isfile()), "Unsafe source tar member")
                seen_tar.add(name)
                if member.isfile():
                    source_files[name] = hashlib.sha256(tar.extractfile(member).read()).hexdigest()
        require(source_files == snapshot["tracked_file_hashes"] and len(source_files) == 62, "Full root source asset hashes differ")
        wheels = json.loads(z.read("wheelhouse_manifest.json"))["wheels"]
        actual_wheels = {x["filename"]: x["sha256"] for x in decoded_checks if x["filename"].endswith(".whl")}
        require(actual_wheels == {x["filename"]: x["sha256"] for x in wheels.values()}, "Decoded wheel inventory differs")
        nb = json.loads(z.read("M5_Kaggle_Preparation_Revised.ipynb"))
        code = ["".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in nb["cells"] if c["cell_type"] == "code"]
        require(len(code) == 14 and all(c.get("execution_count") is None and not c.get("outputs") for c in nb["cells"]), "Notebook must remain an unexecuted preparation")
        for i, source in enumerate(code):
            compile(source, f"M5 revised code cell {i+1}", "exec")
        require("m5.step('official_plan', m5.official_plan)" in code[9] and "m5.step('resources', m5.collect_resources)" in code[12], "Official plan/resource cell identities differ")
        require(nb["metadata"]["m5"]["transport_manifest_sha256"] == metadata["transport_manifest_sha256"] and not nb["metadata"]["m5"]["official_commands_executed"], "Notebook identity differs")
        for name in ["m5_portable.py", "m5_native_preflight.py", "build_m5_bundle.py", "verify_revised_bundle.py"]:
            ast.parse(z.read(name), filename=name)
    return {"status": "PASS", "scope": "LOCAL_TRANSPORT_AND_SYNTAX_VERIFICATION_ONLY", "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "bundle": str(Path(bundle).resolve()), "bundle_sha256": metadata["sha256"], "bundle_bytes": metadata["bytes"], "members_verified": len(expected),
        "decoded_payloads_verified": len(decoded_checks), "decoded_payloads": decoded_checks, "tracked_source_files_verified": len(source_files),
        "source_commit": EXPECTED_COMMIT, "source_tree": EXPECTED_TREE, "source_archive_sha256": EXPECTED_ARCHIVE,
        "lock_sha256": EXPECTED_LOCK, "notebook_code_cells": len(code), "clean_kaggle_replay_established": False,
        "official_training_or_heldout_scoring_performed": False}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--checksums", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = verify(args.bundle, args.checksums)
    if args.output:
        with args.output.open("x") as f:
            json.dump(result, f, indent=2)
            f.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k != "decoded_payloads"}, indent=2))
