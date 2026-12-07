"""Verify and safely extract the revised M5 receipt, without executing ML code.

Inputs are read-only. All outputs use exclusive creation in this closure
directory. No official runner, model pickle, network, Git mutation or package
installation is executed.
"""
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import tarfile
import zipfile

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
DOWNLOADS = Path("/Users/humanormal/Downloads/M5_Revised")
PRIOR = PROJECT / "m5_final_audit_20261125T063753Z"
RUN_ID = "m5_20261125T091211064585Z_6f36eed2d1a9"
COMMIT = "614ff78e25af65502bb20b995b003dcca922b75c"
TREE = "e5517d9bba83479174f7921e6cc84044a4e6d43f"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key: " + key)
            result[key] = value
        return result
    def finite(value):
        raise ValueError("Nonfinite JSON value: " + value)
    return json.loads(Path(path).read_text(), object_pairs_hook=unique, parse_constant=finite)


def save(path, value):
    with Path(path).open("x") as file:
        json.dump(value, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")


def safe_name(name, directory=False):
    value = name[:-1] if directory and name.endswith("/") else name
    path = PurePosixPath(value)
    if not value or path.is_absolute() or ".." in path.parts or "\\" in value or "\0" in value or str(path) != value:
        raise ValueError("Noncanonical or unsafe archive path: " + repr(name))
    return value


def main():
    checks = []
    def check(name, condition, details):
        checks.append({"check": name, "status": "PASS" if condition else "FAIL", "details": details})
        if not condition:
            raise ValueError("Independent artifact check failed: " + name)

    receipt = {name: read(ROOT / "download_metadata" / name) for name in
        ["M5_KAGGLE_READINESS.json", "artifact_inventory.json", "export_checksum.json"]}
    ready, inventory, checksum = [receipt[name] for name in
        ["M5_KAGGLE_READINESS.json", "artifact_inventory.json", "export_checksum.json"]]
    for name in receipt:
        check("receipt_copy_unchanged:" + name,
            (ROOT / "download_metadata" / name).read_bytes() == (DOWNLOADS / name).read_bytes(), sha(DOWNLOADS / name))
    archive_name = safe_name(checksum["archive"])
    check("expected_archive_and_run", archive_name == RUN_ID + "_preflight_export.zip"
        and ready["run_id"] == inventory["run_id"] == RUN_ID, RUN_ID)
    archive = DOWNLOADS / archive_name
    check("archive_size", archive.stat().st_size == checksum["bytes"] == 600845168, archive.stat().st_size)
    archive_sha = sha(archive)
    check("archive_external_SHA256", archive_sha == checksum["sha256"] ==
        "e2614cbddcca9a3d4ff51fed5baa1e2acdbda9b77b3982a36ea6aa6b085040a7", archive_sha)
    inventory_sha = sha(DOWNLOADS / "artifact_inventory.json")
    check("inventory_external_SHA256", inventory_sha == checksum["artifact_inventory_sha256"] ==
        "ad795db39bcd9d9fb75992ca8cbd6ca09a87b947f42fcafeb706977c74a42973", inventory_sha)
    check("readiness_export_agrees_with_receipt", ready["export"] == checksum, checksum)
    extracted = ROOT / "revised_export"
    if extracted.exists():
        raise FileExistsError("Preserve the existing extraction; use a separate audit revision")
    expected = dict(inventory["file_hashes"])
    actual = {}
    with zipfile.ZipFile(archive) as z:
        members = z.infolist()
        names = [safe_name(m.filename, m.is_dir()) for m in members]
        inventory_members = [n for n in names if n.endswith("/artifact_inventory.json")]
        check("single_embedded_inventory", len(inventory_members) == 1, inventory_members)
        expected[inventory_members[0]] = inventory_sha
        total_bytes = sum(m.file_size for m in members)
        check("bounded_exact_ZIP_membership", len(names) == len(set(names)) == len(expected) == checksum["members"] == 138
            and set(names) == set(expected) and total_bytes < 1024 ** 3, {"members": len(names), "uncompressed_bytes": total_bytes})
        check("regular_unencrypted_ZIP_members", all(not m.is_dir() and not m.flag_bits & 1
            and stat.S_IFMT(m.external_attr >> 16) in (0, stat.S_IFREG) for m in members),
            "No links, devices, encrypted entries or unindexed directories")
        check("safe_extraction_space", shutil.disk_usage(ROOT).free > total_bytes + 100_000_000,
            {"needed_uncompressed_bytes": total_bytes})
        extracted.mkdir(exist_ok=False)
        for member in members:
            target = extracted / member.filename
            target.parent.mkdir(parents=True, exist_ok=True)
            h = hashlib.sha256()
            with z.open(member) as source, target.open("xb") as destination:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    h.update(block)
                    destination.write(block)
            actual[member.filename] = h.hexdigest()
            if actual[member.filename] != expected[member.filename]:
                raise ValueError("Extracted checksum mismatch: " + member.filename)
    check("all_members_SHA256_and_CRC", actual == expected, {"indexed_artifacts": len(inventory["file_hashes"]), "ZIP_members": len(actual)})
    check("embedded_inventory_exact_copy", (extracted / inventory_members[0]).read_bytes() == (DOWNLOADS / "artifact_inventory.json").read_bytes(), inventory_sha)

    snapshot_path = extracted / "preparation/source_snapshot_manifest.json"
    snapshot = read(snapshot_path)
    prior_snapshot = read(PRIOR / "original_export/preparation/source_snapshot_manifest.json")
    check("same_approved_source_snapshot", snapshot == prior_snapshot and snapshot["candidate_commit"] == COMMIT
        and snapshot["candidate_tree"] == TREE, {"commit": COMMIT, "tree": TREE, "manifest_SHA256": sha(snapshot_path)})
    source_archive = extracted / "preparation" / safe_name(snapshot["archive_filename"])
    check("immutable_original_source_archive", sha(source_archive) == snapshot["archive_sha256"] ==
        "1e1f00f15939fc6f738a1a43d3d0404631f3fdc47a38ed4dce7cc977e00e90dd", sha(source_archive))
    source_root = ROOT / "approved_source_root"
    source_root.mkdir(exist_ok=False)
    source_files = {}
    with tarfile.open(source_archive, "r:gz") as t:
        seen = set()
        for member in t.getmembers():
            name = safe_name(member.name, member.isdir())
            if name in seen or not (member.isdir() or member.isfile()):
                raise ValueError("Unsafe/duplicate tar member")
            seen.add(name)
            target = source_root / name
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if name not in snapshot["tracked_file_hashes"]:
                raise ValueError("Unlisted source member: " + name)
            content = t.extractfile(member).read()
            digest = hashlib.sha256(content).hexdigest()
            if digest != snapshot["tracked_file_hashes"][name]:
                raise ValueError("Source member hash mismatch: " + name)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as f:
                f.write(content)
            source_files[name] = digest
    check("complete_62_source_files", source_files == snapshot["tracked_file_hashes"] and len(source_files) == 62, len(source_files))
    git_env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
    git_tree = subprocess.check_output(["git", "rev-parse", COMMIT + "^{tree}"], cwd=PROJECT, env=git_env, text=True).strip()
    git_tar = subprocess.check_output(["git", "archive", "--format=tar", COMMIT], cwd=PROJECT, env=git_env)
    with tarfile.open(fileobj=io.BytesIO(git_tar)) as t:
        git_files = {m.name: hashlib.sha256(t.extractfile(m).read()).hexdigest() for m in t.getmembers() if m.isfile()}
    check("exact_approved_Git_tree_bytes", git_tree == TREE and git_files == source_files, TREE)

    transport = read(extracted / "preparation/transport_manifest.json")
    prior_transport_path = PRIOR / "revised/package_final/transport_manifest.json"
    check("exact_shipped_transport_manifest", (extracted / "preparation/transport_manifest.json").read_bytes() == prior_transport_path.read_bytes(), sha(prior_transport_path))
    support = {}
    for name, wanted in transport["support_hashes"].items():
        path = extracted / "preparation" / safe_name(name)
        support[name] = sha(path)
    check("all_preparation_helpers_match_shipped_hashes", support == transport["support_hashes"], support)
    notebook_path = extracted / "preparation/M5_Kaggle_Preparation_Revised.ipynb"
    check("preparation_notebook_unchanged", notebook_path.read_bytes() == (PRIOR / "revised/package_final/M5_Kaggle_Preparation_Revised.ipynb").read_bytes(), sha(notebook_path))
    check("exact_locked_dependency_files", all((extracted / "preparation" / name).read_bytes() == (PRIOR / "revised/package_final" / name).read_bytes()
        for name in ["requirements-kaggle.lock", "requirements-resolved.txt", "wheelhouse_manifest.json"]), transport["lock_sha256"])
    wheels = read(extracted / "preparation/wheelhouse_manifest.json")["wheels"]
    wheel_root = extracted / "environment/wheelhouse"
    wheel_files = {p.name for p in wheel_root.iterdir()}
    check("exact_wheelhouse_membership", len(wheels) == 48 and wheel_files == {v["filename"] for v in wheels.values()}, 48)
    check("all_wheel_bytes_exact", all(sha(wheel_root / safe_name(v["filename"])) == v["sha256"] for v in wheels.values()),
        {"distributions": len(wheels), "wheel_bytes": sum((wheel_root / v["filename"]).stat().st_size for v in wheels.values())})
    native_hashes = {name: source_files[name] for name in snapshot["native_source_file_hashes"]}
    native_sha = hashlib.sha256(json.dumps(native_hashes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    check("scientific_source_identity", native_hashes == snapshot["native_source_file_hashes"]
        and native_sha == snapshot["native_source_files_sha256"], native_sha)

    report = {"schema": "M5_REVISED_EXPORT_INDEPENDENT_BYTE_AUDIT_V1", "status": "PASS",
        "scope": "BYTE_SOURCE_TRANSPORT_INTEGRITY_ONLY; NO_RELEASE_AUTHORIZATION", "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": RUN_ID, "archive_path": str(archive), "archive_bytes": archive.stat().st_size, "archive_SHA256": archive_sha,
        "inventory_SHA256": inventory_sha, "ZIP_members": len(actual), "indexed_artifacts": len(inventory["file_hashes"]),
        "uncompressed_bytes": total_bytes, "checks": checks, "extracted_file_SHA256": actual,
        "approved_commit": COMMIT, "approved_tree": TREE, "source_files_verified": len(source_files),
        "native_scientific_source_SHA256": native_sha, "wheel_distributions_verified": len(wheels),
        "exact_previous_preparation_notebook_and_helpers": True, "preparation_notebook_modified_by_audit": False,
        "scientific_release_status": "PENDING", "official_execution_performed_by_audit": False}
    save(ROOT / "REVISED_ARTIFACT_INTEGRITY_REPORT.json", report)
    print(json.dumps({k: v for k, v in report.items() if k not in ["checks", "extracted_file_SHA256"]}, indent=2))


if __name__ == "__main__":
    main()
