"""Independently verify and safely extract the downloaded M5 export. No model execution."""
from __future__ import annotations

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

AUDIT = Path(__file__).resolve().parent
PROJECT = AUDIT.parent
DOWNLOADS = Path("/Users/humanormal/Downloads")
RUN_ID = "m5_20261125T060904805353Z_a50cfefb4a22"
COMMIT = "614ff78e25af65502bb20b995b003dcca922b75c"
TREE = "e5517d9bba83479174f7921e6cc84044a4e6d43f"
SOURCE_SHA = "1e1f00f15939fc6f738a1a43d3d0404631f3fdc47a38ed4dce7cc977e00e90dd"
MANIFEST_SHA = "20f561f998d2374e2d01d1316244752ca357e635c4f27b843e7615d08e40ecae"


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json(path):
    return json.loads(Path(path).read_text(), object_pairs_hook=unique_pairs)


def save(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def relative_name(name, directory=False):
    raw = name[:-1] if directory and name.endswith("/") else name
    path = PurePosixPath(raw)
    if (not raw or "\\" in raw or "\x00" in raw or path.is_absolute()
            or ".." in path.parts or str(path) != raw):
        raise ValueError(f"Unsafe or noncanonical archive path: {name!r}")
    return str(path)


def extract_zip(archive_path, output, expected):
    with zipfile.ZipFile(archive_path) as archive:
        entries = archive.infolist()
        seen = set()
        total = 0
        for entry in entries:
            name = relative_name(entry.filename, entry.is_dir())
            mode = entry.external_attr >> 16
            if name in seen or entry.flag_bits & 1:
                raise ValueError(f"Duplicate or encrypted ZIP member: {name}")
            if stat.S_IFMT(mode) not in (0, stat.S_IFREG, stat.S_IFDIR):
                raise ValueError(f"Nonregular ZIP member: {name}")
            if entry.is_dir():
                raise ValueError("The sealed export should contain only indexed regular files")
            seen.add(name)
            total += entry.file_size
        if seen != set(expected) or total > 1024 * 1024 * 1024:
            raise ValueError("ZIP membership or bounded extraction size differs")
        if shutil.disk_usage(output.parent).free < total * 3:
            raise ValueError("Insufficient disk headroom for audit and transport work")
        output.mkdir(exist_ok=False)
        actual = {}
        for entry in entries:
            name = entry.filename
            target = output / name
            target.parent.mkdir(parents=True, exist_ok=True)
            value = hashlib.sha256()
            with archive.open(entry) as source, target.open("xb") as destination:
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    value.update(block)
                    destination.write(block)
            actual[name] = value.hexdigest()  # archive.open also verifies the stored CRC.
            if actual[name] != expected[name]:
                raise ValueError(f"Extracted member checksum mismatch: {name}")
        return actual, total


def main():
    original_dir = AUDIT / "original_download_metadata"
    original_dir.mkdir(exist_ok=False)
    for name in ["M5_KAGGLE_READINESS.json", "artifact_inventory.json", "export_checksum.json"]:
        with (DOWNLOADS / name).open("rb") as source, (original_dir / name).open("xb") as destination:
            shutil.copyfileobj(source, destination)
    checksum = read_json(original_dir / "export_checksum.json")
    inventory = read_json(original_dir / "artifact_inventory.json")
    readiness = read_json(original_dir / "M5_KAGGLE_READINESS.json")
    archive_path = DOWNLOADS / checksum["archive"]
    if archive_path.parent != DOWNLOADS or archive_path.name != RUN_ID + "_preflight_export.zip":
        raise ValueError("Unexpected export path")
    zip_sha = digest(archive_path)
    inventory_sha = digest(original_dir / "artifact_inventory.json")
    assert zip_sha == checksum["sha256"]
    assert inventory_sha == checksum["artifact_inventory_sha256"]
    assert readiness["export"] == checksum
    assert inventory["run_id"] == RUN_ID and inventory["official_a4_or_a5_executed"] is False
    expected = dict(inventory["file_hashes"])
    expected["exports/artifact_inventory.json"] = inventory_sha
    for name, value in expected.items():
        relative_name(name)
        assert len(value) == 64 and all(c in "0123456789abcdef" for c in value)
    extracted = AUDIT / "original_export"
    actual, uncompressed = extract_zip(archive_path, extracted, expected)
    assert (extracted / "exports/artifact_inventory.json").read_bytes() == (
        original_dir / "artifact_inventory.json").read_bytes()
    manifest_path = extracted / "preparation/source_snapshot_manifest.json"
    assert digest(manifest_path) == MANIFEST_SHA
    manifest = read_json(manifest_path)
    assert manifest["candidate_commit"] == COMMIT and manifest["candidate_tree"] == TREE
    assert manifest["archive_sha256"] == SOURCE_SHA
    source_archive = extracted / "preparation" / manifest["archive_filename"]
    assert digest(source_archive) == SOURCE_SHA
    source_root = AUDIT / "approved_source_root"
    source_root.mkdir(exist_ok=False)
    source_files = {}
    with tarfile.open(source_archive, "r:gz") as archive:
        seen = set()
        for member in archive.getmembers():
            name = relative_name(member.name, member.isdir())
            if name in seen or not (member.isdir() or member.isfile()):
                raise ValueError("Unsafe or duplicate source tar member")
            seen.add(name)
            target = source_root / name
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if name not in manifest["tracked_file_hashes"]:
                raise ValueError("Unlisted source asset")
            target.parent.mkdir(parents=True, exist_ok=True)
            content = archive.extractfile(member).read()
            value = hashlib.sha256(content).hexdigest()
            assert value == manifest["tracked_file_hashes"][name]
            with target.open("xb") as handle:
                handle.write(content)
            source_files[name] = value
    assert source_files == manifest["tracked_file_hashes"] and len(source_files) == 62
    environment = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
    tree = subprocess.check_output(["git", "rev-parse", COMMIT + "^{tree}"],
                                   cwd=PROJECT, env=environment, text=True).strip()
    assert tree == TREE
    git_tar = subprocess.check_output(["git", "archive", "--format=tar", COMMIT],
                                      cwd=PROJECT, env=environment)
    with tarfile.open(fileobj=io.BytesIO(git_tar), mode="r:") as archive:
        git_files = {member.name: hashlib.sha256(archive.extractfile(member).read()).hexdigest()
                     for member in archive.getmembers() if member.isfile()}
    assert git_files == source_files
    wheel_manifest = read_json(extracted / "environment/wheelhouse_manifest.json")
    wheel_root = extracted / "environment/wheelhouse"
    names = {item["filename"] for item in wheel_manifest["wheels"].values()}
    assert {path.name for path in wheel_root.iterdir()} == names
    wheels = {}
    for name, item in wheel_manifest["wheels"].items():
        relative_name(item["filename"])
        value = digest(wheel_root / item["filename"])
        assert value == item["sha256"]
        wheels[name] = {"filename": item["filename"], "version": item["version"], "sha256": value}
    report = {"status": "PASS", "scope": "INDEPENDENT_BYTE_INTEGRITY_AUDIT_ONLY",
              "audited_at_utc": datetime.now(timezone.utc).isoformat(), "run_id": RUN_ID,
              "original_zip_path": str(archive_path), "original_zip_sha256": zip_sha,
              "original_zip_bytes": archive_path.stat().st_size,
              "inventory_sha256": inventory_sha, "indexed_artifacts_verified": len(inventory["file_hashes"]),
              "zip_members_verified": len(actual), "uncompressed_bytes": uncompressed,
              "safe_extraction_checks": "PASS", "extracted_artifact_sha256": actual,
              "source_commit": COMMIT, "source_tree": TREE,
              "source_archive_sha256": SOURCE_SHA, "source_manifest_sha256": MANIFEST_SHA,
              "source_tracked_files_verified": 62, "source_files_match_approved_git_tree": True,
              "source_native_sha256": manifest["native_source_files_sha256"],
              "wheelhouse_distributions_verified": len(wheels), "wheels": wheels,
              "official_training_or_heldout_scoring_performed": False,
              "clean_session_reproducibility_established": False}
    save(AUDIT / "artifact_integrity_base.json", report)
    print(json.dumps({key: value for key, value in report.items()
                      if key not in ["extracted_artifact_sha256", "wheels"]}, indent=2))


if __name__ == "__main__":
    main()
