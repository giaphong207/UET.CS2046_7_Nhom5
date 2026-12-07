"""Verify preservation and seal the additive closure package, without Git writes."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save(path, value):
    with Path(path).open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=PROJECT,
        env=dict(os.environ, GIT_OPTIONAL_LOCKS="0"), text=True).strip()


def main():
    before = read(ROOT / "preservation/workspace_before.json")
    expected = before["git"]
    current = {"branch": git("branch", "--show-current"), "head": git("rev-parse", "HEAD"),
        "head_tree": git("rev-parse", "HEAD^{tree}"), "refs": git("for-each-ref", "--format=%(refname) %(objectname)").splitlines(),
        "staged_diff": git("diff", "--cached", "--name-status"), "status": git("status", "--porcelain")}
    changes, download_changes = [], []
    for name, item in before["preexisting_files"].items():
        path = PROJECT / name
        if not path.is_file() or path.stat().st_size != item["bytes"] or sha(path) != item["sha256"]:
            changes.append(name)
    for name, item in before["original_downloads"].items():
        path = Path(name)
        if not path.is_file() or path.stat().st_size != item["bytes"] or sha(path) != item["sha256"]:
            download_changes.append(name)
    actual_status = [line for line in current["status"].splitlines() if line != "?? " + ROOT.name + "/"]
    byte = read(ROOT / "REVISED_ARTIFACT_INTEGRITY_REPORT.json")
    exported = {str(path.relative_to(ROOT / "revised_export")): sha(path)
                for path in (ROOT / "revised_export").rglob("*") if path.is_file()}
    snapshot = read(ROOT / "revised_export/preparation/source_snapshot_manifest.json")
    source = {str(path.relative_to(ROOT / "approved_source_root")): sha(path)
              for path in (ROOT / "approved_source_root").rglob("*") if path.is_file()}
    deliverables = read(ROOT / "DELIVERABLE_MANIFEST.json")
    distribution_changed = [name for name, item in deliverables["files"].items()
                            if Path(item["path"]).stat().st_size != item["bytes"] or sha(item["path"]) != item["SHA256"]]
    semantic = read(ROOT / "REVISED_ARTIFACT_SEMANTIC_REPORT_VERIFIED.json")
    release = read(ROOT / "SCIENTIFIC_RELEASE_REVIEW_REQUEST.json")
    prepared = read(ROOT / "OFFICIAL_COMMANDS_PREPARED_ONLY.json")
    native_plan = read(ROOT / "revised_export/evidence/native_plan.001.json")
    broken_links = []
    for path in ROOT.glob("*.md"):
        for target in re.findall(r"\[[^\]]*\]\(([^)]+)\)", path.read_text()):
            if target.startswith(("https://", "http://")):
                continue
            if not (path.parent / target).exists():
                broken_links.append({"report": path.name, "target": target})
    checks = {
        "branch_HEAD_and_tracked_tree_unchanged": all(current[key] == expected[key] for key in ["branch", "head", "head_tree"]),
        "all_13_refs_unchanged": current["refs"] == expected["refs"] and len(current["refs"]) == 13,
        "staging_unchanged": current["staged_diff"] == expected["staged_diff"],
        "only_new_closure_directory_in_Git_status": actual_status == expected["status"].splitlines(),
        "all_357_preexisting_files_unchanged": not changes and len(before["preexisting_files"]) == 357,
        "all_9_original_and_revised_downloads_unchanged": not download_changes and len(before["original_downloads"]) == 9,
        "all_extracted_artifacts_unchanged": exported == byte["extracted_file_SHA256"],
        "all_62_approved_source_files_unchanged": source == snapshot["tracked_file_hashes"] and len(source) == 62,
        "delivered_notebook_bundle_receipt_unchanged": not distribution_changed,
        "corrected_semantic_summary_consistent": semantic["status"] == "PASS" and semantic["check_count"] == 130
            and semantic["regression"]["tests"] == semantic["regression"]["actual_testcases"] == 295
            and all(item["status"] == "PASS" for item in semantic["checks"]),
        "scientific_review_request_unsigned_and_non_authorizing": release["status"] == "PENDING_UNSIGNED_REVIEW_PACKAGE"
            and release["training_approval"]["status"] == release["heldout_approval"]["status"] == "PENDING"
            and release["authorizes_execution"] is False and release["approved_execution_source_commit"] is None,
        "official_commands_match_prepared_native_plan": prepared["a4_command"] == native_plan["a4_command"]
            and prepared["a5_command"] == native_plan["a5_command"] and prepared["official_commands_executed"] is False
            and prepared["official_execution_authorized"] is False,
        "all_local_report_links_resolve": not broken_links,
    }
    report = {"schema": "M5_CLOSURE_PRESERVATION_AUDIT_V1", "status": "PASS" if all(checks.values()) else "FAIL",
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(), "checks": checks, "git_before": expected, "git_after": current,
        "protected_preexisting_files": len(before["preexisting_files"]), "protected_downloads": len(before["original_downloads"]),
        "protected_refs": len(current["refs"]), "extracted_artifact_files": len(exported), "approved_source_files": len(source),
        "changed_preexisting_files": changes, "changed_downloads": download_changes, "changed_deliverables": distribution_changed,
        "broken_local_links": broken_links, "preparation_notebook_modified": False, "scientific_gate_modified": False,
        "official_execution_performed": False, "commit_push_merge_or_checkout_performed": False}
    save(ROOT / "preservation/workspace_after.json", report)
    if report["status"] != "PASS":
        print(json.dumps(report, indent=2))
        raise RuntimeError("Preservation/closure verification failed; do not claim closure integrity")
    # The checksum receipt excludes itself; all existing audit files are sealed.
    hashes = {str(path.relative_to(ROOT)): {"bytes": path.stat().st_size, "SHA256": sha(path)}
              for path in sorted(ROOT.rglob("*")) if path.is_file() and path.name != "M5_CLOSURE_CHECKSUMS.json"}
    checksum = {"schema": "M5_CLOSURE_SHA256_RECEIPT_V1", "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "ADDITIVE_CLOSURE_FILES; ORIGINAL_DOWNLOADS_AND_PRIOR_AUDIT_REMAIN_IN_PLACE", "files": hashes,
        "preservation_status": "PASS", "scientific_release_status": "PENDING",
        "READY_FOR_OFFICIAL_RELEASE_REVIEW": False, "official_execution_performed": False}
    save(ROOT / "M5_CLOSURE_CHECKSUMS.json", checksum)
    print(json.dumps({"status": report["status"], "checks": checks, "preexisting_files": 357, "downloads": 9, "refs": 13,
                      "closure_files_sealed": len(hashes), "readiness": "BLOCKED — PREFLIGHT INCOMPLETE",
                      "scientific_release_status": "PENDING", "official_execution_performed": False}, indent=2))


if __name__ == "__main__":
    main()
