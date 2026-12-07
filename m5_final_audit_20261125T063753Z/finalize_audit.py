"""Consolidate verified M5 evidence; read-only inputs and exclusive new reports.

No research code, model pickle, benchmark, official runner, network request or
Git mutation is executed. Existing downloads, original evidence and reports
are never overwritten. The resulting PASS concerns integrity, not release.
"""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET

AUDIT = Path(__file__).resolve().parent
PROJECT = AUDIT.parent
ORIGINAL = AUDIT / "original_export"
PACKAGE = AUDIT / "revised/package_final"
RUN_ID = "m5_20261125T060904805353Z_a50cfefb4a22"
COMMIT = "614ff78e25af65502bb20b995b003dcca922b75c"
TREE = "e5517d9bba83479174f7921e6cc84044a4e6d43f"


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key: " + key)
        result[key] = value
    return result


def read(path):
    def nonfinite(value):
        raise ValueError("Nonfinite JSON value: " + value)
    return json.loads(Path(path).read_text(), object_pairs_hook=unique_pairs,
                      parse_constant=nonfinite)


def save(path, value):
    with Path(path).open("x") as file:
        json.dump(value, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=PROJECT, text=True,
        env=dict(os.environ, GIT_OPTIONAL_LOCKS="0")).strip()


def main():
    for name in ["M5_ARTIFACT_INTEGRITY_REPORT.json", "M5_FINAL_AUDIT_CHECKSUMS.json", "preservation/workspace_final.json"]:
        if (AUDIT / name).exists():
            raise FileExistsError("Final evidence already exists; use a new revision instead of overwriting: " + name)
    base = read(AUDIT / "artifact_integrity_base.json")
    semantic = read(AUDIT / "artifact_semantic_findings.json")
    ready = read(AUDIT / "original_download_metadata/M5_KAGGLE_READINESS.json")
    inventory = read(AUDIT / "original_download_metadata/artifact_inventory.json")
    embedded_inventory = read(ORIGINAL / "exports/artifact_inventory.json")
    embedded_checks = read(ORIGINAL / "evidence/M5_PREFLIGHT_CHECKS.json")
    snapshot = read(ORIGINAL / "preparation/source_snapshot_manifest.json")
    environment = read(ORIGINAL / "evidence/environment.json")
    dataset = read(ORIGINAL / "evidence/dataset.json")
    gate = read(ORIGINAL / "evidence/gate.json")
    revised = read(AUDIT / "revised_transport_verification_final.json")
    revised_checksums = read(PACKAGE / "preparation_artifact_checksums.json")
    local_validation = read(AUDIT / "local_portability_validation_final.command.json")
    late_path = Path("/Users/humanormal/Downloads/M5_CELL13_RESOURCE_EVIDENCE.json")
    late = read(late_path)
    late_audit = read(AUDIT / "supplementary_resource_audit.json")
    approval_failure = read(AUDIT / "provider_metadata_recheck_approval_failure.json")
    checks = []

    def check(name, condition, details):
        checks.append({"check": name, "status": "PASS" if condition else "FAIL", "details": details})
        if not condition:
            raise ValueError("Final verification failed: " + name)

    check("original_audits_pass_with_limited_scope", base["status"] == semantic["status"] == "PASS"
        and len(semantic["checks"]) == 87 and all(c["status"] == "PASS" for c in semantic["checks"]),
        "87 artifact consistency checks; no release or clean Kaggle proof inferred")
    check("all_immutable_run_namespaces_match", all(d["run_id"] == RUN_ID for d in
        [base, semantic, ready, inventory, embedded_inventory, embedded_checks, late]), RUN_ID)
    current_original_hashes = {name: sha(ORIGINAL / name) for name in base["extracted_artifact_sha256"]}
    check("extracted_original_evidence_unchanged", current_original_hashes == base["extracted_artifact_sha256"],
        {"files": len(current_original_hashes), "indexed_artifacts": base["indexed_artifacts_verified"]})
    original_archive = Path(base["original_zip_path"])
    current_zip_sha = sha(original_archive)
    check("original_zip_still_matches_external_checksum", current_zip_sha == base["original_zip_sha256"] == ready["export"]["sha256"]
        and original_archive.stat().st_size == base["original_zip_bytes"],
        {"sha256": current_zip_sha, "bytes": original_archive.stat().st_size})
    check("original_inventory_copy_and_embedded_inventory_agree", inventory == embedded_inventory,
        base["inventory_sha256"])
    current_source = {str(path.relative_to(AUDIT / "approved_source_root")): sha(path)
        for path in (AUDIT / "approved_source_root").rglob("*") if path.is_file()}
    check("approved_source_tree_current_exact", current_source == snapshot["tracked_file_hashes"]
        and len(current_source) == 62 and git("rev-parse", COMMIT + "^{tree}") == TREE,
        {"commit": COMMIT, "tree": TREE, "files": 62})
    native_hashes = {name: current_source[name] for name in snapshot["native_source_file_hashes"]}
    native_sha = hashlib.sha256(json.dumps(native_hashes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    check("native_scientific_identity_unchanged", native_hashes == snapshot["native_source_file_hashes"]
        and native_sha == snapshot["native_source_files_sha256"] == base["source_native_sha256"], native_sha)
    check("protocol_and_amendment_gate_unchanged", gate["protocol_sha256"] == snapshot["protocol_sha256"]
        and gate["amendments_sha256"] == snapshot["amendments_sha256"]
        and gate["gate_enforced"] is True and gate["official_execution_authorized"] is False
        and gate["release_decision"]["status"] == "PENDING", gate["release_decision"])
    command_logs = {path.name: read(path) for path in (ORIGINAL / "evidence").glob("*.command.json")}
    check("original_command_return_codes_rechecked", len(command_logs) == 28
        and all(log["returncode"] == 0 for log in command_logs.values()), {"commands": len(command_logs)})
    xml = ET.parse(ORIGINAL / "evidence/regression.xml").getroot()
    suites = [xml] if xml.tag == "testsuite" else list(xml.iter("testsuite"))
    regression = {key: sum(int(s.attrib.get(key, "0")) for s in suites)
        for key in ["tests", "failures", "errors", "skipped"]}
    regression["suite_seconds"] = sum(float(s.attrib.get("time", "0")) for s in suites)
    regression["testcase_count"] = len(list(xml.iter("testcase")))
    check("original_actual_regression_xml_rechecked", regression["tests"] == regression["testcase_count"] == 295
        and all(regression[k] == 0 for k in ["failures", "errors", "skipped"]), regression)
    check("dataset_verification_remains_canonical", dataset["status"] == "PASS"
        and dataset["split_counts"] == {"train": 177576, "validation": 38052, "test": 38052}
        and dataset["verification"]["cross_split_overlap"] == 0
        and dataset["verification"]["full_coverage"] is True
        and dataset["verification"]["verified_B_v9_recipe_and_order"] is True,
        {"csv_sha256": dataset["verification"]["csv_sha256"], "split_sha256": dataset["verification"]["archive_sha256"]})

    memory = {key: int(value) for key, value in re.findall(r"^(\w+):\s+(\d+)\s+kB$", late["memory_info"], re.M)}
    original_memory = {key: int(value) for key, value in re.findall(r"^(\w+):\s+(\d+)\s+kB$", environment["memory_info"], re.M)}
    late_checks = {
        "strict_JSON_no_duplicate_or_nonfinite_values": True,
        "bytes_match_reported_2518": late_path.stat().st_size == 2518,
        "sha_matches_prior_supplement_audit": sha(late_path) == late_audit["sha256"],
        "audit_copy_is_byte_identical": late_path.read_bytes() == (AUDIT / "original_download_metadata/M5_CELL13_RESOURCE_EVIDENCE.json").read_bytes(),
        "matches_immutable_export_readiness_inventory_and_preflight_run": late["run_id"] == RUN_ID,
        "supplementary_scope_preserved": late["scope"] == "SUPPLEMENTARY_EVIDENCE_ONLY",
        "static_platform_and_CPU_match_original": late["platform"] == environment["platform"] and late["cpu_count"] == environment["cpu_count"] == 4,
        "host_MemTotal_matches_original": memory["MemTotal"] == original_memory["MemTotal"] == 32869296,
        "dynamic_host_memory_sane": 0 <= memory["MemFree"] <= memory["MemTotal"] and 0 <= memory["MemAvailable"] <= memory["MemTotal"],
        "verified_MemAvailable_is_31388092_kB": memory["MemAvailable"] == 31388092,
        "filesystem_values_positive_and_ordered": 0 < late["disk_free_bytes"] <= late["disk_total_bytes"],
        "timestamp_after_original_source_final_check": datetime.fromisoformat(late["recorded_at_utc"]) > datetime.fromisoformat(read(ORIGINAL / "evidence/source_final.json")["completed_at_utc"]),
        "all_five_context_fields_remain_null": len(late["kaggle_context"]) == 5 and all(v is None for v in late["kaggle_context"].values()),
        "scientific_release_pending_and_execution_unauthorized": late["scientific_release_status"] == "PENDING" and late["official_execution_authorized"] is False,
    }
    check("supplementary_resource_reverified", all(late_checks.values()), late_checks)
    supplementary = {"status": "PASS_CORROBORATING_SUPPLEMENTARY_EVIDENCE_ONLY", "reverified_at_utc": now(),
        "original_path": str(late_path), "sha256": sha(late_path), "bytes": late_path.stat().st_size,
        "run_id": late["run_id"], "recorded_at_utc": late["recorded_at_utc"], "scope": late["scope"],
        "checks": late_checks, "runtime_type": late["runtime_identity"]["KAGGLE_KERNEL_RUN_TYPE"],
        "platform": late["platform"], "visible_cpu_count": late["cpu_count"],
        "host_memory_kB": {k: memory[k] for k in ["MemTotal", "MemFree", "MemAvailable", "SwapTotal"]},
        "disk_total_bytes": late["disk_total_bytes"], "disk_free_bytes": late["disk_free_bytes"],
        "kaggle_context": late["kaggle_context"], "runtime_identity": late["runtime_identity"],
        "effective_cgroup_memory_limit_bytes": None, "effective_CPU_quota": None, "CPU_affinity": None,
        "original_immutable_inventory_includes_this_JSON": False,
        "provider_session_or_saved_version_authenticated": False,
        "provenance_limit": late_audit["provenance_limit"]}

    revised_sha = sha(PACKAGE / revised_checksums["bundle"])
    check("final_revised_bundle_still_matches_verified_bytes", revised_sha == revised_checksums["sha256"] == revised["bundle_sha256"]
        and (PACKAGE / revised_checksums["bundle"]).stat().st_size == revised["bundle_bytes"],
        {"sha256": revised_sha, "bytes": revised["bundle_bytes"], "members": revised["members_verified"], "decoded_payloads": revised["decoded_payloads_verified"]})
    check("final_revised_support_files_unchanged", all(sha(PACKAGE / name) == wanted for name, wanted in revised_checksums["member_sha256"].items()
        if not name.startswith("payloads/")), "49 encoded payloads are bound by the unchanged verified ZIP")
    check("final_revised_generator_and_helpers_match_distribution", all(sha(AUDIT / "revised" / name) == sha(PACKAGE / name)
        for name in ["m5_portable.py", "build_m5_bundle.py", "verify_revised_bundle.py"]), "Prepared revision remains the tested distribution")
    notebook = read(PACKAGE / "M5_Kaggle_Preparation_Revised.ipynb")
    cells = [c for c in notebook["cells"] if c["cell_type"] == "code"]
    for number, cell in enumerate(cells, 1):
        compile("".join(cell["source"]), f"M5_revised_cell_{number}", "exec")
    check("fourteen_revised_cells_remain_unexecuted_and_compile", len(cells) == 14
        and all(c["execution_count"] is None and c["outputs"] == [] for c in cells), {"code_cells": len(cells)})
    check("local_portability_validation_log_passes", local_validation["returncode"] == 0
        and "Ran 12 tests" in local_validation["stderr"] and "\nOK\n" in local_validation["stderr"],
        "12 local software tests; only pip was installed in disposable bootstrap venvs")
    original_failed_checks = [name for name, value in ready["checks"].items() if not value]
    check("original_missing_metadata_and_blocked_status_preserved", original_failed_checks == ready["preflight_blockers"] ==
        ["kaggle_session_identity_recorded", "kaggle_session_quotas_recorded"]
        and ready["status"] == "BLOCKED — PREFLIGHT INCOMPLETE" and ready["official_a4_or_a5_executed"] is False,
        original_failed_checks)
    check("provider_recheck_not_executed_and_no_metadata_invented", approval_failure["executed"] is False
        and approval_failure["http_status"] == 503, approval_failure["outcome"])

    before = read(AUDIT / "preservation/workspace_before.json")
    previous = before["git_before"]
    current = {"branch": git("branch", "--show-current"), "head": git("rev-parse", "HEAD"),
        "references": git("for-each-ref", "--format=%(refname) %(objectname)").splitlines(),
        "staged_diff": git("diff", "--cached", "--name-status"), "worktree_status": git("status", "--porcelain")}
    file_differences = [name for name, wanted in before["protected_existing_file_sha256"].items()
        if not (PROJECT / name).is_file() or sha(PROJECT / name) != wanted]
    original_download_differences = [name for name, item in before["original_downloads"].items()
        if not Path(name).is_file() or sha(name) != item["sha256"] or Path(name).stat().st_size != item["bytes"]]
    actual_without_audit = [line for line in current["worktree_status"].splitlines() if line != "?? " + AUDIT.name + "/"]
    preservation_checks = {
        "branch_and_HEAD_unchanged": current["branch"] == previous["branch"] and current["head"] == previous["head"],
        "all_refs_unchanged": current["references"] == previous["references"],
        "staging_unchanged": current["staged_diff"] == previous["staged_diff"],
        "only_new_audit_directory_in_status": actual_without_audit == previous["worktree_status"].splitlines(),
        "all_preexisting_files_unchanged": not file_differences,
        "original_downloads_unchanged": not original_download_differences,
        "supplementary_original_unchanged": sha(late_path) == late_audit["sha256"],
    }
    check("final_workspace_and_original_evidence_preserved", all(preservation_checks.values()), preservation_checks)
    preservation = {"status": "PASS", "verified_at_utc": now(), "checks": preservation_checks,
        "git_after": current, "preserved_preexisting_files": len(before["protected_existing_file_sha256"]),
        "preserved_original_downloads": len(before["original_downloads"]), "preserved_refs": len(current["references"]),
        "supplementary_sha256": sha(late_path), "file_differences": file_differences,
        "original_download_differences": original_download_differences,
        "official_training_or_heldout_scoring_performed": False}
    save(AUDIT / "preservation/workspace_final.json", preservation)

    docs = ["M5_FINAL_AUDIT_REPORT.md", "M5_KAGGLE_PORTABILITY_FIX_REPORT.md", "M5_FULL_RUN_RESOURCE_ASSESSMENT.md",
        "M5_CLEAN_SESSION_REPRODUCTION_GUIDE.md", "M5_REMAINING_BLOCKERS.md", "ENVIRONMENT_DATASET_CHECKLIST.md",
        "OFFICIAL_A4_A5_EXECUTION_PLAN.md"]
    for name in docs:
        for target in re.findall(r"\[[^\]]*\]\(([^)]+)\)", (AUDIT / name).read_text()):
            if not target.startswith(("https://", "http://", "#")):
                path = (AUDIT / target.split("#", 1)[0]).resolve()
                if not path.exists() and path != AUDIT / "M5_ARTIFACT_INTEGRITY_REPORT.json":
                    raise FileNotFoundError(f"Broken report reference in {name}: {target}")
    gates = [
        {"gate": "original_artifact_integrity", "decision": "GO_FOR_BYTE_AND_SEMANTIC_AUDIT_SCOPE"},
        {"gate": "approved_complete_source", "decision": "GO_FOR_IMMUTABLE_SOURCE_BINDING"},
        {"gate": "original_environment_and_synthetic_regressions", "decision": "GO_FOR_ORIGINAL_PREFLIGHT_SOFTWARE_SCOPE"},
        {"gate": "canonical_dataset_and_split", "decision": "GO_FOR_READ_ONLY_INPUT_VERIFICATION"},
        {"gate": "supplementary_JSON", "decision": "GO_FOR_CORROBORATING_RESOURCE_EVIDENCE"},
        {"gate": "revised_transport_and_local_software", "decision": "GO_FOR_LOCAL_TRANSPORT_SYNTAX_AND_BOOTSTRAP_SCOPE"},
        {"gate": "revised_clean_Kaggle_execution", "decision": "NO_GO", "missing": "Actual unchanged revised notebook run and independently verified export"},
        {"gate": "saved_version_and_session_image_identity", "decision": "NO_GO", "missing": "Independent version/run association and genuine execution-specific identifiers"},
        {"gate": "session_output_quotas_and_effective_capacity", "decision": "NO_GO", "missing": "Dated service quotas, readable effective CPU/memory limits and workload capacity review"},
        {"gate": "fresh_upstream_refs", "decision": "PENDING_NEW_SESSION_VERIFICATION", "missing": "Fresh successful main lookup and exact pinned Hưng match"},
        {"gate": "A_B_C_B_v16_SMOTE_and_common_FINAL", "decision": "NO_GO_FOR_GROUP_RELEASE", "missing": "Exact approved v16 identity, scientific alignment, resampling validity and identical original-row prediction schema/order"},
        {"gate": "scientific_release", "decision": "NO_GO", "missing": "Separate genuine training and held-out scoring approval reflected in a reviewed source that satisfies the unchanged native gate"},
        {"gate": "scientific_gate_enforcement", "decision": "GO_FOR_PRESERVED_PENDING_ENFORCEMENT"},
    ]
    report = {"schema": "M5_FINAL_INDEPENDENT_ARTIFACT_AUDIT_V1", "generated_at_utc": now(),
        "status": "PASS", "status_scope": "ARTIFACT_INTEGRITY_AND_EVIDENCE_CONSISTENCY_ONLY",
        "overall_readiness": "BLOCKED — PREFLIGHT INCOMPLETE", "overall_release_decision": "NO_GO",
        "ready_for_official_release_review": False, "all_preflight_checks_passed": False,
        "run_id": RUN_ID, "original_readiness_status": ready["status"], "original_failed_checks": original_failed_checks,
        "scientific_release_status": "PENDING", "official_execution_authorized": False,
        "official_A4_A5_or_heldout_scoring_performed_by_audit": False,
        "clean_session_reproducibility_established": False, "full_data_runtime_or_official_explanations_established": False,
        "gates": gates, "final_read_only_reverification_checks": checks,
        "original_byte_audit": {k: v for k, v in base.items() if k not in ["wheels", "extracted_artifact_sha256"]},
        "original_extracted_artifact_sha256": current_original_hashes,
        "original_semantic_audit": {"evidence": "artifact_semantic_findings.json", "sha256": sha(AUDIT / "artifact_semantic_findings.json"),
            "check_count": len(semantic["checks"]), "checks": semantic["checks"], "target_dependency_edges_inspected": len(semantic["target_dependency_edges"])},
        "source": {"commit": COMMIT, "tree": TREE, "archive_sha256": snapshot["archive_sha256"],
            "native_source_sha256": native_sha, "protocol_sha256": snapshot["protocol_sha256"],
            "amendments_sha256": snapshot["amendments_sha256"], "tracked_source_hashes": current_source},
        "environment": {"versions": environment["versions"], "dependency_versions": {k: v["version"] for k, v in base["wheels"].items()},
            "dependency_distributions": 48, "root_version": "0.3.0", "lock_sha256": ready["hashed_environment_lock_sha256"],
            "original_offline_replay_verified": True, "original_pip_check_verified": True,
            "actual_synthetic_compatibility_verified": True, "sitecustomize_warning_command_count": len(semantic["warnings"]),
            "warning_exact_cause": "NOT_ESTABLISHED; original hook source/traceback unavailable; wrapt not installed"},
        "dataset": {"shape": dataset["verification"]["shape"], "csv_sha256": dataset["verification"]["csv_sha256"],
            "split_archive_sha256": dataset["verification"]["archive_sha256"], "split_counts": dataset["split_counts"],
            "full_coverage": True, "cross_split_original_row_overlap": 0, "exact_recipe_membership_and_order_verified": True,
            "independent_local_command_evidence": "independent_dataset_verification_retry.command.json"},
        "regression": regression, "original_command_count": len(command_logs),
        "synthetic_SHAP_additivity_limit": semantic["synthetic_SHAP_additivity_evidence"],
        "original_notebook_provenance": semantic["original_notebook_provenance"],
        "supplementary_resource": supplementary,
        "provider_metadata": {"supplied_notebook_URL": "https://www.kaggle.com/code/humanormalife/uet-diabetes",
            "supplied_saved_version_URL": "https://www.kaggle.com/code/humanormalife/uet-diabetes?scriptVersionId=373826547",
            "supplied_global_script_version_id": 373826547, "version_run_relationship": "NOT_INDEPENDENTLY_VERIFIED",
            "actual_context": late["kaggle_context"], "global_script_version_is_not_per_notebook_version_ordinal": True,
            "fresh_external_recheck": approval_failure, "prior_requests_evidence": "research_sources/metadata_investigation_requests.json"},
        "git_preservation": {"evidence": "preservation/workspace_final.json", **preservation},
        "revised_transport": {"bundle": "revised/package_final/" + revised_checksums["bundle"],
            "sha256": revised_sha, "bytes": revised["bundle_bytes"], "members_verified": revised["members_verified"],
            "decoded_payloads_verified": revised["decoded_payloads_verified"], "source_files_verified": 62, "wheels_verified": 48,
            "executable_cells": 14, "local_software_tests": 12, "actual_clean_Kaggle_execution_confirmed": False,
            "verification_evidence": "revised_transport_verification_final.json", "local_validation_evidence": "local_portability_validation_final.command.json"},
        "official_commands": {"evidence": "original_export/evidence/plan.json", "execution_plan": "OFFICIAL_A4_A5_EXECUTION_PLAN.md",
            "prepared_only": True, "executed": False, "A4_invocation_also_scores_heldout_test": True,
            "separate_training_and_heldout_authorization_required": True},
        "group_scientific_review": read(AUDIT / "group_scientific_review.json"),
        "documentation_sha256": {name: sha(AUDIT / name) for name in docs}}
    save(AUDIT / "M5_ARTIFACT_INTEGRITY_REPORT.json", report)
    if not (AUDIT / "M5_ARTIFACT_INTEGRITY_REPORT.json").is_file():
        raise FileNotFoundError("Planned integrity-report link was not fulfilled")
    final_files = [*docs, "M5_ARTIFACT_INTEGRITY_REPORT.json", "preservation/workspace_final.json",
        "supplementary_resource_audit.json", "provider_metadata_recheck_approval_failure.json", "finalize_audit.py",
        "recheck_provider_metadata.py", "revised_transport_verification_final.json", "local_portability_validation_final.command.json",
        "revised/package_final/M5_Kaggle_Preparation_Revised.ipynb", "revised/package_final/preparation_artifact_checksums.json"]
    hashes = {name: sha(AUDIT / name) for name in final_files}
    hashes["revised/package_final/" + revised_checksums["bundle"]] = revised_sha
    save(AUDIT / "M5_FINAL_AUDIT_CHECKSUMS.json", {"schema": "M5_FINAL_AUDIT_EXTERNAL_CHECKSUMS_V1", "generated_at_utc": now(),
        "scope": "FINAL_DELIVERABLE_BYTE_IDENTITIES; NOT_RELEASE_AUTHORIZATION", "file_sha256": hashes,
        "checksum_file_excluded_from_own_hashes": True, "scientific_release_status": "PENDING"})
    print(json.dumps({"integrity_status": report["status"], "readiness": report["overall_readiness"],
        "release_decision": report["overall_release_decision"], "final_read_only_checks": len(checks),
        "supplementary_bytes": supplementary["bytes"], "supplementary_sha256": supplementary["sha256"],
        "original_semantic_checks": len(semantic["checks"]), "original_regression": regression,
        "local_software_tests": 12, "preservation": preservation_checks,
        "generated_files": ["M5_ARTIFACT_INTEGRITY_REPORT.json", "M5_FINAL_AUDIT_CHECKSUMS.json", "preservation/workspace_final.json"],
        "official_execution_performed": False}, indent=2))


if __name__ == "__main__":
    main()
