"""Audit exported evidence without ML fitting, prediction or deserialization.

This program imports only audit libraries. It reads the locked CSV to verify
schema, labels and split order. It never imports archived research modules,
executes notebook cells, installs packages, accesses Kaggle, or mutates Git.
All report outputs are created exclusively; reruns need a new output path.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
from email.parser import BytesParser
import hashlib
import io
import json
from pathlib import Path
import re
import struct
import sys
import tomllib
import xml.etree.ElementTree as ET
import zipfile
import zlib

import numpy as np
import pandas as pd
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.tags import cpython_tags, compatible_tags
from packaging.utils import canonicalize_name, parse_wheel_filename
from sklearn.model_selection import train_test_split
import yaml

AUDIT = Path(__file__).resolve().parent
PROJECT = AUDIT.parent
EXPORT = AUDIT / "revised_export"
SOURCE = AUDIT / "approved_source_root"
RUN_ID = "m5_20261125T091211064585Z_6f36eed2d1a9"
COMMIT = "614ff78e25af65502bb20b995b003dcca922b75c"
TREE = "e5517d9bba83479174f7921e6cc84044a4e6d43f"
CSV = PROJECT / "research/lead_modeling/a4_a5/data/diabetes_binary_health_indicators_BRFSS2015.csv"
COUNTS = {"train": 177576, "validation": 38052, "test": 38052}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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
    with Path(path).open("x", encoding="utf-8") as file:
        json.dump(value, file, indent=2, ensure_ascii=False, allow_nan=False)
        file.write("\n")


def versions(items):
    values = [(canonicalize_name(item["name"]), item["version"]) for item in items]
    if len(values) != len({name for name, _ in values}):
        raise ValueError("Duplicate installed distribution")
    return dict(values)


def normalized_sha(array):
    return hashlib.sha256(np.asarray(array, dtype="<i8").tobytes(order="C")).hexdigest()


def npy_sha(array):
    output = io.BytesIO()
    np.save(output, array, allow_pickle=False)
    return hashlib.sha256(output.getvalue()).hexdigest()


def literal(node, bindings=None):
    """Restricted AST evaluation for finite search lists; never eval/exec."""
    bindings = bindings or {}
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name) and node.id in bindings:
        return bindings[node.id]
    if isinstance(node, (ast.List, ast.Tuple)):
        values = [literal(value, bindings) for value in node.elts]
        return tuple(values) if isinstance(node, ast.Tuple) else values
    if isinstance(node, ast.Dict):
        return {literal(key, bindings): literal(value, bindings) for key, value in zip(node.keys, node.values)}
    if isinstance(node, ast.IfExp):
        return literal(node.body if literal(node.test, bindings) else node.orelse, bindings)
    raise ValueError("Nonliteral static expression: " + ast.dump(node))


def png_info(path):
    raw = path.read_bytes()
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Invalid PNG signature")
    cursor, chunks, dimensions = 8, [], None
    while cursor < len(raw):
        length = struct.unpack(">I", raw[cursor:cursor + 4])[0]
        kind = raw[cursor + 4:cursor + 8]
        data = raw[cursor + 8:cursor + 8 + length]
        stored_crc = struct.unpack(">I", raw[cursor + 8 + length:cursor + 12 + length])[0]
        if zlib.crc32(kind + data) & 0xffffffff != stored_crc:
            raise ValueError("PNG CRC mismatch")
        if kind == b"IHDR":
            dimensions = list(struct.unpack(">II", data[:8]))
        chunks.append(kind.decode("ascii"))
        cursor += 12 + length
        if kind == b"IEND":
            break
    if cursor != len(raw) or not dimensions or min(dimensions) <= 0 or chunks[0] != "IHDR" or chunks[-1] != "IEND" or "IDAT" not in chunks:
        raise ValueError("Incomplete PNG structure")
    return {"path": str(path.relative_to(EXPORT)), "bytes": len(raw), "dimensions": dimensions, "chunks_and_CRC_valid": True}


def main(output):
    checks = []
    def check(name, condition, details):
        checks.append({"check": name, "status": "PASS" if bool(condition) else "FAIL", "details": details})

    byte = read(AUDIT / "REVISED_ARTIFACT_INTEGRITY_REPORT.json")
    readiness = read(AUDIT / "download_metadata/M5_KAGGLE_READINESS.json")
    manifest = read(EXPORT / "exports_6e3e8610fcb6/runtime_manifest.json")
    preflight = read(EXPORT / "exports_6e3e8610fcb6/M5_PREFLIGHT_CHECKS.json")
    snapshot = read(EXPORT / "preparation/source_snapshot_manifest.json")
    transport = read(EXPORT / "preparation/transport_manifest.json")
    wheel_manifest = read(EXPORT / "preparation/wheelhouse_manifest.json")
    env = read(EXPORT / "evidence/native_environment.001.json")
    replay = read(EXPORT / "evidence/environment_replay.json")
    diagnostic = read(EXPORT / "evidence/dependency_import_diagnostic.json")
    plan = read(EXPORT / "evidence/native_plan.001.json")
    gate = read(EXPORT / "evidence/native_gate.001.json")
    ds = read(EXPORT / "evidence/native_dataset.001.json")
    setup = read(EXPORT / "evidence/setup.json")
    resource = read(EXPORT / manifest["resource_evidence_path"])
    check("independent_byte_audit_passed", byte["status"] == "PASS", byte["archive_SHA256"])
    json_files = sorted(EXPORT.rglob("*.json"))
    for path in json_files:
        read(path)
    check("all_exported_JSON_strictly_parsed", len(json_files) > 0, len(json_files))
    plain_ready = {key: value for key, value in readiness.items() if key != "export"}
    plain_ready["checks"] = {key: value for key, value in plain_ready["checks"].items() if key != "artifact_export_integrity"}
    check("receipt_and_immutable_preflight_agree", plain_ready == preflight and readiness["checks"]["artifact_export_integrity"] is True,
          {"external_checks": len(readiness["checks"]), "embedded_checks": len(preflight["checks"])})
    failed = [name for name, passed in readiness["checks"].items() if not passed]
    check("unchanged_readiness_contract", failed == readiness["preflight_blockers"] ==
          ["kaggle_session_identity_recorded", "kaggle_session_quotas_recorded"]
          and readiness["status"] == "BLOCKED — PREFLIGHT INCOMPLETE", failed)

    commands = {}
    for path in sorted((EXPORT / "evidence").glob("*.command.json")):
        name = path.name.removesuffix(".001.command.json")
        commands[name] = read(path)
    indexed_commands = {path for values in manifest["command_evidence_paths"].values() for path in values}
    check("runtime_indexes_every_command_log", indexed_commands ==
          {str(path.relative_to(EXPORT)) for path in (EXPORT / "evidence").glob("*.command.json")} and len(commands) == 34,
          {"command_logs": len(commands), "indexed_paths": len(indexed_commands)})
    check("all_actual_command_returns_zero", all(item["returncode"] == 0 for item in commands.values()), 34)
    command_timings = {}
    for name, item in commands.items():
        delta = (datetime.fromisoformat(item["completed_at_utc"]) - datetime.fromisoformat(item["started_at_utc"])).total_seconds()
        command_timings[name] = {"elapsed_seconds": item["elapsed_seconds"], "timestamp_delta_seconds": delta,
                                "returncode": item["returncode"], "evidence_path": item["evidence_path"]}
    check("recorded_command_durations_sane", all(item["elapsed_seconds"] >= 0 and item["timestamp_delta_seconds"] >= 0
          and abs(item["elapsed_seconds"] - item["timestamp_delta_seconds"]) < 0.25 for item in command_timings.values()), command_timings)
    for action, path in manifest["native_artifact_paths"].items():
        command_name = "native_" + action + "_verification"
        check("native_stdout_exact_artifact:" + action, json.loads(commands[command_name]["stdout"]) == read(EXPORT / path), path)
    check("diagnostic_stdout_exact_artifact", json.loads(commands["imports_and_metadata"]["stdout"]) == diagnostic,
          "evidence/dependency_import_diagnostic.json")

    expected = {canonicalize_name(name): item["version"] for name, item in wheel_manifest["wheels"].items()}
    full = dict(expected, **{"uet-diabetes-research": "0.3.0"})
    inspected = {kind: read(EXPORT / f"environment/pip-inspect-{kind}.json") for kind in ["resolution", "frozen"]}
    target = dict(inspected["frozen"]["environment"], extra="")
    check("actual_target_marker_environment", target["python_full_version"] == "3.13.18"
          and target["implementation_name"] == "cpython" and target["sys_platform"] == "linux"
          and target["platform_machine"] == "x86_64" and diagnostic["target_marker_environment"] == target, target)
    lock_path = EXPORT / "preparation/requirements-kaggle.lock"
    lock = {}
    for line in lock_path.read_text().splitlines():
        match = re.fullmatch(r"([a-z0-9-]+)==([^\s]+) --hash=sha256:([0-9a-f]{64})", line)
        if not match or match[1] in lock:
            raise ValueError("Malformed or duplicate locked requirement")
        lock[match[1]] = {"version": match[2], "sha256": match[3]}
    check("exact_hash_lock_matches_wheel_manifest", lock == {name: {"version": value["version"], "sha256": value["sha256"]}
          for name, value in wheel_manifest["wheels"].items()} and len(lock) == 48, {"distributions": len(lock), "SHA256": sha(lock_path)})
    resolved = dict(line.split("==", 1) for line in (EXPORT / "preparation/requirements-resolved.txt").read_text().splitlines())
    check("resolved_profile_equals_lock", resolved == expected, len(resolved))
    check("resolution_frozen_native_and_runtime_inventories", replay["resolved_packages"] == replay["replayed_packages"] ==
          manifest["installed_distributions"] == diagnostic["installed"] == full
          and {canonicalize_name(key): value for key, value in env["all_distributions"].items()} == full,
          {"locked_dependencies": len(expected), "installed_including_root": len(full)})
    for kind, data in inspected.items():
        installed = {canonicalize_name(item["metadata"]["name"]): item["metadata"]["version"] for item in data["installed"]}
        check("pip_inspect_inventory:" + kind, installed == full and len(data["installed"]) == 49 and data["pip_version"] == "26.3", len(installed))
        check("pip_inspect_stdout:" + kind, json.loads(commands["pip_inspect_" + kind]["stdout"]) == data, kind)
        freeze_text = (EXPORT / f"environment/pip-freeze-{kind}.txt").read_text()
        frozen = {canonicalize_name(line.split("==", 1)[0]): line.split("==", 1)[1] for line in freeze_text.splitlines()
                  if "==" in line and not line.startswith("#")}
        editable = [line for line in freeze_text.splitlines() if line.startswith("-e ")]
        check("pip_freeze_exact_profile:" + kind, frozen == expected and len(editable) == 1
              and editable[0] == "-e " + plan["a4_command"][1].split("/research/")[0]
              and commands["pip_freeze_" + kind]["stdout"] == freeze_text, {"pinned": len(frozen), "editable_root": editable})
        check("package_list_stdout:" + kind, versions(json.loads(commands["package_list_" + kind]["stdout"])) == full, kind)
    check("final_package_list_stdout", versions(json.loads(commands["final_package_inventory"]["stdout"])) == full, 49)

    platforms = [f"manylinux_2_{minor}_x86_64" for minor in range(39, 4, -1)] + ["manylinux2014_x86_64", "manylinux2010_x86_64", "manylinux1_x86_64", "linux_x86_64"]
    target_tags = set(cpython_tags((3, 13), ["cp313"], platforms)) | set(compatible_tags((3, 13), "cp313", platforms))
    edges, wheel_metadata, wheel_uncompressed = [], {}, 0
    for name, item in wheel_manifest["wheels"].items():
        path = EXPORT / "environment/wheelhouse" / item["filename"]
        wheel_name, version, _, tags = parse_wheel_filename(path.name)
        with zipfile.ZipFile(path) as archive:
            members = [name for name in archive.namelist() if name.endswith(".dist-info/METADATA") and name.count("/") == 1]
            if len(members) != 1:
                raise ValueError("Ambiguous wheel METADATA")
            metadata = BytesParser().parsebytes(archive.read(members[0]))
            unpacked = sum(member.file_size for member in archive.infolist())
            wheel_uncompressed += unpacked
        bound = metadata.get("Requires-Python", "")
        check("wheel_metadata_and_target_tags:" + name, canonicalize_name(metadata["Name"]) == canonicalize_name(wheel_name) == name
              and metadata["Version"] == str(version) == expected[name] and bool(tags & target_tags)
              and SpecifierSet(bound).contains(target["python_full_version"]),
              {"version": str(version), "Requires-Python": bound, "compatible_tags": bool(tags & target_tags)})
        requirements = metadata.get_all("Requires-Dist", [])
        for raw in requirements:
            requirement = Requirement(raw)
            active = requirement.marker is None or requirement.marker.evaluate(target)
            actual = expected.get(canonicalize_name(requirement.name))
            edges.append({"from": name, "requirement": raw, "active_default_extra": active, "installed": actual,
                          "satisfied": not active or (actual is not None and requirement.specifier.contains(actual))})
        wheel_metadata[name] = {"version": str(version), "Requires-Python": bound, "requires_dist": requirements,
                                "provides_extra": metadata.get_all("Provides-Extra", []), "uncompressed_bytes": unpacked}
    check("target_default_dependency_closure", all(edge["satisfied"] for edge in edges), {"metadata_edges": len(edges)})
    project = tomllib.loads((SOURCE / "pyproject.toml").read_text())["project"]
    requirements = (SOURCE / "research/lead_modeling/a4_a5/requirements.txt").read_text().splitlines()
    requirements += project["optional-dependencies"]["dev"] + project["optional-dependencies"]["explain"]
    root_bounds = []
    for raw in requirements:
        if not raw.strip() or raw.startswith("#"):
            continue
        requirement = Requirement(raw)
        actual = expected.get(canonicalize_name(requirement.name))
        root_bounds.append({"requirement": raw, "installed": actual, "satisfied": actual is not None and requirement.specifier.contains(actual)})
    check("root_dev_explain_bounds", all(value["satisfied"] for value in root_bounds)
          and project["version"] == "0.3.0" and SpecifierSet(project["requires-python"]).contains(target["python_full_version"]), root_bounds)
    imported = diagnostic["imports"]
    check("actual_research_import_versions_and_isolation", all(value["status"] == "PASS" and value["version"] == expected[name]
          and value["module_file"].startswith(str(Path(plan["a4_command"][0]).parent.parent) + "/lib/python3.13/site-packages/")
          for name, value in imported.items()) and {"xgboost", "scikit-learn", "shap", "lime"}.issubset(imported), imported)
    check("native_environment_and_diagnostic_subchecks", env["status"] == diagnostic["status"] == "PASS"
          and all(value["status"] == "PASS" for value in env["checks"] + diagnostic["checks"]),
          {"native_checks": len(env["checks"]), "diagnostic_checks": len(diagnostic["checks"])})
    check("no_optional_warning_masking", diagnostic["optional_distributions"]["wrapt"] is None and "wrapt" not in expected,
          diagnostic["optional_distributions"])

    for kind in ["resolution", "frozen"]:
        creation = commands["create_venv_" + kind]["command"]
        bootstrap = commands["bootstrap_venv_" + kind]["command"]
        hashed = commands["hashed_install_" + kind]["command"]
        root_install = commands["root_install_" + kind]["command"]
        check("venv_without_ensurepip:" + kind, "--without-pip" in creation, creation)
        bootstrap_text = bootstrap[bootstrap.index("-c") + 1]
        bootstrap_lock = EXPORT / f"evidence/pip_bootstrap_venv_{kind}.001.lock"
        check("pinned_hash_bootstrap_provenance:" + kind, all(flag in bootstrap_text for flag in
              ["--isolated", "--no-index", "--no-deps", "--ignore-installed", "--require-hashes"])
              and wheel_manifest["wheels"]["pip"]["sha256"] in bootstrap
              and bootstrap_lock.read_text().strip() == "pip==26.3 --hash=sha256:" + wheel_manifest["wheels"]["pip"]["sha256"]
              and "Successfully installed pip-26.3" in commands["bootstrap_venv_" + kind]["stdout"], bootstrap_lock.name)
        check("offline_exact_hashed_install:" + kind, all(flag in hashed for flag in ["--isolated", "--no-index", "--require-hashes"])
              and hashed[-1].endswith("/preparation/requirements-kaggle.lock"), hashed)
        check("offline_complete_root_install:" + kind, all(flag in root_install for flag in ["--isolated", "--no-index", "--no-deps", "--no-build-isolation", "-e"])
              and root_install[-1].endswith("/UET.CS2046_7_Nhom5[dev,explain]"), root_install)
        check("actual_pip_check:" + kind, commands["pip_check_" + kind]["stdout"].strip() == "No broken requirements found.", kind)
    check("replay_has_no_dependency_reresolution", replay["network_used_for_resolution_replay"] is False
          and replay["network_used_for_frozen_replay"] is False and replay["hashed_lock_sha256"] == sha(lock_path), replay["resolution_policy"])

    xml = ET.parse(EXPORT / "evidence/regression.001.xml").getroot()
    suites = [xml] if xml.tag == "testsuite" else xml.findall("testsuite")
    cases = xml.findall(".//testcase")
    regression_actual_testcases = len(cases)
    counts = {name: sum(int(suite.attrib[name]) for suite in suites) for name in ["tests", "failures", "errors", "skipped"]}
    regression = read(EXPORT / "evidence/regression_summary.001.json")
    suite_seconds = sum(float(suite.attrib["time"]) for suite in suites)
    check("actual_regression_XML_log_and_summary", counts == {"tests": 295, "failures": 0, "errors": 0, "skipped": 0}
          and len(cases) == regression["actual_testcase_count"] == 295 and regression["counts"] == counts
          and not any(xml.findall(".//" + tag) for tag in ["failure", "error", "skipped"])
          and "295 passed" in commands["v3_regression"]["stdout"]
          and regression["command_elapsed_seconds"] == commands["v3_regression"]["elapsed_seconds"],
          dict(counts, suite_seconds=suite_seconds, command_seconds=regression["command_elapsed_seconds"]))

    raw_refs = {line.split()[1]: line.split()[0] for line in commands["live_origin_lookup"]["stdout"].splitlines()}
    live = read(EXPORT / "evidence/live_source.001.json")
    check("actual_live_pinned_source_ref", raw_refs == live["refs"] and raw_refs["refs/heads/Hưng"] == COMMIT
          and live["pinned_origin_Hung_ref_matches_canonical"] is True and live["status"] == "PASS"
          and raw_refs["refs/heads/main"] == "0e39f5c2fbdb007393597e9585ccb7a279ea35b0", live)
    identity = snapshot["native_source_file_hashes"]
    identity_sha = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    check("native_source_identity_continuity", identity_sha == snapshot["native_source_files_sha256"] == byte["native_scientific_source_SHA256"]
          and plan["source_identity"]["file_hashes"] == identity and plan["source_identity"]["source_files_sha256"] == identity_sha, identity_sha)
    initial_source = read(EXPORT / "evidence/native_source.001.json")
    final_source = read(EXPORT / "evidence/native_source_final.001.json")
    source_fields = ["status", "candidate_commit", "candidate_tree", "tracked_files", "tracked_files_sha256", "manifest_sha256"]
    check("start_and_final_complete_source_agree", all(initial_source[key] == final_source[key] for key in source_fields)
          and initial_source["candidate_commit"] == COMMIT and initial_source["candidate_tree"] == TREE and initial_source["tracked_files"] == 62,
          {key: initial_source[key] for key in source_fields})

    protocol_path = SOURCE / "research/lead_modeling/a4_a5/config/A2_protocol_v3.yaml"
    amendments_path = SOURCE / "research/lead_modeling/a4_a5/config/PROTOCOL_AMENDMENTS_V3.json"
    protocol = yaml.safe_load(protocol_path.read_text())
    amendments = read(amendments_path)
    check("unchanged_native_scientific_gate", gate["protocol_sha256"] == sha(protocol_path)
          and gate["amendments_sha256"] == sha(amendments_path)
          and gate["release_decision"] == amendments["decisions"]["official_run_release"] == manifest["scientific_release_decision"]
          and gate["release_decision"]["status"] == "PENDING" and gate["gate_enforced"] is True
          and gate["official_execution_authorized"] is False and gate["authorization_changed"] is False, gate["release_decision"])
    check("locked_selection_threshold_and_comparison_rules", protocol["cross_validation"]["folds"] == 3
          and protocol["cross_validation"]["selection_metric"] == "average_precision"
          and protocol["models"]["B3"]["family"] == "XGBClassifier"
          and protocol["feature_reduction"]["k_values"] == [21, 15, 10, 5]
          and protocol["feature_reduction"]["primary_configuration"]["tolerance_ap"] == 0.01
          and protocol["feature_reduction"]["primary_configuration"]["eligibility_numeric_tolerance"] == 1e-12
          and np.array_equal(protocol["threshold"]["grid"], np.linspace(0.01, 0.99, 199))
          and protocol["threshold"]["tie_rule"] == "smallest_threshold_exact_tie"
          and protocol["uncertainty"]["comparison_pairs"] == amendments["decisions"]["core_bootstrap_family"]["pairs"]
          and protocol["uncertainty"]["n_resamples"] == 1000
          and amendments["decisions"]["c_baseline_import"]["status"] == "PENDING"
          and amendments["decisions"]["secondary_bootstrap_pairs"]["enabled"] is False,
          {"pairs": protocol["uncertainty"]["comparison_pairs"], "selector": protocol["feature_reduction"]["primary_configuration"]})

    cli_text = commands["canonical_shared_split_cli"]["stdout"]
    cli, end = json.JSONDecoder().raw_decode(cli_text)
    verification = ds["verification"]
    check("native_and_CLI_dataset_reports_agree", cli == verification and cli_text[end:].strip() == "SHARED SPLIT FULL VERIFICATION PASSED", COUNTS)
    discovery = read(EXPORT / "evidence/dataset_discovery.001.json")
    check("unique_exact_Kaggle_dataset_discovery", discovery["exact_matches"] == 1 and len(discovery["candidates"]) == 1
          and discovery["candidates"][0]["sha256"] == verification["csv_sha256"]
          and discovery["candidates"][0]["path"] == ds["dataset_path"], discovery)
    csv_sha = sha(CSV)
    data = pd.read_csv(CSV)
    columns = ["Diabetes_binary", "HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke", "HeartDiseaseorAttack",
               "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump", "AnyHealthcare", "NoDocbcCost", "GenHlth",
               "MentHlth", "PhysHlth", "DiffWalk", "Sex", "Age", "Education", "Income"]
    check("independent_local_locked_CSV_bytes_and_schema", csv_sha == verification["csv_sha256"] == protocol["split"]["dataset_sha256"]
          and CSV.stat().st_size == discovery["candidates"][0]["bytes"] == 22738154
          and list(data.shape) == verification["shape"] == [253680, 22] and list(data.columns) == columns
          and not data.isna().any().any() and np.isfinite(data.to_numpy()).all()
          and set(data.Diabetes_binary.unique()) == {0, 1},
          {"path": str(CSV), "bytes": CSV.stat().st_size, "SHA256": csv_sha, "shape": list(data.shape), "columns": columns})
    split_path = SOURCE / "shared_splits/shared_split_indices.npz"
    split_manifest_path = SOURCE / "shared_splits/shared_split_manifest.json"
    split_manifest = read(split_manifest_path)
    with np.load(split_path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    check("independent_split_archive_manifest_bytes", sha(split_path) == verification["archive_sha256"] == protocol["split"]["archive_sha256"]
          and sha(split_manifest_path) == verification["input_manifest_sha256"], {"archive": sha(split_path), "manifest": sha(split_manifest_path)})
    all_rows = np.concatenate(list(arrays.values()))
    overlap = {left + "/" + right: int(np.intersect1d(arrays[left], arrays[right]).size)
               for left, right in [("train", "validation"), ("train", "test"), ("validation", "test")]}
    check("independent_membership_uniqueness_coverage_overlap", set(arrays) == set(COUNTS)
          and all(array.ndim == 1 and array.dtype.kind == "i" and len(array) == COUNTS[name]
                  and len(np.unique(array)) == len(array) for name, array in arrays.items())
          and np.array_equal(np.sort(all_rows), np.arange(253680)) and not any(overlap.values())
          and ds["split_counts"] == COUNTS, {"counts": COUNTS, "cross_split_overlap": overlap, "coverage": len(all_rows)})
    normalized = {name: normalized_sha(array) for name, array in arrays.items()}
    source_npy = {name: npy_sha(array) for name, array in arrays.items()}
    check("independent_order_sensitive_split_hashes", normalized == verification["normalized_array_sha256"] == split_manifest["normalized_array_sha256"]
          and source_npy == verification["source_npy_sha256"] == split_manifest["arrays_in_zip_sha256"], {"normalized": normalized, "source_npy": source_npy})
    y = data.Diabetes_binary.to_numpy()
    train, temporary = train_test_split(np.arange(len(y)), test_size=0.30, stratify=y, random_state=42)
    validation, test = train_test_split(temporary, test_size=0.50, stratify=y[temporary], random_state=42)
    reconstructed = {"train": train, "validation": validation, "test": test}
    check("independent_two_stage_recipe_and_exact_order", all(np.array_equal(arrays[name], reconstructed[name]) for name in COUNTS),
          "Two-stage 70/30, then 50/50, stratified seed 42; comparison in memory only")
    class_counts = {name: {"rows": len(array), "positive_count": int(y[array].sum()), "negative_count": len(array) - int(y[array].sum()),
                           "positive_fraction": float(y[array].sum() / len(array))} for name, array in arrays.items()}
    check("independent_original_label_counts", class_counts == verification["class_counts"], class_counts)
    check("CSV_unchanged_during_verification", sha(CSV) == csv_sha, csv_sha)

    synthetic = EXPORT / "SYNTHETIC_ONLY_compatibility_2a6cd2f7"
    shap_meta = read(synthetic / "SYNTHETIC_ONLY_SHAP/shap_metadata.json")
    lime_meta = read(synthetic / "SYNTHETIC_ONLY_LIME/lime_metadata.json")
    with np.load(synthetic / "SYNTHETIC_ONLY_SHAP/shap_attributions.npz", allow_pickle=False) as archive:
        shap_arrays = {name: archive[name] for name in archive.files}
    shapes = {name: {"shape": list(array.shape), "dtype": str(array.dtype)} for name, array in shap_arrays.items()}
    check("actual_synthetic_SHAP_numeric_arrays", shap_arrays["values"].shape == (4, 21) and shap_arrays["base_values"].shape == (4,)
          and shap_arrays["data"].shape == (4, 21) and all(np.isfinite(array).all() for array in shap_arrays.values() if array.dtype.kind in "fiu")
          and shap_meta["status"] == "COMPLETED", shapes)
    with np.load(synthetic / "SYNTHETIC_ONLY_SHAP/shap_selected_source_rows.npz", allow_pickle=False) as archive:
        selected = {name: archive[name].tolist() for name in archive.files}
    check("synthetic_SHAP_saved_row_namespace", selected["explained_source_row_indices"] == shap_meta["explained_source_row_indices"] == [96, 99, 100, 102]
          and selected["background_source_row_indices"] == shap_meta["background_source_row_indices"] == [8, 18, 48, 62, 68, 69, 72, 90]
          and shap_meta["a4_run_id"] == "SYNTHETIC_M5_COMPATIBILITY" and shap_meta["requested_explained_rows"] == 4
          and shap_meta["requested_background_rows"] == 8, selected)
    plots = [png_info(path) for path in sorted(synthetic.rglob("*.png"))]
    check("synthetic_plot_structure_and_CRC", len(plots) == 6, plots)
    cases = lime_meta["cases"]
    check("actual_synthetic_LIME_cases_outputs_and_numeric_values", set(cases) == {"TP", "FP", "FN"}
          and all((synthetic / f"SYNTHETIC_ONLY_LIME/lime_{name}.html").stat().st_size > 100 for name in cases)
          and all(np.isfinite(value["local_surrogate_score"]) and np.isfinite(value["local_prediction"]).all()
                  and np.isfinite([weight for _, weight in value["local_weights"]]).all()
                  and value["source_row_index"] == 96 + value["test_position"] for value in cases.values())
          and lime_meta["a4_run_id"] == "SYNTHETIC_M5_COMPATIBILITY" and lime_meta["num_samples_per_case"] == 1000
          and lime_meta["background_rows"] == 96
          and np.array_equal(np.load(synthetic / "SYNTHETIC_ONLY_LIME/lime_training_source_indices.npy", allow_pickle=False), np.arange(96)),
          {"case_ids": list(cases), "training_rows": 96, "perturbations_per_case": 1000})
    compatibility = read(EXPORT / "evidence/native_compatibility.001.json")
    check("actual_synthetic_callbacks_and_scope", compatibility["status"] == "PASS"
          and all(value["status"] == "PASS" for value in compatibility["checks"])
          and compatibility["canonical_dataset_read_or_fitted"] is False
          and compatibility["official_SHAP_500_100_execution_established"] is False, compatibility["checks"])

    official_names = {"run_a4.py", "run_a5.py", "diabetes-a4", "diabetes-a5"}
    check("official_commands_prepared_only", plan["status"] == "PREPARED_NOT_EXECUTED"
          and plan["official_a4_or_a5_executed"] is False and manifest["official_commands_executed"] is False
          and manifest["official_commands"] == {"a4": plan["a4_command"], "a5": plan["a5_command"]}
          and not any(Path(str(arg)).name in official_names for item in commands.values() for arg in item["command"])
          and not any(path.startswith("official/") for path in byte["extracted_file_SHA256"]),
          {"a4": plan["a4_command"], "a5": plan["a5_command"], "evidence_limit": "No official command or output is present in the supplied export"})
    check("official_plan_has_locked_budgets_no_override", "--trials" in plan["a4_command"] and plan["a4_command"][plan["a4_command"].index("--trials") + 1] == "10"
          and plan["a4_command"][plan["a4_command"].index("--cv") + 1] == "3"
          and plan["a5_command"][plan["a5_command"].index("--bootstraps") + 1] == "1000"
          and plan["a5_command"][plan["a5_command"].index("--shap-samples") + 1] == "500"
          and plan["a5_command"][plan["a5_command"].index("--shap-background-samples") + 1] == "100"
          and not {"--quick", "--demo", "--allow-smoke", "--approved-final"}.intersection(plan["a4_command"] + plan["a5_command"]),
          {"trials": 10, "CV": 3, "bootstrap_attempts": 1000, "SHAP_explained_background": [500, 100]})
    official_env = read(EXPORT / "evidence/official_runtime_environment.json")
    check("recorded_headless_official_environment", official_env["MPLBACKEND"] == "Agg" and official_env["PYTHONHASHSEED"] == "42", official_env)
    notebook = read(EXPORT / "preparation/M5_Kaggle_Preparation_Revised.ipynb")
    code = ["".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"] for cell in notebook["cells"] if cell["cell_type"] == "code"]
    notebook_calls = []
    for cell in code:
        parsed = ast.parse(cell)
        for node in ast.walk(parsed):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == "m5" and node.func.attr == "step"):
                notebook_calls.append(literal(node.args[0]))
    check("unchanged_14_cell_preparation_sequence", len(code) == 14 and notebook_calls ==
          ["transport", "live_refs", "resolution_bootstrap", "resolution_replay", "frozen_replay", "environment_source_gate", "dataset_split",
           "synthetic_regression", "official_plan", "startup_diagnostics", "final_integrity", "resources", "final_export"], notebook_calls)

    for key, filename in {"source_manifest_sha256": "source_snapshot_manifest.json", "transport_manifest_sha256": "transport_manifest.json",
                          "hashed_lock_sha256": "requirements-kaggle.lock", "wheelhouse_manifest_sha256": "wheelhouse_manifest.json"}.items():
        check("runtime_bound_hash:" + key, manifest[key] == sha(EXPORT / "preparation" / filename), filename)
    check("runtime_source_run_platform_python_continuity", manifest["run_id"] == readiness["run_id"] == setup["run_id"] == resource["run_id"] == RUN_ID
          and manifest["source_commit"] == COMMIT and manifest["source_tree"] == TREE
          and manifest["source_archive_sha256"] == snapshot["archive_sha256"]
          and manifest["platform"] == env["platform"] == setup["platform"] == resource["platform"]
          and manifest["python_binary_sha256"] == env["python_executable_sha256"] == setup["python_executable_sha256"]
          and manifest["frozen_python_launcher"] == env["python_executable"] == plan["a4_command"][0]
          and manifest["python_version"] == replay["python_version"] == transport["profile"]["python_version"] == "3.13.18",
          {"run_id": RUN_ID, "python_binary_SHA256": manifest["python_binary_sha256"], "platform": manifest["platform"]})
    drift = read(EXPORT / "evidence/final_drift_verification.001.json")
    check("all_final_drift_checks_true", set(drift) == {"source", "dataset", "gate", "lock", "wheel_manifest", "wheels", "environment"}
          and all(value is True for value in drift.values()), drift)

    raw_mem = {key: int(value) for key, value in re.findall(r"^(\w+):\s+(\d+)\s+kB$", resource["memory_info"], re.M)}
    readings = resource["cgroup_readings"]
    quota, period = map(int, readings["/sys/fs/cgroup/cpu.max"].split())
    cap = int(readings["/sys/fs/cgroup/memory.max"])
    current = int(readings["/sys/fs/cgroup/memory.current"])
    peak = int(readings["/sys/fs/cgroup/memory.peak"])
    events = {line.split()[0]: int(line.split()[1]) for line in readings["/sys/fs/cgroup/memory.events"].splitlines()}
    check("resource_raw_meminfo_equals_parsed_fields", raw_mem == resource["host_memory_kB"]
          and raw_mem["MemTotal"] == 32869292 and raw_mem["MemAvailable"] == 31386872
          and 0 < raw_mem["MemAvailable"] <= raw_mem["MemTotal"], {key: raw_mem[key] for key in ["MemTotal", "MemAvailable", "SwapTotal"]})
    check("resource_actual_cpu_quota_affinity", quota / period == resource["cgroup_effective_cpu_quota"] == 4.0
          and resource["cpu_affinity"] == [0, 1, 2, 3] and readings["/sys/fs/cgroup/cpuset.cpus.effective"] == "0-3"
          and resource["effective_cpu_upper_bound"] == resource["host_cpu_count"] == 4,
          {"cpu.max": readings["/sys/fs/cgroup/cpu.max"], "affinity": resource["cpu_affinity"], "visible_quota_cores": quota / period})
    check("resource_actual_visible_memory_cap_usage_events", cap == resource["cgroup_effective_memory_limit_bytes"] == 32212254720
          and 0 < current <= peak <= cap and events["oom"] == events["oom_kill"] == events["oom_group_kill"] == 0,
          {"limit_bytes": cap, "current_bytes": current, "peak_bytes": peak, "events": events, "namespace": resource["proc_self_cgroup"]})
    filesystem = resource["filesystem"]
    check("resource_filesystem_measurements_sane", filesystem["total_bytes"] == 20957446144
          and filesystem["free_bytes"] == 17835962368 and 0 <= filesystem["used_bytes"]
          and filesystem["free_bytes"] + filesystem["used_bytes"] <= filesystem["total_bytes"]
          and filesystem["path"].endswith("/" + RUN_ID), filesystem)
    initial_resource = read(EXPORT / "evidence/resources_setup.json")
    setup_to_resource = (datetime.fromisoformat(resource["recorded_at_utc"]) - datetime.fromisoformat(initial_resource["recorded_at_utc"])).total_seconds()
    check("setup_and_final_resource_caps_consistent", initial_resource["cgroup_effective_memory_limit_bytes"] == cap
          and initial_resource["effective_cpu_upper_bound"] == 4 and initial_resource["filesystem"]["total_bytes"] == filesystem["total_bytes"]
          and setup_to_resource > 0 and resource["runtime_type"] == "Interactive"
          and datetime.fromisoformat(resource["recorded_at_utc"]) < datetime.fromisoformat(manifest["recorded_at_utc"]),
          {"snapshot_interval_seconds": setup_to_resource, "resource_snapshot_precedes_export": True})
    check("missing_provider_context_preserved", all(value is None for value in manifest["kaggle_context"].values())
          and manifest["kaggle_context"] == preflight["kaggle_context"] == resource["kaggle_context"] == setup["kaggle_context"]
          and resource["output_quota_bytes"] is None, manifest["kaggle_context"])

    base_startup = json.loads(commands["base_startup_diagnostic"]["stdout"])
    frozen_startup = json.loads(commands["frozen_isolated_startup_diagnostic"]["stdout"])
    warning_logs = {name: {"stderr": item["stderr"], "returncode": item["returncode"]} for name, item in commands.items() if "wrapt" in item["stderr"]}
    check("sitecustomize_wrapt_proximate_cause_corroborated", base_startup["wrapt_version"] == "2.5.1" and frozen_startup["wrapt_version"] is None
          and frozen_startup["sitecustomize_origin"] == "/usr/lib/python3.13/sitecustomize.py"
          and frozen_startup["sitecustomize_source_sha256"] == "17dae20c1ae86840ecf56e9dbffd691ed3501d49e693e2846b2bb298fac32b7b"
          and frozen_startup["explicit_sitecustomize_import"] == "FAIL" and "line 9" in frozen_startup["traceback"]
          and "import wrapt" in frozen_startup["traceback"] and "ModuleNotFoundError" in frozen_startup["traceback"]
          and frozen_startup["isolated"] == 1 and frozen_startup["environment_paths"]["MPLBACKEND"] == "Agg", frozen_startup)

    model_path = SOURCE / "src/diabetes_research/modeling.py"
    tree = ast.parse(model_path.read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "random_spaces")
    bindings = {"quick": False}
    for node in function.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            bindings[node.targets[0].id] = literal(node.value, bindings)
    space = literal(next(node.value for node in function.body if isinstance(node, ast.Return)), bindings)
    cardinalities = {name: int(np.prod([len(values) for values in parameters.values()])) for name, parameters in space.items()}
    family_fits = {name: min(10, size) * 3 + 1 for name, size in cardinalities.items()}
    feature_pipeline_jobs = len(protocol["feature_reduction"]["k_values"]) * (3 + 1)
    total = sum(family_fits.values()) + 2 + 2 * feature_pipeline_jobs
    check("static_official_fit_workload", cardinalities == {"B1": 10, "B2": 72, "B3": 288}
          and family_fits == {"B1": 31, "B2": 31, "B3": 31} and feature_pipeline_jobs == 16 and total == 127,
          {"finite_spaces": cardinalities, "baseline_fits": family_fits, "feature_pipeline_jobs": feature_pipeline_jobs,
           "feature_classifier_fits": 32, "Dummy_and_A1": 2, "total_classifier_fits": total})

    report = {"schema": "M5_REVISED_EXPORT_INDEPENDENT_SEMANTIC_AUDIT_V2", "status": "PASS" if all(value["status"] == "PASS" for value in checks) else "FAIL",
        "scope": "SOURCE_ENVIRONMENT_DATASET_AND_SYNTHETIC_EVIDENCE_ONLY; NO_OFFICIAL_RELEASE_AUTHORIZATION",
        "audited_at_utc": datetime.now(timezone.utc).isoformat(), "auditor_python_launcher": sys.executable,
        "run_id": RUN_ID, "check_count": len(checks), "checks": checks, "target_marker_environment": target,
        "wheel_metadata": wheel_metadata, "dependency_edges": edges, "root_dependency_bounds": root_bounds,
        "installed_distributions": full, "research_imports": imported, "command_runtimes": command_timings,
        "regression": dict(counts, actual_testcases=regression_actual_testcases, suite_seconds=suite_seconds, command_seconds=regression["command_elapsed_seconds"]),
        "dataset": {"path_verified_locally": str(CSV), "SHA256": csv_sha, "shape": list(data.shape), "split_counts": COUNTS,
                    "normalized_array_SHA256": normalized, "source_npy_SHA256": source_npy, "class_counts": class_counts, "original_row_overlap": overlap},
        "resources": {"recorded_at_utc": resource["recorded_at_utc"], "evidence_path": manifest["resource_evidence_path"],
                      "visible_cpu_quota_cores": quota / period, "affinity": resource["cpu_affinity"], "visible_memory_limit_bytes": cap,
                      "current_cgroup_bytes": current, "peak_cgroup_bytes": peak, "memory_events": events,
                      "host_MemAvailable_kB": raw_mem["MemAvailable"], "filesystem": filesystem, "snapshot_interval_seconds": setup_to_resource,
                      "memory_peak_scope": "Whole visible cgroup/preflight; not official model peak RSS", "filesystem_snapshot_scope": "Before export creation",
                      "ancestor_limit_visibility": "Process is 0::/ in a cgroup namespace; hidden parent limits cannot be excluded",
                      "runtime_type": "Interactive", "provider_time_limit_seconds": None, "provider_output_quota_bytes": None},
        "capacity": {"workload_benchmarked": False, "official_classifier_fits": total, "pipeline_or_model_fit_jobs": sum(family_fits.values()) + 2 + feature_pipeline_jobs,
                     "classifier_fits_by_family": {"LogisticRegression": 31, "RandomForest": 31, "XGBoost": 64, "Dummy": 1},
                     "wheel_bytes": sum((EXPORT / "environment/wheelhouse" / value["filename"]).stat().st_size for value in wheel_manifest["wheels"].values()),
                     "wheel_uncompressed_bytes": wheel_uncompressed, "raw_float64_feature_matrix_bytes": 253680 * 21 * 8,
                     "full_runtime_seconds": None, "official_peak_RSS_bytes": None, "official_artifact_size_bytes": None, "capacity_decision": "PENDING_REVIEW"},
        "synthetic_SHAP_shapes": shapes, "synthetic_SHAP_metadata": shap_meta, "synthetic_LIME_metadata": lime_meta, "synthetic_plot_evidence": plots,
        "synthetic_SHAP_additivity_limit": "Native callback/log reports additivity PASS. Exported numeric arrays omit model predictions; independent recomputation would require deserialization. No pickle was loaded.",
        "startup_warning_logs": warning_logs, "startup_hook": frozen_startup,
        "notebook": {"code_cells": len(code), "execution_outputs_present": any(cell.get("outputs") for cell in notebook["cells"]),
                     "shipped_bytes_unchanged": byte["exact_previous_preparation_notebook_and_helpers"], "manual_portability_patch_needed": False,
                     "target_execution_corroborated_by_logs": True, "provider_version_association_independently_verified": False,
                     "provider_restart_independently_verified": False, "operator_fresh_session_attestation_path": "USER_SUPPLIED_REVISED_CONTEXT.json"},
        "preserved_readiness_status": readiness["status"], "remaining_preflight_checks": failed,
        "scientific_release_status": "PENDING", "official_training_or_heldout_scoring_performed_by_audit": False,
        "official_experiments_established_by_export": False, "READY_FOR_OFFICIAL_RELEASE_REVIEW": False}
    save(output, report)
    print(json.dumps({"status": report["status"], "checks": len(checks), "failures": [value for value in checks if value["status"] != "PASS"],
                      "regression": report["regression"], "readiness": report["preserved_readiness_status"],
                      "remaining_preflight_checks": failed, "official_execution_performed": False}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=AUDIT / "REVISED_ARTIFACT_SEMANTIC_REPORT_VERIFIED.json")
    main(parser.parse_args().output)
