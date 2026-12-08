"""Cross-check exported M5 claims without fitting, scoring or unpickling a model."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from email.parser import BytesParser
import hashlib
import json
from pathlib import Path
import re
import tomllib
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.tags import cpython_tags, compatible_tags
from packaging.utils import canonicalize_name, parse_wheel_filename

AUDIT = Path(__file__).resolve().parent
EXPORT = AUDIT / "original_export"
SOURCE = AUDIT / "approved_source_root"
RUN_ID = "m5_20261125T060904805353Z_a50cfefb4a22"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load(path):
    def unique(pairs):
        d = {}
        for k, v in pairs:
            if k in d:
                raise ValueError("Duplicate JSON key: " + k)
            d[k] = v
        return d
    return json.loads(Path(path).read_text(), object_pairs_hook=unique)


def save(path, value):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def inventory(items):
    return {canonicalize_name(x["name"]): x["version"] for x in items}


def parse_mem(text):
    return {k: int(v) for k, v in re.findall(r"^(\w+):\s+(\d+)\s+kB$", text, re.M)}


def main(output):
    checks = []
    def check(name, condition, details):
        checks.append({"check": name, "status": "PASS" if condition else "FAIL", "details": details})

    base = load(AUDIT / "artifact_integrity_base.json")
    readiness = load(AUDIT / "original_download_metadata/M5_KAGGLE_READINESS.json")
    preflight = load(EXPORT / "evidence/M5_PREFLIGHT_CHECKS.json")
    env = load(EXPORT / "evidence/environment.json")
    replay = load(EXPORT / "evidence/environment_replay.json")
    wheel_manifest = load(EXPORT / "environment/wheelhouse_manifest.json")
    expected = {k: v["version"] for k, v in wheel_manifest["wheels"].items()}
    root_name = "uet-diabetes-research"
    full = dict(expected, **{root_name: "0.3.0"})
    check("independent_byte_audit", base["status"] == "PASS", "artifact_integrity_base.json")

    # Use the exported TARGET marker environment, never the auditing Mac's defaults.
    inspected = {kind: load(EXPORT / f"environment/pip-inspect-{kind}.json") for kind in ["resolution", "frozen"]}
    target = dict(inspected["frozen"]["environment"], extra="")
    check("target_marker_environment", target["python_full_version"] == "3.13.18" and target["sys_platform"] == "linux"
          and target["platform_machine"] == "x86_64", target)
    lock_text = (EXPORT / "environment/requirements-kaggle.lock").read_text()
    lock = {}
    for line in lock_text.splitlines():
        m = re.fullmatch(r"([a-z0-9-]+)==([^\s]+) --hash=sha256:([0-9a-f]{64})", line)
        if not m or m[1] in lock:
            raise ValueError("Malformed or duplicate hashed requirement")
        lock[m[1]] = {"version": m[2], "sha256": m[3]}
    check("lock_wheel_manifest_match", lock == {k: {"version": v["version"], "sha256": v["sha256"]}
          for k, v in wheel_manifest["wheels"].items()}, {"count": len(lock), "lock_sha256": sha(EXPORT / "environment/requirements-kaggle.lock")})
    resolved_txt = dict(line.split("==", 1) for line in (EXPORT / "environment/requirements-resolved.txt").read_text().splitlines())
    check("resolved_requirements_equal_lock", resolved_txt == expected, len(resolved_txt))
    check("reported_replay_and_environment_inventories", replay["resolved_packages"] == replay["replayed_packages"] == expected
          and {canonicalize_name(k): v for k, v in env["all_distributions"].items()} == full,
          {"dependencies": len(expected), "root_version": "0.3.0"})
    for kind, data in inspected.items():
        versions = {canonicalize_name(i["metadata"]["name"]): i["metadata"]["version"] for i in data["installed"]}
        check("pip_inspect_inventory_" + kind, versions == full and data["pip_version"] == "26.3", len(versions))
        frozen_lines = (EXPORT / f"environment/pip-freeze-{kind}.txt").read_text().splitlines()
        frozen_versions = {canonicalize_name(s.split("==", 1)[0]): s.split("==", 1)[1] for s in frozen_lines
                           if "==" in s and not s.startswith("#")}
        check("pip_freeze_inventory_" + kind, frozen_versions == expected and any(s.startswith("-e ") for s in frozen_lines), len(frozen_versions))

    platforms = [f"manylinux_2_{minor}_x86_64" for minor in range(39, 4, -1)] + ["manylinux2014_x86_64", "manylinux2010_x86_64", "manylinux1_x86_64", "linux_x86_64"]
    tags = set(cpython_tags((3, 13), ["cp313"], platforms)) | set(compatible_tags((3, 13), "cp313", platforms))
    wheel_details = {}
    dependency_edges = []
    for name, item in wheel_manifest["wheels"].items():
        path = EXPORT / "environment/wheelhouse" / item["filename"]
        parsed_name, version, _, wheel_tags = parse_wheel_filename(path.name)
        with zipfile.ZipFile(path) as z:
            metadata_names = [n for n in z.namelist() if n.endswith(".dist-info/METADATA") and n.count("/") == 1]
            if len(metadata_names) != 1:
                raise ValueError("Ambiguous wheel METADATA")
            meta = BytesParser().parsebytes(z.read(metadata_names[0]))
        requires_python = meta.get("Requires-Python", "")
        ok = (canonicalize_name(meta["Name"]) == canonicalize_name(parsed_name) == name
              and meta["Version"] == str(version) == expected[name] and bool(tags & wheel_tags)
              and SpecifierSet(requires_python).contains(target["python_full_version"]))
        check("wheel_metadata_and_target_tags:" + name, ok, {"requires_python": requires_python, "tag_match": bool(tags & wheel_tags)})
        requirements = meta.get_all("Requires-Dist", [])
        for raw in requirements:
            req = Requirement(raw)
            active = req.marker is None or req.marker.evaluate(target)
            actual = expected.get(canonicalize_name(req.name))
            satisfied = not active or (actual is not None and req.specifier.contains(actual))
            dependency_edges.append({"from": name, "requirement": raw, "active_default_extra": active, "installed": actual, "satisfied": satisfied})
        wheel_details[name] = {"version": meta["Version"], "requires_python": requires_python, "requires_dist": requirements,
                               "provides_extra": meta.get_all("Provides-Extra", []), "sha256": item["sha256"]}
    check("target_default_dependency_closure", all(x["satisfied"] for x in dependency_edges), len(dependency_edges))
    project = tomllib.loads((SOURCE / "pyproject.toml").read_text())["project"]
    root_requirements = (SOURCE / "research/lead_modeling/a4_a5/requirements.txt").read_text().splitlines()
    root_requirements += project["optional-dependencies"]["dev"] + project["optional-dependencies"]["explain"]
    root_bounds = []
    for text in root_requirements:
        if not text.strip() or text.startswith("#"):
            continue
        req = Requirement(text)
        actual = expected.get(canonicalize_name(req.name))
        root_bounds.append({"requirement": text, "installed": actual, "satisfied": actual is not None and req.specifier.contains(actual)})
    check("root_dev_explain_requirements", all(x["satisfied"] for x in root_bounds), root_bounds)
    check("reported_environment_subchecks", env["status"] == "PASS" and all(x["status"] == "PASS" for x in env["checks"]), len(env["checks"]))

    commands = {}
    for path in sorted((EXPORT / "evidence").glob("*.command.json")):
        d = load(path)
        commands[path.stem.removesuffix(".command")] = d
    check("all_indexed_command_returns_zero", all(d["returncode"] == 0 for d in commands.values()), len(commands))
    for label in ["resolved_package_list", "replayed_package_list", "final_package_inventory"]:
        check("command_inventory:" + label, inventory(json.loads(commands[label]["stdout"])) == full, "evidence/" + label + ".command.json")
    for action in ["source", "environment", "gate", "dataset", "compatibility", "plan", "source_final"]:
        log = commands[action + "_verification"]
        check("helper_stdout_matches_artifact:" + action, json.loads(log["stdout"]) == load(EXPORT / f"evidence/{action}.json"), action)
    check("offline_replay_command_enforces_hashes", all(x in commands["offline_hashed_replay"]["command"]
          for x in ["--no-index", "--require-hashes"]), commands["offline_hashed_replay"]["command"])
    check("both_venvs_created_without_pip", "--without-pip" in commands["create_resolution_venv_without_pip"]["command"]
          and "--without-pip" in commands["create_replay_venv"]["command"], "Raw command evidence; bootstrap installation provenance is incomplete")
    check("pip_check_actual_stdout", "No broken requirements found" in commands["frozen_pip_check"]["stdout"], commands["frozen_pip_check"]["stdout"].strip())

    xml = ET.parse(EXPORT / "evidence/regression.xml").getroot()
    cases = xml.findall(".//testcase")
    suites = xml.findall("testsuite") if xml.tag != "testsuite" else [xml]
    counts = {k: sum(int(s.attrib[k]) for s in suites) for k in ["tests", "failures", "errors", "skipped"]}
    check("regression_actual_xml_and_command", counts == {"tests": 295, "failures": 0, "errors": 0, "skipped": 0}
          and len(cases) == 295 and not xml.findall(".//failure") and not xml.findall(".//error") and not xml.findall(".//skipped")
          and "295 passed" in commands["v3_regression"]["stdout"], counts)
    regression = dict(counts, suite_seconds=sum(float(s.attrib["time"]) for s in suites), timestamp=suites[0].attrib["timestamp"],
                      hostname=suites[0].attrib["hostname"], testcase_seconds=sum(float(c.attrib.get("time", 0)) for c in cases))

    source_manifest = load(EXPORT / "preparation/source_snapshot_manifest.json")
    gate = load(EXPORT / "evidence/gate.json")
    amendments_path = SOURCE / "research/lead_modeling/a4_a5/config/PROTOCOL_AMENDMENTS_V3.json"
    amendments = load(amendments_path)
    check("gate_source_and_decision", gate["amendments_sha256"] == sha(amendments_path)
          and gate["protocol_sha256"] == sha(SOURCE / "research/lead_modeling/a4_a5/config/A2_protocol_v3.yaml")
          and gate["release_decision"] == amendments["decisions"]["official_run_release"]
          and gate["gate_enforced"] is True and gate["official_execution_authorized"] is False
          and gate["release_decision"]["status"] == "PENDING", gate["release_decision"])
    live = load(EXPORT / "evidence/live_source.json")
    raw_refs = dict(line.split()[::-1] for line in commands["origin_main_lookup"]["stdout"].splitlines())
    check("actual_pinned_Hung_ref_match", raw_refs.get("refs/heads/Hưng") == live["live_source_ref_head"] == base["source_commit"]
          and raw_refs.get("refs/heads/main") == live["live_origin_main"], raw_refs)
    ds = load(EXPORT / "evidence/dataset.json")
    cli_text = commands["canonical_shared_split_cli"]["stdout"]
    cli, cli_end = json.JSONDecoder().raw_decode(cli_text)
    check("dataset_report_matches_cli", cli == ds["verification"] and cli_text[cli_end:].strip() == "SHARED SPLIT FULL VERIFICATION PASSED",
          {"shape": ds["verification"]["shape"], "split_counts": ds["split_counts"]})
    check("canonical_inputs_locked", ds["verification"]["csv_sha256"] == "19f367e3e3350768f0c144c5d73ee5b355f67a57eaaa86ca7bd8aec594d8b1d0"
          and ds["verification"]["archive_sha256"] == sha(SOURCE / "shared_splits/shared_split_indices.npz")
          and ds["verification"]["input_manifest_sha256"] == sha(SOURCE / "shared_splits/shared_split_manifest.json")
          and ds["verification"]["cross_split_overlap"] == 0 and ds["verification"]["full_coverage"] is True
          and ds["verification"]["verified_B_v9_recipe_and_order"] is True, ds["verification"]["recipe"])

    synthetic = EXPORT / "SYNTHETIC_ONLY_compatibility"
    shap_meta = load(synthetic / "SYNTHETIC_ONLY_SHAP/shap_metadata.json")
    lime_meta = load(synthetic / "SYNTHETIC_ONLY_LIME/lime_metadata.json")
    arrays = {}
    with np.load(synthetic / "SYNTHETIC_ONLY_SHAP/shap_attributions.npz", allow_pickle=False) as z:
        for name in z.files:
            a = z[name]
            arrays[name] = {"shape": list(a.shape), "dtype": str(a.dtype), "finite": bool(np.isfinite(a).all()) if a.dtype.kind in "fiu" else None}
    check("synthetic_shap_arrays", arrays["values"]["shape"] == [4, 21] and arrays["base_values"]["shape"] == [4]
          and arrays["data"]["shape"] == [4, 21] and all(x["finite"] is not False for x in arrays.values())
          and shap_meta["status"] == "COMPLETED", arrays)
    with np.load(synthetic / "SYNTHETIC_ONLY_SHAP/shap_selected_source_rows.npz", allow_pickle=False) as z:
        selected = {k: z[k].tolist() for k in z.files}
    check("synthetic_shap_source_ID_namespace", shap_meta["a4_run_id"] == "SYNTHETIC_M5_COMPATIBILITY"
          and shap_meta["explained_source_row_indices"] == [96, 99, 100, 102]
          and shap_meta["background_source_row_indices"] == [8, 18, 48, 62, 68, 69, 72, 90], selected)
    plots = []
    for p in sorted(synthetic.rglob("*.png")):
        raw = p.read_bytes()
        ok = raw.startswith(b"\x89PNG\r\n\x1a\n") and len(raw) > 100 and b"IEND" in raw[-20:]
        plots.append({"path": str(p.relative_to(EXPORT)), "bytes": len(raw), "png_signature_and_end_valid": ok})
    check("synthetic_plot_files_complete", len(plots) == 6 and all(x["png_signature_and_end_valid"] for x in plots), plots)
    lime_cases = lime_meta["cases"]
    check("synthetic_lime_cases_and_html", set(lime_cases) == {"TP", "FP", "FN"}
          and all((synthetic / f"SYNTHETIC_ONLY_LIME/lime_{k}.html").stat().st_size > 100 for k in lime_cases), list(lime_cases))
    check("synthetic_lime_numeric_and_training_namespace", lime_meta["a4_run_id"] == "SYNTHETIC_M5_COMPATIBILITY" and lime_meta["background_rows"] == 96
          and np.array_equal(np.load(synthetic / "SYNTHETIC_ONLY_LIME/lime_training_source_indices.npy", allow_pickle=False), np.arange(96))
          and all(np.isfinite(case["local_surrogate_score"]) and np.isfinite(case["local_prediction"]).all()
                  and np.isfinite([weight for _, weight in case["local_weights"]]).all()
                  and case["source_row_index"] == 96 + case["test_position"] for case in lime_cases.values()),
          {"background_rows": lime_meta["background_rows"], "num_samples": lime_meta["num_samples_per_case"]})
    compatibility = load(EXPORT / "evidence/compatibility.json")
    check("actual_synthetic_compatibility_reports", compatibility["status"] == "PASS" and all(x["status"] == "PASS" for x in compatibility["checks"])
          and compatibility["canonical_dataset_read_or_fitted"] is False, compatibility["checks"])

    plan = load(EXPORT / "evidence/plan.json")
    forbidden_flags = {"--quick", "--demo", "--allow-smoke", "--approved-final"}
    check("official_templates_prepared_only", plan["status"] == "PREPARED_NOT_EXECUTED" and not forbidden_flags.intersection(plan["a4_command"] + plan["a5_command"])
          and all(not any(Path(str(arg)).name in {"run_a4.py", "run_a5.py", "diabetes-a4", "diabetes-a5"}
              for arg in d["command"]) for d in commands.values()), {"a4": plan["a4_command"], "a5": plan["a5_command"]})
    observed_notebook = load(EXPORT / "preparation/M5_Kaggle_Preparation.ipynb")
    notebook_code = ["".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in observed_notebook["cells"] if c["cell_type"] == "code"]

    # Standalone later evidence is corroborated, not retroactively inserted into the original ZIP.
    original_resource = Path("/Users/humanormal/Downloads/M5_CELL13_RESOURCE_EVIDENCE.json")
    raw = original_resource.read_bytes()
    resource = load(original_resource)
    mem = parse_mem(resource["memory_info"])
    env_mem = parse_mem(env["memory_info"])
    resource_copy = AUDIT / "original_download_metadata/M5_CELL13_RESOURCE_EVIDENCE.json"
    if not resource_copy.exists():
        with resource_copy.open("xb") as f:
            f.write(raw)
    if resource_copy.read_bytes() != raw:
        raise ValueError("Supplementary evidence copy differs")
    resource_checks = {
        "bytes_match_user_report": len(raw) == 2518,
        "run_id_matches_original_inventory_and_readiness": resource["run_id"] == readiness["run_id"] == preflight["run_id"] == RUN_ID,
        "platform_matches_original_environment": resource["platform"] == env["platform"],
        "host_cpu_count_matches": resource["cpu_count"] == env["cpu_count"] == 4,
        "host_MemTotal_matches": mem["MemTotal"] == env_mem["MemTotal"] == 32869296,
        "dynamic_memory_values_sane": 0 < mem["MemAvailable"] <= mem["MemTotal"] and 0 <= mem["MemFree"] <= mem["MemTotal"],
        "disk_values_sane": 0 < resource["disk_free_bytes"] <= resource["disk_total_bytes"],
        "release_still_pending": resource["official_execution_authorized"] is False and resource["scientific_release_status"] == "PENDING",
        "recorded_after_original_verification": datetime.fromisoformat(resource["recorded_at_utc"]) > datetime.fromisoformat(env["completed_at_utc"]),
        "context_remains_null": all(v is None for v in resource["kaggle_context"].values()),
    }
    check("supplementary_resource_json_crosscheck", all(resource_checks.values()), resource_checks)
    supplement = {"status": "PASS" if all(resource_checks.values()) else "FAIL", "original_path": str(original_resource),
        "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw), "recorded_at_utc": resource["recorded_at_utc"],
        "run_id": resource["run_id"], "scope": resource["scope"], "checks": resource_checks,
        "host_cpu_count": resource["cpu_count"], "host_memory_kB": {k: mem[k] for k in ["MemTotal", "MemFree", "MemAvailable", "SwapTotal"]},
        "disk_total_bytes": resource["disk_total_bytes"], "disk_free_bytes": resource["disk_free_bytes"],
        "runtime_type": resource["runtime_identity"]["KAGGLE_KERNEL_RUN_TYPE"],
        "kaggle_context": resource["kaggle_context"], "cgroup_limits": "NOT_RECORDED", "cpu_quota": "NOT_RECORDED", "output_quota": "NOT_RECORDED",
        "previous_user_reported_MemAvailable_kB": 31403428, "verified_MemAvailable_kB": mem["MemAvailable"],
        "provenance_limit": "Run ID, static host fields and timing corroborate the earlier export. This standalone JSON was not indexed by its immutable ZIP and does not establish a Kaggle session/version identity."}
    supplement_output = AUDIT / "supplementary_resource_audit.json"
    if not supplement_output.exists():
        save(supplement_output, supplement)

    warnings = [{"path": "evidence/" + k + ".command.json", "stderr": v["stderr"], "returncode": v["returncode"]}
                for k, v in commands.items() if "wrapt" in v.get("stderr", "")]
    report = {"status": "PASS" if all(x["status"] == "PASS" for x in checks) else "FAIL",
        "scope": "INDEPENDENT_ARTIFACT_AUDIT; SOFTWARE AND SYNTHETIC EVIDENCE ONLY", "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_id": RUN_ID, "byte_integrity": {k: v for k, v in base.items() if k not in ["extracted_artifact_sha256", "wheels"]},
        "checks": checks, "wheel_metadata": wheel_details, "target_dependency_edges": dependency_edges,
        "regression": regression, "supplementary_resource": supplement,
        "synthetic_SHAP_additivity_evidence": "Verified helper checks predictions against base+sum(values); command returned zero. Raw saved NPZ lacks model probabilities, so independent recomputation from exported numeric arrays alone is unavailable. No joblib model was deserialized.",
        "synthetic_SHAP_metadata": shap_meta, "synthetic_LIME_metadata": lime_meta,
        "warnings": warnings, "command_runtimes": {k: {"elapsed_seconds": v.get("elapsed_seconds"), "returncode": v["returncode"]} for k, v in commands.items()},
        "original_notebook_provenance": {"code_cells": len(notebook_code), "executed_outputs_present": any(c.get("outputs") for c in observed_notebook["cells"]),
            "integrates_without_pip": any("--without-pip" in c for c in notebook_code), "integrates_base64_transport": any("b64decode" in c for c in notebook_code),
            "limitation": "Exported notebook is the unpatched 12-cell template. Manual driver/bootstrap and initial failure history are incomplete in the export."},
        "original_readiness_status": readiness["status"], "original_failed_checks": readiness["preflight_blockers"],
        "scientific_release_status": "PENDING", "clean_session_reproducibility_established": False,
        "official_training_or_heldout_scoring_performed_by_audit": False}
    save(output, report)
    print(json.dumps({"status": report["status"], "checks": len(checks), "failures": [x for x in checks if x["status"] != "PASS"],
                      "supplementary_resource": supplement, "warning_commands": len(warnings)}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=AUDIT / "artifact_semantic_findings.json")
    main(parser.parse_args().output)
