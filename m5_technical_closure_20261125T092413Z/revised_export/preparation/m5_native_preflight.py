"""M5 verification and command preparation. No official runner is invoked here.

Compatibility fits use only data constructed inside synthetic_compatibility().
The canonical CSV is read exclusively by dataset verification.
"""
from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
import hashlib
import importlib
import importlib.metadata as metadata
import io
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def write_once(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")


def use_source(root):
    root = Path(root).resolve()
    sys.path.insert(0, str(root / "src"))
    package = importlib.import_module("diabetes_research")
    if Path(package.__file__).resolve().parent != root / "src" / "diabetes_research":
        raise ValueError("Imported package is outside the verified full repository")
    return root


def check_call(name, operation):
    try:
        return {"check": name, "status": "PASS", "details": operation()}
    except Exception as exc:
        return {"check": name, "status": "FAIL", "error_type": type(exc).__name__,
                "error": str(exc)}


def verify_source(root, manifest_path):
    root = use_source(root)
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    expected = manifest["tracked_file_hashes"]
    if not expected or not (root / "pyproject.toml").is_file():
        raise ValueError("A complete repository snapshot is required")
    actual = {}
    for name, expected_hash in expected.items():
        path = (root / name).resolve()
        if root not in path.parents or not path.is_file() or (root / name).is_symlink():
            raise ValueError(f"Missing or unsafe source asset: {name}")
        actual[name] = digest(path)
        if actual[name] != expected_hash:
            raise ValueError(f"Source checksum mismatch: {name}")
    from diabetes_research.provenance import source_identity
    identity = source_identity()
    if identity["source_files_sha256"] != manifest["native_source_files_sha256"]:
        raise ValueError("Native V3 source identity differs from the reviewed snapshot")
    inventory_hash = hashlib.sha256(json.dumps(actual, sort_keys=True,
                                separators=(",", ":")).encode()).hexdigest()
    if inventory_hash != manifest["tracked_files_sha256"]:
        raise ValueError("Full root repository inventory differs")
    return {"status": "PASS", "candidate_commit": manifest["candidate_commit"],
            "candidate_tree": manifest["candidate_tree"], "tracked_files": len(actual),
            "tracked_files_sha256": inventory_hash, "source_identity": identity,
            "manifest_sha256": digest(manifest_path),
            "identity_basis": "Full Git-archive bytes and native file hashes; archive has no .git"}


def read_pins(path):
    pins = {}
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            name, version = line.split("==", 1)
            pins[name] = version
    return pins


def environment(root, constraints_path, target):
    root = use_source(root)
    from packaging.requirements import Requirement
    from packaging.specifiers import SpecifierSet
    from diabetes_research.core import versions
    pins = read_pins(constraints_path)
    installed = {dist.metadata["Name"]: dist.version for dist in metadata.distributions()}
    checks = []
    for name, expected in pins.items():
        def verify_pin(name=name, expected=expected):
            actual = metadata.version(name)
            if actual != expected:
                raise ValueError(f"Expected {expected}, installed {actual}")
            return actual
        checks.append(check_call(f"exact_version:{name}", verify_pin))
    imports = {"numpy": "numpy", "pandas": "pandas", "scikit-learn": "sklearn",
               "xgboost": "xgboost", "scipy": "scipy", "matplotlib": "matplotlib",
               "joblib": "joblib", "PyYAML": "yaml", "nbformat": "nbformat",
               "pytest": "pytest", "shap": "shap", "lime": "lime.lime_tabular"}
    for name, module_name in imports.items():
        def verify_import(name=name, module_name=module_name):
            module = importlib.import_module(module_name)
            return {"version": metadata.version(name), "module_file": str(module.__file__)}
        checks.append(check_call(f"import:{name}", verify_import))
    # Check the actual merged dependency definitions, including both optional extras.
    import tomllib
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    definitions = (root / "research/lead_modeling/a4_a5/requirements.txt").read_text().splitlines()
    definitions += project["optional-dependencies"]["dev"]
    definitions += project["optional-dependencies"]["explain"]
    for text in definitions:
        if not text.strip() or text.startswith("#"):
            continue
        requirement = Requirement(text)
        def verify_bound(requirement=requirement):
            actual = metadata.version(requirement.name)
            if not requirement.specifier.contains(actual, prereleases=False):
                raise ValueError(f"{actual} does not satisfy {requirement}")
            return actual
        checks.append(check_call(f"merged_requirement:{requirement.name}", verify_bound))
    python_ok = SpecifierSet(project["requires-python"]).contains(platform.python_version())
    checks.append({"check": "merged_python_requirement", "status": "PASS" if python_ok else "FAIL",
                   "details": {"installed": platform.python_version(),
                               "required": project["requires-python"]}})
    target_ok = target == "local" or (platform.system() == "Linux" and platform.machine() == "x86_64")
    checks.append({"check": "target_platform", "status": "PASS" if target_ok else "FAIL",
                   "details": {"requested": target, "system": platform.system(),
                               "architecture": platform.machine()}})
    dependency_check = subprocess.run([sys.executable, "-m", "pip", "check"],
                                     text=True, capture_output=True, check=False)
    checks.append({"check": "pip_check", "status": "PASS" if dependency_check.returncode == 0 else "FAIL",
                   "details": {"returncode": dependency_check.returncode,
                               "stdout": dependency_check.stdout, "stderr": dependency_check.stderr}})
    sklearn_info = io.StringIO()
    with contextlib.redirect_stdout(sklearn_info):
        importlib.import_module("sklearn").show_versions()
    memory = None
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        memory = meminfo.read_text(encoding="utf-8")
    import xgboost
    return {"status": "PASS" if all(c["status"] == "PASS" for c in checks) else "BLOCKED",
            "scope": "PREFLIGHT_ONLY", "checks": checks, "versions": versions(),
            "all_distributions": installed, "python_executable": sys.executable,
            "python_full_version": sys.version, "python_executable_sha256": digest(sys.executable),
            "platform": platform.platform(), "cpu_count": os.cpu_count(), "memory_info": memory,
            "disk_free_bytes": shutil.disk_usage(root).free,
            "xgboost_build_info": xgboost.build_info(), "sklearn_show_versions": sklearn_info.getvalue(),
            "core_constraints_sha256": digest(constraints_path),
            "official_a4_or_a5_executed": False}


def dataset(root, csv_path):
    use_source(root)
    from diabetes_research.shared_splits import verify_shared_split, CANONICAL_COUNTS
    splits, evidence = verify_shared_split(csv_path)
    actual_counts = {name: len(indices) for name, indices in splits.items()}
    expected_counts = {"train": 177576, "validation": 38052, "test": 38052}
    if actual_counts != expected_counts or CANONICAL_COUNTS != expected_counts:
        raise ValueError("Canonical original-row split counts differ")
    if (evidence["csv_sha256"] != "19f367e3e3350768f0c144c5d73ee5b355f67a57eaaa86ca7bd8aec594d8b1d0"
            or evidence["archive_sha256"] != "26f95eee418ae5510ce7e2f27369f02cf3385104dadb0b327715ef924c11bae3"
            or evidence["cross_split_overlap"] != 0 or evidence["full_coverage"] is not True
            or evidence["verified_B_v9_recipe_and_order"] is not True):
        raise ValueError("Verifier output differs from the externally locked M5 input contract")
    return {"status": "PASS", "scope": "DATASET_AND_SPLIT_VERIFICATION_ONLY",
            "dataset_path": str(Path(csv_path).resolve()), "split_counts": actual_counts,
            "verification": evidence, "official_training_or_heldout_scoring": False}


def gate(root):
    use_source(root)
    import yaml
    from diabetes_research.paths import AMENDMENTS_PATH, PROTOCOL_PATH
    from diabetes_research.provenance import require_official_release, validate_protocol
    validate_protocol(yaml.safe_load(PROTOCOL_PATH.read_bytes()))
    amendments = json.loads(AMENDMENTS_PATH.read_text(encoding="utf-8"))
    decision = amendments["decisions"]["official_run_release"]
    status = decision.get("status")
    try:
        require_official_release()
    except ValueError as exc:
        if status != "PENDING" or "Official evaluation authorization remains PENDING" not in str(exc):
            raise
        outcome = {"status": "PASS", "gate_enforced": True,
                   "official_execution_authorized": False, "gate_message": str(exc)}
    else:
        if status != "APPROVED":
            raise ValueError("Release gate accepted an unapproved amendment")
        outcome = {"status": "PASS", "gate_enforced": True, "official_execution_authorized": True}
    return {**outcome, "release_decision": decision, "protocol_sha256": digest(PROTOCOL_PATH),
            "amendments_sha256": digest(AMENDMENTS_PATH), "test_exposure": amendments["test_exposure"],
            "authorization_changed": False, "official_a4_or_a5_executed": False}


def synthetic_compatibility(root, output_root):
    use_source(root)
    import numpy as np
    import pandas as pd
    import joblib
    import xgboost
    from sklearn.base import clone
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from diabetes_research.modeling import make_primary_pipeline
    from diabetes_research.provenance import source_identity
    from diabetes_research.analysis import plot_shap, plot_lime
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=False)
    before = source_identity()["source_files_sha256"]
    columns = ["HighBP", "HighChol", "CholCheck", "BMI", "Smoker", "Stroke",
               "HeartDiseaseorAttack", "PhysActivity", "Fruits", "Veggies", "HvyAlcoholConsump",
               "AnyHealthcare", "NoDocbcCost", "GenHlth", "MentHlth", "PhysHlth", "DiffWalk",
               "Sex", "Age", "Education", "Income"]
    rng = np.random.default_rng(42)
    values = {name: rng.integers(0, 2, size=104) for name in columns}
    for name, low, high in [("BMI", 18, 45), ("GenHlth", 1, 6), ("MentHlth", 0, 31),
                            ("PhysHlth", 0, 31), ("Age", 1, 14), ("Education", 1, 7), ("Income", 1, 9)]:
        values[name] = rng.integers(low, high, size=104)
    X = pd.DataFrame(values, columns=columns).astype(float)
    y = rng.integers(0, 2, size=104)
    y[0], y[1], y[96], y[97] = 0, 1, 0, 1
    train, examples = X.iloc[:96].copy(), X.iloc[96:].copy()
    train_ids, example_ids = np.arange(96), np.arange(96, 104)
    model = make_primary_pipeline({"n_estimators": 8, "max_depth": 2, "n_jobs": 2,
                                   "random_state": 42}, k=10)
    state = {}

    def core_check():
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        scores = cross_val_predict(clone(model), train, y[:96], cv=cv, method="predict_proba")
        if scores.shape != (96, 2) or not np.isfinite(scores).all():
            raise ValueError("Synthetic sklearn CV returned invalid probabilities")
        model.fit(train, y[:96])
        if not isinstance(model.named_steps["model"].core_, xgboost.XGBClassifier):
            raise ValueError("Native XGBoost estimator is required")
        if model.named_steps["selection"].get_support().sum() != 10:
            raise ValueError("Synthetic selector failed the exact top-k compatibility check")
        probabilities = model.predict_proba(examples)
        model_path = output_root / "SYNTHETIC_ONLY_model.joblib"
        joblib.dump(model, model_path)
        recovered = joblib.load(model_path)  # Only this newly constructed trusted toy pickle.
        if not np.array_equal(probabilities, recovered.predict_proba(examples)):
            raise ValueError("Synthetic serialization changed model probabilities")
        state["probabilities"] = probabilities[:, 1]
        return {"synthetic_training_rows": 96, "synthetic_explanation_rows": 8,
                "synthetic_cv_folds": 3, "toy_trees": 8, "native_xgboost": True,
                "clone_cv_selector_serialization": "PASS"}

    checks = [check_call("synthetic_xgboost_sklearn_joblib", core_check)]
    if checks[0]["status"] == "PASS":
        def shap_check():
            directory = output_root / "SYNTHETIC_ONLY_SHAP"
            directory.mkdir(exist_ok=False)
            plot_shap(model, train, examples, directory, n=4, background_n=8,
                      chunk_size=2, prediction_batch_size=64,
                      source_train_indices=train_ids, source_test_indices=example_ids,
                      a4_run_id="SYNTHETIC_M5_COMPATIBILITY", final_model_id="toy_pipeline")
            info = json.loads((directory / "shap_metadata.json").read_text())
            if info.get("status") != "COMPLETED":
                raise ValueError("Synthetic SHAP did not complete")
            with np.load(directory / "shap_attributions.npz", allow_pickle=False) as artifact:
                positions = np.asarray(info["explained_test_positions"])
                reconstructed = artifact["base_values"] + artifact["values"].sum(axis=1)
                if not np.allclose(reconstructed, state["probabilities"][positions], atol=1e-5, rtol=1e-5):
                    raise ValueError("Synthetic SHAP positive-probability additivity failed")
            return {"version": metadata.version("shap"), "algorithm": "permutation",
                    "plots_and_additivity": "PASS", "budgets_scope": "synthetic compatibility only"}

        def lime_check():
            directory = output_root / "SYNTHETIC_ONLY_LIME"
            directory.mkdir(exist_ok=False)
            probabilities = state["probabilities"]
            predicted = probabilities >= 0.5
            truth = y[96:] == 1
            chosen = {}
            for name, mask in [("TP", truth & predicted), ("FP", ~truth & predicted),
                               ("FN", truth & ~predicted)]:
                indices = np.flatnonzero(mask)
                if len(indices):
                    chosen[name] = int(indices[0])
            if not chosen:
                raise ValueError("Synthetic LIME fixture did not provide a case")
            plot_lime(model, train, examples, chosen, directory, num_samples=1000,
                      source_train_indices=train_ids, source_test_indices=example_ids,
                      a4_run_id="SYNTHETIC_M5_COMPATIBILITY", final_model_id="toy_pipeline")
            info = json.loads((directory / "lime_metadata.json").read_text())
            for name, case in info["cases"].items():
                if (not np.isfinite(case["local_surrogate_score"]) or
                        not (directory / f"lime_{name}.html").is_file() or
                        not (directory / f"lime_{name}.png").is_file()):
                    raise ValueError("Synthetic LIME output is incomplete or nonfinite")
            return {"version": metadata.version("lime"), "num_samples": 1000,
                    "synthetic_cases": list(chosen), "html_and_png": "PASS"}
        checks += [check_call("synthetic_SHAP_native_V3_callback", shap_check),
                   check_call("synthetic_LIME_native_V3_callback", lime_check)]
    else:
        checks += [{"check": name, "status": "FAIL", "error": "Synthetic core compatibility failed"}
                   for name in ["synthetic_SHAP_native_V3_callback", "synthetic_LIME_native_V3_callback"]]
    if before != source_identity()["source_files_sha256"]:
        raise ValueError("Source changed during compatibility checks")
    return {"status": "PASS" if all(c["status"] == "PASS" for c in checks) else "BLOCKED",
            "scope": "SYNTHETIC_COMPATIBILITY_ONLY", "checks": checks,
            "canonical_dataset_read_or_fitted": False, "official_a4_or_a5_executed": False,
            "official_SHAP_500_100_execution_established": False}


def execution_plan(root, data_path, work_root, manifest_path):
    root = use_source(root)
    snapshot = verify_source(root, manifest_path)
    work_root = Path(work_root).resolve()
    if not work_root.is_dir():
        raise ValueError("The unique preflight run root must already exist")
    stage_root = work_root / "official"
    suffix = snapshot["source_identity"]["source_files_sha256"][:12]
    a4_dir, a5_dir = stage_root / f"a4_v3_{suffix}", stage_root / f"a5_v3_{suffix}"
    if a4_dir.exists() or a5_dir.exists():
        raise FileExistsError("Reserved official output path already exists; use a new paired run root")
    data = str(Path(data_path).resolve())
    a4 = [sys.executable, str(root / "research/lead_modeling/a4_a5/scripts/run_a4.py"),
          "--data", data, "--output-dir", str(a4_dir), "--trials", "10", "--cv", "3",
          "--shared-split-indices", str(root / "shared_splits/shared_split_indices.npz"),
          "--shared-split-manifest", str(root / "shared_splits/shared_split_manifest.json")]
    a5 = [sys.executable, str(root / "research/lead_modeling/a4_a5/scripts/run_a5.py"),
          "--data", data, "--a4-dir", str(a4_dir), "--output-dir", str(a5_dir),
          "--bootstraps", "1000", "--shap", "--lime", "--shap-samples", "500",
          "--shap-background-samples", "100"]
    return {"status": "PREPARED_NOT_EXECUTED", "run_root": str(work_root),
            "working_directory": str(root), "a4_directory": str(a4_dir), "a5_directory": str(a5_dir),
            "a4_command": a4, "a5_command": a5, "source_identity": snapshot["source_identity"],
            "source_manifest_sha256": snapshot["manifest_sha256"], "authorization": gate(root),
            "official_a4_or_a5_executed": False,
            "execution_conditions": ["All Kaggle preflight checks passed and reviewed",
                "Separate scientific authorization recorded in a reviewed source release",
                "Native official release gate succeeds without modification",
                "Freeze this source and environment for both A4 and A5",
                "A4 completes before A5; retain all incomplete runs without overwriting"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["source", "environment", "dataset", "gate", "compatibility", "plan"])
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--constraints", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--work-root", type=Path)
    parser.add_argument("--target", choices=["local", "kaggle"], default="kaggle")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Evidence output already exists; use a new path")
    started = datetime.now(timezone.utc).isoformat()
    actions = {"source": lambda: verify_source(args.repo, args.manifest),
               "environment": lambda: environment(args.repo, args.constraints, args.target),
               "dataset": lambda: dataset(args.repo, args.data), "gate": lambda: gate(args.repo),
               "compatibility": lambda: synthetic_compatibility(args.repo, args.work_root),
               "plan": lambda: execution_plan(args.repo, args.data, args.work_root, args.manifest)}
    try:
        result = actions[args.action]()
    except Exception as exc:
        result = {"status": "FAIL", "error_type": type(exc).__name__, "error": str(exc),
                  "official_a4_or_a5_executed": False}
    result.update(action=args.action, started_at_utc=started,
                  completed_at_utc=datetime.now(timezone.utc).isoformat())
    write_once(args.output, result)
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
    if result["status"] not in ("PASS", "PREPARED_NOT_EXECUTED"):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
