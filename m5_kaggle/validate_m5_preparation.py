"""Validate M5 artifacts and refusal behavior without official command execution."""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


def import_file(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class PreparationChecks(unittest.TestCase):
    def test_notebook_schema_compilation_and_empty_outputs(self):
        import nbformat
        notebook = nbformat.read(PREP / "M5_Kaggle_Preparation.ipynb", as_version=4)
        nbformat.validate(notebook)
        code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
        self.assertEqual(len(code_cells), 12)
        for cell in code_cells:
            self.assertIsNone(cell.execution_count)
            self.assertEqual(cell.outputs, [])
            compile(cell.source, cell.id, "exec")
        for cell in code_cells:
            for node in ast.walk(ast.parse(cell.source)):
                if isinstance(node, ast.Assign) and any(
                        isinstance(target, ast.Name) and target.id == "LOCK_SCRIPT" for target in node.targets):
                    compile(ast.literal_eval(node.value), "LOCK_SCRIPT", "exec")
        self.assertEqual(notebook.metadata.m5.candidate_commit, MANIFEST["candidate_commit"])
        anchors = {}
        for cell in code_cells:
            for node in ast.parse(cell.source).body:
                if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                    name = node.targets[0].id
                    if name in {"EXPECTED_COMMIT", "ARCHIVE_NAME", "EXPECTED_ARCHIVE_SHA256",
                                "EXPECTED_MANIFEST_SHA256", "SUPPORT_HASHES"}:
                        anchors[name] = ast.literal_eval(node.value)
        self.assertEqual(anchors["EXPECTED_COMMIT"], MANIFEST["candidate_commit"])
        self.assertEqual(anchors["ARCHIVE_NAME"], MANIFEST["archive_filename"])
        self.assertEqual(anchors["EXPECTED_ARCHIVE_SHA256"], MANIFEST["archive_sha256"])
        self.assertEqual(anchors["EXPECTED_MANIFEST_SHA256"], sha(PREP / "source_snapshot_manifest.json"))
        for name, expected in anchors["SUPPORT_HASHES"].items():
            self.assertEqual(sha(PREP / name), expected)

    def test_preparation_refuses_both_official_entrypoints(self):
        # Execute only the guard function definition. The process stub cannot launch anything.
        function = next(node for node in ast.parse(NOTEBOOK["cells"][1]["source"]).body
                        if isinstance(node, ast.FunctionDef) and node.name == "capture")
        class DeniedProcess:
            TimeoutExpired = subprocess.TimeoutExpired
            @staticmethod
            def run(*args, **kwargs):
                raise AssertionError("Preparation attempted to launch a process")
        context = {"Path": Path, "subprocess": DeniedProcess, "RUN_ENV": {}, "COMMAND_RESULTS": {}}
        exec(compile(ast.Module(body=[function], type_ignores=[]), "guard_definition", "exec"), context)
        for name in ["run_a4.py", "run_a5.py"]:
            with self.assertRaisesRegex(RuntimeError, "only be printed"):
                context["capture"](["python", "/unexecuted/" + name], "refusal_test")

    def test_complete_root_inventory_and_native_identity(self):
        result = HELPER.verify_source(SOURCE, PREP / "source_snapshot_manifest.json")
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(result["tracked_files"], 62)
        self.assertTrue(MANIFEST["user_designated_candidate"])
        archive_path = PREP / MANIFEST["archive_filename"]
        self.assertEqual(sha(archive_path), MANIFEST["archive_sha256"])
        self.assertEqual(result["source_identity"]["source_files_sha256"], MANIFEST["native_source_files_sha256"])

    def test_tampered_manifest_fails_without_changing_source(self):
        altered = dict(MANIFEST)
        altered["tracked_file_hashes"] = dict(MANIFEST["tracked_file_hashes"])
        altered["tracked_file_hashes"]["README.md"] = "0" * 64
        path = FIXTURES / "tampered_manifest.json"
        path.write_text(json.dumps(altered))
        before = sha(SOURCE / "README.md")
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            HELPER.verify_source(SOURCE, path)
        self.assertEqual(sha(SOURCE / "README.md"), before)

    def test_native_gate_matches_source_decision_without_edits(self):
        amendment = SOURCE / "research/lead_modeling/a4_a5/config/PROTOCOL_AMENDMENTS_V3.json"
        before = sha(amendment)
        result = HELPER.gate(SOURCE)
        self.assertEqual(result["status"], "PASS")
        expected = MANIFEST["official_release_decision"]["status"]
        self.assertIn(expected, ["PENDING", "APPROVED"])
        self.assertEqual(result["release_decision"]["status"], expected)
        self.assertTrue(result["gate_enforced"])
        self.assertEqual(result["official_execution_authorized"], expected == "APPROVED")
        self.assertFalse(result["authorization_changed"])
        self.assertEqual(sha(amendment), before)

    def test_plan_only_and_existing_output_refusal(self):
        work = FIXTURES / "plan"
        work.mkdir()
        result = HELPER.execution_plan(SOURCE, DATA, work, PREP / "source_snapshot_manifest.json")
        self.assertEqual(result["status"], "PREPARED_NOT_EXECUTED")
        self.assertFalse(result["official_a4_or_a5_executed"])
        self.assertFalse(Path(result["a4_directory"]).exists())
        self.assertFalse(Path(result["a5_directory"]).exists())
        a4, a5 = result["a4_command"], result["a5_command"]
        self.assertEqual(a4[a4.index("--cv") + 1], "3")
        self.assertEqual(a4[a4.index("--trials") + 1], "10")
        self.assertEqual(a5[a5.index("--bootstraps") + 1], "1000")
        self.assertEqual(a5[a5.index("--shap-samples") + 1], "500")
        self.assertEqual(a5[a5.index("--shap-background-samples") + 1], "100")
        for option in ["--demo", "--quick", "--allow-smoke"]:
            self.assertNotIn(option, a4 + a5)
        Path(result["a4_directory"]).mkdir(parents=True)
        with self.assertRaises(FileExistsError):
            HELPER.execution_plan(SOURCE, DATA, work, PREP / "source_snapshot_manifest.json")

    def test_evidence_is_write_once(self):
        path = FIXTURES / "write_once.json"
        HELPER.write_once(path, {"status": "PREFLIGHT_ONLY"})
        with self.assertRaises(FileExistsError):
            HELPER.write_once(path, {"status": "OVERWRITE_ATTEMPT"})
        self.assertEqual(json.loads(path.read_text())["status"], "PREFLIGHT_ONLY")

    def test_builder_rejects_reverted_incomplete_main(self):
        output = FIXTURES / "rejected_main"
        with self.assertRaisesRegex(ValueError, "lacks complete V3 root assets"):
            BUILDER.build(GIT_REPO, "0e39f5c2fbdb007393597e9585ccb7a279ea35b0",
                          output, MANIFEST["git_observation"])
        self.assertFalse(output.exists())

    def test_hashed_lock_requires_complete_wheelhouse(self):
        # These are named byte fixtures for lock construction, not installable environments.
        script = None
        for cell in NOTEBOOK["cells"]:
            if cell["cell_type"] != "code":
                continue
            for node in ast.walk(ast.parse(cell["source"])):
                if isinstance(node, ast.Assign) and any(
                        isinstance(target, ast.Name) and target.id == "LOCK_SCRIPT" for target in node.targets):
                    script = ast.literal_eval(node.value)
        self.assertIsNotNone(script)
        wheels = FIXTURES / "named_wheel_fixtures"
        wheels.mkdir()
        wheel = wheels / "fixture_alpha-1.0-py3-none-any.whl"
        wheel.write_bytes(b"synthetic lock hash fixture; never installed")
        requirements = FIXTURES / "fixture_requirements.txt"
        requirements.write_text("fixture-alpha==1.0\n")
        lock, index = FIXTURES / "fixture.lock", FIXTURES / "fixture_wheels.json"
        completed = subprocess.run([sys.executable, "-c", script, str(wheels), str(requirements),
                                    str(lock), str(index)], text=True, capture_output=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("--hash=sha256:" + sha(wheel), lock.read_text())
        requirements.write_text("fixture-alpha==1.0\nfixture-missing==2.0\n")
        completed = subprocess.run([sys.executable, "-c", script, str(wheels), str(requirements),
                                    str(FIXTURES / "incomplete.lock"), str(FIXTURES / "incomplete.json")],
                                   text=True, capture_output=True)
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("incomplete", completed.stderr)
        self.assertFalse((FIXTURES / "incomplete.lock").exists())


def main():
    global PREP, SOURCE, GIT_REPO, DATA, MANIFEST, NOTEBOOK, HELPER, BUILDER, FIXTURES
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preparation", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--git-repo", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    PREP, SOURCE, GIT_REPO, DATA = map(Path.resolve,
                                      [args.preparation, args.source, args.git_repo, args.data])
    MANIFEST = json.loads((PREP / "source_snapshot_manifest.json").read_text())
    NOTEBOOK = json.loads((PREP / "M5_Kaggle_Preparation.ipynb").read_text())
    HELPER = import_file("m5_helper_validation", PREP / "m5_preflight.py")
    BUILDER = import_file("m5_builder_validation", PREP / "build_m5_bundle.py")
    FIXTURES = Path(tempfile.mkdtemp(prefix="uet-m5-safety-", dir="/private/tmp"))
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(PreparationChecks)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    evidence = {"status": "PASS" if result.wasSuccessful() else "FAIL",
                "scope": "M5_PREPARATION_SAFETY_AND_INTEGRITY_ONLY",
                "tests": result.testsRun, "failures": len(result.failures), "errors": len(result.errors),
                "candidate_commit": MANIFEST["candidate_commit"],
                "preparation_file_sha256": {name: sha(PREP / name) for name in
                    ["M5_Kaggle_Preparation.ipynb", "m5_preflight.py", "build_m5_bundle.py",
                     "validate_m5_preparation.py", "source_snapshot_manifest.json",
                     "requirements-kaggle-core.constraints.txt",
                     "requirements-kaggle-tools.constraints.txt"]},
                "official_a4_or_a5_executed": False,
                "actual_Kaggle_or_official_XAI_success_established": False}
    HELPER.write_once(args.output, evidence)
    print(json.dumps(evidence, indent=2))
    if not result.wasSuccessful():
        raise SystemExit(1)


if __name__ == "__main__":
    main()
