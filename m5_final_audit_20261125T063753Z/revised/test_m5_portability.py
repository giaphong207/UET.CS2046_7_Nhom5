"""Software-only adversarial transport and bootstrap checks. No ML benchmark."""
from __future__ import annotations

import ast
import base64
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import platform
import subprocess
import sys
import tarfile
import tempfile
import unittest
import zipfile

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parent
spec = importlib.util.spec_from_file_location("portable_under_test", HERE / "m5_portable.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class PortabilityTests(unittest.TestCase):
    def test_source_archive_bytes_and_assets(self):
        prep = AUDIT / "original_export/preparation"
        snapshot = json.loads((prep / "source_snapshot_manifest.json").read_text())
        with tempfile.TemporaryDirectory(prefix="m5-source-software-check-") as temp:
            actual = m.extract_source(prep / snapshot["archive_filename"], Path(temp) / "root", snapshot)
        self.assertEqual(len(actual), 62)
        self.assertEqual(actual, snapshot["tracked_file_hashes"])

    def test_payload_roundtrip_streaming(self):
        raw = bytes(range(256)) * 12289 + b"padding"
        encoded = base64.b64encode(raw)
        item = {"encoded_filename": "payload.base64.txt", "encoded_sha256": hashlib.sha256(encoded).hexdigest(),
                "decoded_sha256": hashlib.sha256(raw).hexdigest(), "encoded_bytes": len(encoded), "decoded_bytes": len(raw)}
        with tempfile.TemporaryDirectory(prefix="m5-transport-software-check-") as temp:
            path = Path(temp) / "decoded"
            m.decode_payload(io.BytesIO(encoded), path, item)
            self.assertEqual(path.read_bytes(), raw)
            with self.assertRaises(FileExistsError):
                m.decode_payload(io.BytesIO(encoded), path, item)

    def test_payload_rejects_tampering(self):
        raw = b"immutable source"
        encoded = base64.b64encode(raw)
        item = {"encoded_filename": "payload", "encoded_sha256": hashlib.sha256(encoded).hexdigest(),
                "decoded_sha256": hashlib.sha256(raw).hexdigest(), "encoded_bytes": len(encoded), "decoded_bytes": len(raw)}
        with tempfile.TemporaryDirectory(prefix="m5-tamper-software-check-") as temp:
            with self.assertRaises(ValueError):
                m.decode_payload(io.BytesIO(base64.b64encode(b"altered source")), Path(temp) / "altered", item)
            with self.assertRaises(ValueError):
                m.decode_payload(io.BytesIO(encoded + b"\n"), Path(temp) / "noncanonical", item)

    def test_rejects_noncanonical_paths(self):
        for name in ["../escape", "/absolute", "a/../escape", "a\\b", "a//b", "./a", "", "a\x00b"]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                m.clean_name(name)

    def test_zip_rejects_links_and_extra_members(self):
        with tempfile.TemporaryDirectory(prefix="m5-zip-software-check-") as temp:
            p = Path(temp) / "bad.zip"
            with zipfile.ZipFile(p, "w") as z:
                link = zipfile.ZipInfo("link"); link.create_system = 3; link.external_attr = 0o120777 << 16
                z.writestr(link, "target")
            with zipfile.ZipFile(p) as z, self.assertRaises(ValueError):
                m.validate_zip(z)
            p2 = Path(temp) / "extra.zip"
            with zipfile.ZipFile(p2, "w") as z:
                z.writestr("expected", "ok"); z.writestr("extra", "unapproved")
            with zipfile.ZipFile(p2) as z, self.assertRaises(ValueError):
                m.validate_zip(z, {"expected"})

    def test_tar_rejects_links_and_unlisted_files(self):
        for kind in ["link", "unlisted"]:
            with tempfile.TemporaryDirectory(prefix="m5-tar-software-check-") as temp:
                archive = Path(temp) / "bad.tar.gz"
                with tarfile.open(archive, "w:gz") as tar:
                    info = tarfile.TarInfo("unlisted")
                    if kind == "link": info.type = tarfile.SYMTYPE; info.linkname = "../escape"
                    else: info.size = 3
                    tar.addfile(info, io.BytesIO(b"bad") if kind == "unlisted" else None)
                with self.assertRaises(ValueError):
                    m.extract_source(archive, Path(temp) / "root", {"tracked_file_hashes": {"approved": "0" * 64}})

    def test_command_guard_and_failed_attempt_preservation(self):
        with tempfile.TemporaryDirectory(prefix="m5-command-software-check-") as temp:
            s = object.__new__(m.Session)
            s.root = Path(temp); s.evidence = s.root; s.env = {}; s.attempts = {}; s.commands = {}
            for command in [[sys.executable, "/any/run_a4.py"], ["diabetes-a5"], ["bash", "-c", "true"]]:
                with self.assertRaises(RuntimeError): s.capture(command, "forbidden")
            first = s.capture([sys.executable, "-I", "-c", "raise SystemExit(7)"], "attempt", required=False)
            second = s.capture([sys.executable, "-I", "-c", "print('software only')"], "attempt")
            self.assertEqual(first["returncode"], 7); self.assertEqual(second["returncode"], 0)
            self.assertNotEqual(first["evidence_path"], second["evidence_path"])
            self.assertEqual(len(list(s.root.glob("attempt.*.command.json"))), 2)
            self.assertIn("elapsed_seconds", first)

    def test_pinned_pip_bootstrap_two_empty_venvs(self):
        # Installs ONLY the audited pure-Python pip wheel into two disposable venvs.
        # This intentionally does not install or import any research libraries.
        exported = AUDIT / "original_export/environment"
        item = json.loads((exported / "wheelhouse_manifest.json").read_text())["wheels"]["pip"]
        with tempfile.TemporaryDirectory(prefix="m5-pip-software-check-") as temp:
            requirement = Path(temp) / "bootstrap.lock"
            requirement.write_text("pip==" + item["version"] + " --hash=sha256:" + item["sha256"] + "\n")
            for label in ["resolution", "frozen"]:
                venv = Path(temp) / label
                created = subprocess.run([sys.executable, "-I", "-B", "-m", "venv", "--without-pip", str(venv)], capture_output=True, text=True)
                self.assertEqual(created.returncode, 0, created.stderr)
                python = venv / "bin/python"
                missing = subprocess.run([str(python), "-I", "-m", "pip", "--version"], capture_output=True, text=True)
                self.assertNotEqual(missing.returncode, 0)
                bootstrapped = subprocess.run([str(python), "-I", "-B", "-c", m.BOOTSTRAP, str(exported / "wheelhouse" / item["filename"]), item["sha256"],
                    str(requirement), str(exported / "wheelhouse")], capture_output=True, text=True, timeout=120)
                self.assertEqual(bootstrapped.returncode, 0, bootstrapped.stdout + bootstrapped.stderr)
                version = subprocess.run([str(python), "-I", "-m", "pip", "--version"], capture_output=True, text=True)
                self.assertEqual(version.returncode, 0, version.stderr)
                self.assertIn("pip 26.3 ", version.stdout)
                print("SOFTWARE_BOOTSTRAP", label, version.stdout.strip())

    def test_notebook_cells_compile_and_stay_unexecuted(self):
        spec = importlib.util.spec_from_file_location("builder_under_test", HERE / "build_m5_bundle.py")
        builder = importlib.util.module_from_spec(spec); spec.loader.exec_module(builder)
        nb = builder.notebook({"support_hashes": {"m5_portable.py": "a" * 64}}, "b" * 64)
        code = [c for c in nb["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(code), 14)
        for i, cell in enumerate(code):
            ast.parse(cell["source"], filename=f"cell-{i+1}")
            self.assertIsNone(cell["execution_count"]); self.assertEqual(cell["outputs"], [])
        self.assertIn("m5.official_plan", code[9]["source"])
        self.assertNotIn("subprocess.run", "\n".join(c["source"] for c in code))

    def readiness_fixture(self, root):
        # Pure contract fixture: no source/package/gate code or data is executed.
        s = object.__new__(m.Session)
        s.root = root
        s.snapshot = {"user_designated_candidate": True, "archive_sha256": "source"}
        s.transport = {"profile": {"python_version": platform.python_version()}, "approved_commit": "commit", "approved_tree": "tree"}
        s.transport_verification = {"status": "PASS"}
        s.native = {k: {"status": "PASS"} for k in ["source", "environment", "compatibility"]}
        s.native["gate"] = {"status": "PASS", "gate_enforced": True, "release_decision": {"status": "PENDING"}}
        s.native["dataset"] = {"status": "PASS", "verification": {"csv_sha256": "data", "archive_sha256": "split"}}
        s.live = {"refs": {"refs/heads/main": "main"}, "pinned_origin_Hung_ref_matches_canonical": True, "status": "PASS"}
        s.frozen = {"versions": {"pip": "26.3"}, "pip_check": True}; s.resolution = {"versions": {"pip": "26.3"}}
        s.diagnostic = {"status": "PASS"}; s.replay = {"status": "PASS"}; s.regression = {"status": "PASS"}
        s.commands = {k: [{"returncode": 0}] for k in ["canonical_shared_split_cli", "source_compileall"]}
        s.plan = {"a4_directory": str(root / "never_executed_a4"), "a5_directory": str(root / "never_executed_a5"), "official_a4_or_a5_executed": False}
        s.drift = {k: True for k in ["source", "dataset", "gate", "lock", "wheel_manifest", "wheels", "environment"]}
        s.resources = {"host_cpu_count": 4, "memory_info": "fixture only", "filesystem": {"free_bytes": 1}}
        s.resource_path = root / "fixture_resource.json"; s.artifact_paths = {}; s.steps = [{"status": "PASS"}]
        s.lock = root / "fixture.lock"; s.lock.write_text("software contract fixture")
        s.context = {k: None for k in ["notebook_version_url", "session_identifier", "image_identifier", "session_time_limit_seconds", "output_quota_bytes"]}
        return s

    def test_missing_metadata_stays_blocked(self):
        with tempfile.TemporaryDirectory(prefix="m5-contract-software-check-") as temp:
            s = self.readiness_fixture(Path(temp))
            result = s.readiness()
            self.assertEqual(result["preflight_blockers"], ["kaggle_session_identity_recorded", "kaggle_session_quotas_recorded"])
            self.assertEqual(result["status"], "BLOCKED — PREFLIGHT INCOMPLETE")
            self.assertFalse(result["official_execution_authorized"])
            self.assertEqual(result["scientific_release_status"]["status"], "PENDING")

    def test_ref_mismatch_and_failed_native_gate_stay_blocked(self):
        with tempfile.TemporaryDirectory(prefix="m5-ref-contract-check-") as temp:
            s = self.readiness_fixture(Path(temp))
            s.live["pinned_origin_Hung_ref_matches_canonical"] = False
            s.live["status"] = "BLOCKED"
            s.native["gate"]["gate_enforced"] = False
            result = s.readiness()
            self.assertIn("pinned_origin_Hung_ref_matches_canonical", result["preflight_blockers"])
            self.assertIn("native_authorization_gate_inspected_and_enforced", result["preflight_blockers"])
            self.assertFalse(result["official_execution_authorized"])

    def test_failed_exports_are_immutable_and_remain_blocked(self):
        with tempfile.TemporaryDirectory(prefix="m5-export-software-check-") as temp:
            s = object.__new__(m.Session); s.root = Path(temp)
            s.evidence, s.preparation, s.environment = [s.root / k for k in ['evidence','preparation','environment']]
            for p in [s.evidence, s.preparation, s.environment]: p.mkdir()
            s.steps = [{'step':'fixture_failure','status':'FAIL'}]
            (s.evidence / 'failure.txt').write_text('software failure fixture only')
            first = s.export(incomplete=True)
            first_zip = next(s.root.glob('exports_*/*.zip')); original_sha = m.sha(first_zip)
            second = s.export(incomplete=True)
            self.assertEqual(len(list(s.root.glob('exports_*/*.zip'))), 2)
            self.assertEqual(m.sha(first_zip), original_sha)
            for result in [first, second]:
                self.assertEqual(result['status'], 'BLOCKED — PREFLIGHT INCOMPLETE')
                self.assertFalse(result['official_execution_authorized'])
                self.assertFalse(result['official_a4_or_a5_executed'])
                self.assertTrue(result['checks']['artifact_export_integrity'])


if __name__ == "__main__":
    unittest.main(verbosity=2)
