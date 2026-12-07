"""M5 preparation only: immutable transport, isolated replay, diagnostics and export.

Official runner execution is refused. The approved native source/gate is never edited.
This file uses the standard library; native research checks run in the frozen venv.
"""
from __future__ import annotations

import base64
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tarfile
import time
import uuid
import xml.etree.ElementTree as ET
import zipfile

OFFICIAL_NAMES = {"run_a4.py", "run_a5.py", "diabetes-a4", "diabetes-a5"}


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def save_once(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def clean_name(name, directory=False):
    raw = name[:-1] if directory and name.endswith("/") else name
    p = PurePosixPath(raw)
    if not raw or p.is_absolute() or ".." in p.parts or "\\" in raw or "\x00" in raw or str(p) != raw:
        raise ValueError("Unsafe archive path: " + repr(name))
    return raw


def validate_zip(z, allowed=None, maximum_bytes=2_000_000_000):
    seen = set()
    total = 0
    for member in z.infolist():
        name = clean_name(member.filename, member.is_dir())
        mode = stat.S_IFMT(member.external_attr >> 16)
        if name in seen or member.flag_bits & 1 or member.is_dir() or mode not in (0, stat.S_IFREG):
            raise ValueError("Duplicate, encrypted or nonregular ZIP member: " + name)
        seen.add(name)
        total += member.file_size
    if total > maximum_bytes or (allowed is not None and seen != set(allowed)):
        raise ValueError("ZIP membership or extraction bound differs")
    return seen


def decode_payload(source, output, item):
    """Strict streaming Base64 decode with independent encoded and decoded identities."""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    encoded_h, decoded_h = hashlib.sha256(), hashlib.sha256()
    encoded_bytes = decoded_bytes = 0
    with output.open("xb") as f:
        while True:
            block = source.read(4 * 262144)
            if not block:
                break
            encoded_h.update(block)
            encoded_bytes += len(block)
            raw = base64.b64decode(block, validate=True)
            decoded_h.update(raw)
            decoded_bytes += len(raw)
            f.write(raw)
    if (encoded_h.hexdigest() != item["encoded_sha256"] or decoded_h.hexdigest() != item["decoded_sha256"]
            or encoded_bytes != item["encoded_bytes"] or decoded_bytes != item["decoded_bytes"]):
        raise ValueError("Transport payload checksum/size mismatch: " + item["encoded_filename"])
    return {"encoded_sha256": encoded_h.hexdigest(), "decoded_sha256": decoded_h.hexdigest(),
            "encoded_bytes": encoded_bytes, "decoded_bytes": decoded_bytes}


def extract_source(archive_path, root, snapshot):
    root = Path(root)
    root.mkdir(exist_ok=False)
    expected = snapshot["tracked_file_hashes"]
    seen = set()
    files = {}
    with tarfile.open(archive_path, "r:gz") as archive:
        total = sum(m.size for m in archive.getmembers())
        if total > 100_000_000:
            raise ValueError("Source archive exceeds the reviewed extraction bound")
        for member in archive.getmembers():
            name = clean_name(member.name, member.isdir())
            if name in seen or not (member.isdir() or member.isfile()):
                raise ValueError("Unsafe or duplicate source tar member: " + name)
            seen.add(name)
            target = root / name
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            if name not in expected:
                raise ValueError("Unlisted source asset: " + name)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.extractfile(member) as source, target.open("xb") as f:
                shutil.copyfileobj(source, f)
            files[name] = sha(target)
            if files[name] != expected[name]:
                raise ValueError("Source asset checksum mismatch: " + name)
    if files != expected:
        raise ValueError("Complete source inventory differs")
    return files


BOOTSTRAP = r'''
import hashlib, runpy, sys
from pathlib import Path
wheel, expected_sha, requirement, wheelhouse = sys.argv[1:]
if hashlib.sha256(Path(wheel).read_bytes()).hexdigest() != expected_sha:
    raise RuntimeError('Pinned bootstrap pip wheel changed')
sys.path.insert(0, wheel)
sys.argv = ['pip', 'install', '--isolated', '--disable-pip-version-check',
            '--no-index', '--no-deps', '--no-cache-dir', '--ignore-installed',
            '--require-hashes', '--find-links', wheelhouse, '-r', requirement]
runpy.run_module('pip', run_name='__main__', alter_sys=True)
'''

IMPORT_DIAGNOSTIC = r'''
import importlib, importlib.metadata as md, json, os, platform, sys, traceback
os.environ['MPLBACKEND'] = 'Agg'
from packaging.requirements import Requirement
from packaging.markers import default_environment
from packaging.utils import canonicalize_name
import tomllib
from pathlib import Path
root, wheel_manifest = map(Path, sys.argv[1:])
expected = json.loads(wheel_manifest.read_text())['wheels']
installed = {canonicalize_name(d.metadata['Name']): d.version for d in md.distributions()}
target = dict(default_environment(), extra='')
checks = []
def add(name, ok, details):
    checks.append({'check': name, 'status': 'PASS' if ok else 'FAIL', 'details': details})
for name, item in expected.items():
    add('exact_version:' + name, installed.get(name) == item['version'], installed.get(name))
    dist = md.distribution(name)
    bound = dist.metadata.get('Requires-Python', '')
    from packaging.specifiers import SpecifierSet
    add('requires_python:' + name, SpecifierSet(bound).contains(platform.python_version()), bound)
    for raw in dist.requires or []:
        req = Requirement(raw)
        if req.marker is None or req.marker.evaluate(target):
            actual = installed.get(canonicalize_name(req.name))
            add('default_dependency:' + name + ':' + req.name, actual is not None and req.specifier.contains(actual),
                {'requirement': raw, 'installed': actual})
definitions = (root / 'research/lead_modeling/a4_a5/requirements.txt').read_text().splitlines()
project = tomllib.loads((root / 'pyproject.toml').read_text())['project']
definitions += project['optional-dependencies']['dev'] + project['optional-dependencies']['explain']
for raw in definitions:
    if not raw.strip() or raw.startswith('#'): continue
    req = Requirement(raw); actual = installed.get(canonicalize_name(req.name))
    add('root_requirement:' + req.name, actual is not None and req.specifier.contains(actual), {'requirement': raw, 'installed': actual})
imports = {}
for name, module_name in {'xgboost':'xgboost', 'scikit-learn':'sklearn', 'shap':'shap', 'lime':'lime.lime_tabular',
                          'numpy':'numpy','pandas':'pandas','scipy':'scipy','matplotlib':'matplotlib'}.items():
    try:
        module = importlib.import_module(module_name)
        imports[name] = {'version': md.version(name), 'module_file': module.__file__, 'status':'PASS'}
    except Exception:
        imports[name] = {'status':'FAIL', 'traceback':traceback.format_exc()}
    add('actual_import:' + name, imports[name]['status'] == 'PASS', imports[name])
try:
    import matplotlib
    matplotlib.use('Agg', force=True)
    from matplotlib import pyplot as plt
    plt.figure(); plt.plot([0,1],[0,1]); plt.gcf().canvas.draw(); plt.close('all')
    add('Agg_render', str(matplotlib.get_backend()).lower() == 'agg', matplotlib.get_backend())
except Exception:
    add('Agg_render', False, traceback.format_exc())
optional = {}
for name in ['wrapt','numba','llvmlite','optuna','lightgbm','imbalanced-learn','nvidia-nccl-cu12']:
    try: optional[name] = md.version(name)
    except md.PackageNotFoundError: optional[name] = None
result = {'status':'PASS' if all(c['status']=='PASS' for c in checks) else 'BLOCKED', 'checks':checks,
          'imports':imports, 'optional_distributions':optional, 'target_marker_environment':target,
          'python':platform.python_version(), 'installed':installed, 'sys_path':sys.path,
          'optional_policy':'Only [dev,explain] and active default dependencies are required. No optional packages are installed to mask warnings.',
          'official_a4_or_a5_executed':False}
print(json.dumps(result, indent=2, allow_nan=False))
sys.exit(0 if result['status']=='PASS' else 2)
'''

STARTUP_DIAGNOSTIC = r'''
import hashlib, importlib.util, importlib.metadata as md, json, os, platform, sys, traceback
from pathlib import Path
result = {'python':platform.python_version(), 'executable':sys.executable, 'isolated':sys.flags.isolated,
          'sys_path':sys.path, 'environment_paths':{k:os.environ.get(k) for k in ['PYTHONPATH','PYTHONHOME','MPLBACKEND']}}
try:
    spec = importlib.util.find_spec('sitecustomize')
    result['sitecustomize_origin'] = spec.origin if spec else None
    if spec and spec.origin and Path(spec.origin).is_file():
        result['sitecustomize_source_sha256'] = hashlib.sha256(Path(spec.origin).read_bytes()).hexdigest()
    if spec:
        try:
            import sitecustomize
            result['explicit_sitecustomize_import'] = 'PASS'
        except Exception:
            result['explicit_sitecustomize_import'] = 'FAIL'
            result['traceback'] = traceback.format_exc()
except Exception:
    result['diagnostic_traceback'] = traceback.format_exc()
try: result['wrapt_version'] = md.version('wrapt')
except md.PackageNotFoundError: result['wrapt_version'] = None
result['official_a4_or_a5_executed'] = False
print(json.dumps(result, indent=2))
'''


def resource_snapshot(root):
    def read(path):
        try:
            return Path(path).read_text().strip()
        except (OSError, UnicodeError):
            return None
    meminfo = read("/proc/meminfo")
    host_memory = {k: int(v) for k, v in re.findall(r"^(\w+):\s+(\d+)\s+kB$", meminfo or "", re.M)}
    usage = shutil.disk_usage(root)
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    cgroup_text = read("/proc/self/cgroup")
    mount_text = read("/proc/self/mountinfo")
    cgroup_paths = []
    # Both root and process-specific paths are preserved. Parent limits may be stricter.
    for base in [Path("/sys/fs/cgroup"), Path("/sys/fs/cgroup/memory"), Path("/sys/fs/cgroup/cpu"),
                 Path("/sys/fs/cgroup/cpu,cpuacct"), Path("/sys/fs/cgroup/cpuset")]:
        if base.is_dir():
            cgroup_paths.append(base)
    for line in (cgroup_text or "").splitlines():
        _, controllers, relative = line.split(":", 2)
        if ".." in PurePosixPath(relative).parts:
            continue
        roots = [Path("/sys/fs/cgroup")] if not controllers else [Path("/sys/fs/cgroup") / c for c in controllers.split(",")]
        for base in roots:
            candidate = base / relative.lstrip("/")
            if candidate.is_dir():
                for path in [candidate, *candidate.parents]:
                    if path == base or base in path.parents:
                        cgroup_paths.append(path)
    filenames = ["memory.max", "memory.high", "memory.current", "memory.peak", "memory.events", "cpu.max", "cpu.stat",
                 "cpuset.cpus.effective", "memory.limit_in_bytes", "memory.usage_in_bytes", "memory.max_usage_in_bytes",
                 "cpu.cfs_quota_us", "cpu.cfs_period_us", "cpuset.cpus"]
    readings = {str(path / name): value for path in sorted(set(cgroup_paths)) for name in filenames
                if (value := read(path / name)) is not None}
    memory_limits, cpu_limits = [], []
    for path, text in readings.items():
        if path.endswith(("/memory.max", "/memory.limit_in_bytes")) and text.isdigit() and int(text) < 2**60:
            memory_limits.append(int(text))
        if path.endswith("/cpu.max"):
            parts = text.split()
            if len(parts) == 2 and parts[0] != "max" and int(parts[1]) > 0:
                cpu_limits.append(int(parts[0]) / int(parts[1]))
        if path.endswith("/cpu.cfs_quota_us") and int(text) > 0:
            period = readings.get(path.replace("cpu.cfs_quota_us", "cpu.cfs_period_us"))
            if period and int(period) > 0:
                cpu_limits.append(int(text) / int(period))
    candidates = [os.cpu_count()] + ([len(affinity)] if affinity is not None else []) + cpu_limits
    return {"recorded_at_utc": now(), "scope": "RESOURCE_MEASUREMENT_ONLY", "platform": platform.platform(),
            "host_cpu_count": os.cpu_count(), "cpu_affinity": affinity, "cgroup_effective_cpu_quota": min(cpu_limits) if cpu_limits else None,
            "effective_cpu_upper_bound": min(x for x in candidates if x is not None),
            "host_memory_kB": host_memory, "memory_info": meminfo,
            "cgroup_effective_memory_limit_bytes": min(memory_limits) if memory_limits else None,
            "cgroup_limit_interpretation": "Null means no finite readable limit observed; verify cgroup namespace and parent visibility. Host memory is not a session allowance.",
            "cgroup_readings": readings, "proc_self_cgroup": cgroup_text, "proc_self_mountinfo": mount_text,
            "filesystem": {"path": str(root), "total_bytes": usage.total, "used_bytes": usage.used, "free_bytes": usage.free},
            "runtime_type": os.environ.get("KAGGLE_KERNEL_RUN_TYPE"),
            "runtime_identity_observations": {k: os.environ.get(k) for k in ["KAGGLE_KERNEL_RUN_TYPE", "KAGGLE_KERNEL_DOCKER_IMAGE",
                 "KAGGLE_KERNEL_SESSION_ID", "KAGGLE_SESSION_ID", "KAGGLE_KERNEL_ID", "KAGGLE_KERNEL_VERSION_ID"]},
            "output_quota_bytes": None,
            "official_a4_or_a5_executed": False}


class Session:
    def __init__(self, run_root, input_root, attachment, expected_manifest_sha, context, data_override=None):
        self.root, self.input_root, self.attachment = map(Path, [run_root, input_root, attachment])
        self.evidence, self.preparation, self.environment = [self.root / x for x in ["evidence", "preparation", "environment"]]
        for path in [self.evidence, self.preparation, self.environment, self.root / "cache"]:
            path.mkdir(exist_ok=False)
        self.context = dict(context)
        self.data_override = data_override
        self.commands, self.native, self.artifact_paths, self.attempts = {}, {}, {}, {}
        self.steps = []
        self.env = dict(os.environ)
        self.inherited_paths = {k: self.env.pop(k, None) for k in ["PYTHONPATH", "PYTHONHOME"]}
        self.env.update(PYTHONHASHSEED="42", MPLBACKEND="Agg", MPLCONFIGDIR=str(self.root / "cache/matplotlib"),
                        PIP_CACHE_DIR=str(self.root / "cache/pip"), NUMBA_CACHE_DIR=str(self.root / "cache/numba"))
        manifest_raw = self.read_attachment("transport_manifest.json")
        if hashlib.sha256(manifest_raw).hexdigest() != expected_manifest_sha:
            raise ValueError("Revised transport manifest differs from this notebook")
        self.transport = json.loads(manifest_raw)
        self.manifest_sha = expected_manifest_sha
        save_once(self.evidence / "setup.json", {"scope": "PREFLIGHT_ONLY", "run_id": self.root.name,
            "recorded_at_utc": now(), "python": sys.version, "python_executable": sys.executable,
            "python_executable_sha256": sha(sys.executable), "platform": platform.platform(),
            "kaggle_context": self.context, "inherited_environment_paths": self.inherited_paths,
            "transport_manifest_sha256": expected_manifest_sha, "official_a4_or_a5_executed": False})
        self.setup_resources = resource_snapshot(self.root)
        save_once(self.evidence / "resources_setup.json", self.setup_resources)

    def path(self, label, suffix=".json"):
        clean_name(label)
        self.attempts[label] = self.attempts.get(label, 0) + 1
        return self.evidence / f"{label}.{self.attempts[label]:03d}{suffix}"

    def read_attachment(self, name):
        clean_name(name)
        if self.attachment.is_file():
            with zipfile.ZipFile(self.attachment) as z:
                validate_zip(z)
                return z.read(name)
        path = self.attachment / name
        if path.is_symlink() or not path.is_file() or self.attachment.resolve() not in path.resolve().parents:
            raise ValueError("Missing or unsafe attached asset: " + name)
        return path.read_bytes()

    def capture(self, command, label, *, required=True, cwd=None, timeout=None, environment=None):
        command = [str(x) for x in command]
        if any(Path(x).name in OFFICIAL_NAMES for x in command) or Path(command[0]).name in {"sh", "bash", "zsh", "fish"}:
            raise RuntimeError("Official A4/A5 and shell execution are refused by the M5 preparation helper")
        path = self.path(label, ".command.json")
        started, t = now(), time.monotonic()
        try:
            p = subprocess.run(command, env=environment or self.env, cwd=cwd, capture_output=True, text=True, timeout=timeout, check=False)
            record = {"command": command, "returncode": p.returncode, "stdout": p.stdout, "stderr": p.stderr}
        except subprocess.TimeoutExpired as exc:
            def string(value):
                return value.decode(errors="replace") if isinstance(value, bytes) else value
            record = {"command": command, "returncode": None, "error": str(exc), "stdout": string(exc.stdout), "stderr": string(exc.stderr)}
        except OSError as exc:
            record = {"command": command, "returncode": None, "error": str(exc)}
        record.update(started_at_utc=started, completed_at_utc=now(), elapsed_seconds=time.monotonic() - t,
                      working_directory=str(cwd or self.root), evidence_path=str(path.relative_to(self.root)))
        save_once(path, record)
        self.commands.setdefault(label, []).append(record)
        print(label, "PASS" if record["returncode"] == 0 else "BLOCKED", "%.3fs" % record["elapsed_seconds"])
        if record.get("stderr"):
            print(record["stderr"])
        if required and record["returncode"] != 0:
            raise RuntimeError(label + " failed; preserve this attempt and inspect " + str(path))
        return record

    def step(self, label, operation):
        t = time.monotonic()
        try:
            value = operation()
        except Exception as exc:
            record = {"step": label, "status": "FAIL", "error_type": type(exc).__name__, "error": str(exc), "elapsed_seconds": time.monotonic() - t}
            self.steps.append(record)
            save_once(self.path("failed_step_" + label), record)
            try:
                self.export(incomplete=True)
            except Exception as export_error:
                save_once(self.path("failed_export_" + label), {"error": str(export_error), "original_failure": record})
                print("Failure export incomplete; retain the whole run directory:", self.root)
            raise
        self.steps.append({"step": label, "status": "PASS", "elapsed_seconds": time.monotonic() - t})
        return value

    def prepare_transport(self):
        if platform.python_version() != self.transport["profile"]["python_version"] or platform.system() != "Linux" or platform.machine() != "x86_64":
            raise RuntimeError("Exact audited Python 3.13.18 / Linux x86_64 profile required; obtain a separately reviewed lock for another profile")
        names = set(self.transport["support_hashes"]) | {p["encoded_filename"] for p in self.transport["payloads"]}
        names |= {"transport_manifest.json", "M5_Kaggle_Preparation_Revised.ipynb"}
        if self.attachment.is_file():
            with zipfile.ZipFile(self.attachment) as z:
                validate_zip(z, names)
        for name, expected in self.transport["support_hashes"].items():
            raw = self.read_attachment(name)
            if hashlib.sha256(raw).hexdigest() != expected:
                raise ValueError("Support asset checksum mismatch: " + name)
            target = self.preparation / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as f:
                f.write(raw)
        for name in ["transport_manifest.json", "M5_Kaggle_Preparation_Revised.ipynb"]:
            raw = self.read_attachment(name)
            with (self.preparation / name).open("xb") as f:
                f.write(raw)
        self.wheelhouse = self.environment / "wheelhouse"
        self.wheelhouse.mkdir(exist_ok=False)
        decoded = {}
        for item in self.transport["payloads"]:
            target = (self.preparation if item["kind"] == "source" else self.wheelhouse) / item["decoded_filename"]
            if self.attachment.is_file():
                with zipfile.ZipFile(self.attachment) as z, z.open(item["encoded_filename"]) as f:
                    decoded[item["encoded_filename"]] = decode_payload(f, target, item)
            else:
                path = self.attachment / item["encoded_filename"]
                if path.is_symlink() or self.attachment.resolve() not in path.resolve().parents:
                    raise ValueError("Unsafe payload path")
                with path.open("rb") as f:
                    decoded[item["encoded_filename"]] = decode_payload(f, target, item)
        self.snapshot_path = self.preparation / "source_snapshot_manifest.json"
        self.snapshot = json.loads(self.snapshot_path.read_text())
        if (self.snapshot["candidate_commit"] != self.transport["approved_commit"] or self.snapshot["candidate_tree"] != self.transport["approved_tree"]):
            raise ValueError("Source commit/tree differs from approved transport")
        self.repo = self.root / "UET.CS2046_7_Nhom5"
        files = extract_source(self.preparation / self.snapshot["archive_filename"], self.repo, self.snapshot)
        self.lock = self.preparation / "requirements-kaggle.lock"
        self.wheel_manifest = self.preparation / "wheelhouse_manifest.json"
        self.wheels = json.loads(self.wheel_manifest.read_text())["wheels"]
        if sha(self.lock) != self.transport["lock_sha256"] or sha(self.wheel_manifest) != self.transport["wheelhouse_manifest_sha256"]:
            raise ValueError("Validated lock/manifest changed")
        if {p.name for p in self.wheelhouse.iterdir()} != {x["filename"] for x in self.wheels.values()}:
            raise ValueError("Wheelhouse membership differs")
        for item in self.wheels.values():
            if sha(self.wheelhouse / item["filename"]) != item["sha256"]:
                raise ValueError("Wheelhouse checksum differs")
        self.transport_verification = {"status": "PASS", "decoded": decoded, "tracked_files": len(files),
            "source_archive_sha256": self.snapshot["archive_sha256"], "manifest_sha256": self.manifest_sha,
            "lock_sha256": sha(self.lock), "source_commit": self.transport["approved_commit"], "official_a4_or_a5_executed": False}
        save_once(self.evidence / "transport_verification.json", self.transport_verification)
        print("Verified complete root:", len(files), "tracked files; wheelhouse:", len(self.wheels), "distributions")

    def live_refs(self):
        command = ["git", "ls-remote", "https://github.com/giaphong207/UET.CS2046_7_Nhom5.git", "refs/heads/main", "refs/heads/Hưng"]
        log = self.capture(command, "live_origin_lookup", timeout=45, required=False)
        refs = {}
        for line in (log.get("stdout") or "").splitlines():
            parts = line.split()
            if len(parts) == 2 and re.fullmatch(r"[0-9a-f]{40}", parts[0]):
                if parts[1] in refs:
                    raise ValueError("Duplicate upstream ref")
                refs[parts[1]] = parts[0]
        pinned = refs.get("refs/heads/Hưng") == self.transport["approved_commit"]
        self.live = {"status": "PASS" if log["returncode"] == 0 and refs.get("refs/heads/main") and pinned else "BLOCKED",
            "refs": refs, "pinned_origin_Hung_ref_matches_canonical": pinned, "source_ref": "refs/heads/Hưng",
            "approved_commit": self.transport["approved_commit"], "checked_at_utc": now(), "source_selection_changed": False}
        save_once(self.path("live_source"), self.live)
        print(json.dumps(self.live, indent=2, ensure_ascii=False))

    def create_venv(self, label):
        path = self.root / (label + "." + uuid.uuid4().hex[:8])
        self.capture([sys.executable, "-I", "-B", "-m", "venv", "--without-pip", path], "create_" + label)
        python = path / "bin/python"
        pip_item = self.wheels["pip"]
        requirement = self.path("pip_bootstrap_" + label, ".lock")
        with requirement.open("x") as f:
            f.write("pip==" + pip_item["version"] + " --hash=sha256:" + pip_item["sha256"] + "\n")
        self.capture([python, "-I", "-B", "-c", BOOTSTRAP, self.wheelhouse / pip_item["filename"], pip_item["sha256"], requirement, self.wheelhouse], "bootstrap_" + label)
        version = self.capture([python, "-I", "-B", "-m", "pip", "--version"], "verify_pip_" + label)
        if "pip " + pip_item["version"] + " " not in version["stdout"]:
            raise ValueError("Bootstrap pip version differs")
        return python

    def create_resolution(self):
        self.resolve_python = self.create_venv("venv_resolution")

    def install_profile(self, python, label):
        # Resolution is replayed from the independently audited Kaggle lock; no new versions are selected.
        self.capture([python, "-I", "-B", "-m", "pip", "--isolated", "install", "--disable-pip-version-check", "--no-cache-dir",
            "--no-index", "--find-links", self.wheelhouse, "--require-hashes", "-r", self.lock], "hashed_install_" + label)
        self.capture([python, "-I", "-B", "-m", "pip", "--isolated", "install", "--no-cache-dir", "--no-index", "--no-deps",
            "--no-build-isolation", "-e", str(self.repo) + "[dev,explain]"], "root_install_" + label)
        listed = self.capture([python, "-I", "-B", "-m", "pip", "list", "--format=json"], "package_list_" + label)
        versions = {x["name"].lower().replace("_", "-").replace(".", "-"): x["version"] for x in json.loads(listed["stdout"])}
        expected = {k: v["version"] for k, v in self.wheels.items()}
        expected["uet-diabetes-research"] = "0.3.0"
        if versions != expected:
            raise ValueError("Exact installed inventory differs from the audited 48-wheel lock + root")
        checked = self.capture([python, "-I", "-B", "-m", "pip", "check"], "pip_check_" + label)
        inspected = self.capture([python, "-I", "-B", "-m", "pip", "inspect", "--local"], "pip_inspect_" + label)
        save_once(self.environment / ("pip-inspect-" + label + ".json"), json.loads(inspected["stdout"]))
        frozen = self.capture([python, "-I", "-B", "-m", "pip", "freeze", "--all"], "pip_freeze_" + label)
        with (self.environment / ("pip-freeze-" + label + ".txt")).open("x") as f:
            f.write(frozen["stdout"])
        return {"versions": versions, "pip_check": checked["returncode"] == 0}

    def install_resolution(self):
        self.resolution = self.install_profile(self.resolve_python, "resolution")

    def replay_frozen(self):
        self.python = self.create_venv("venv_frozen")
        self.frozen = self.install_profile(self.python, "frozen")
        self.replay = {"status": "PASS" if self.frozen["versions"] == self.resolution["versions"] else "BLOCKED",
            "resolved_packages": self.resolution["versions"], "replayed_packages": self.frozen["versions"], "python_version": platform.python_version(),
            "hashed_lock_sha256": sha(self.lock), "wheelhouse_manifest_sha256": sha(self.wheel_manifest),
            "network_used_for_resolution_replay": False, "network_used_for_frozen_replay": False,
            "resolution_policy": "Replay the original validated lock exactly; no new dependency resolution", "official_a4_or_a5_executed": False}
        save_once(self.evidence / "environment_replay.json", self.replay)

    def verify_native(self, action, *arguments, name=None):
        name = name or action
        output = self.path("native_" + name)
        self.capture([self.python, "-B", self.preparation / "m5_native_preflight.py", action, "--repo", self.repo, "--output", output, *arguments],
                     "native_" + name + "_verification", cwd=self.repo)
        result = json.loads(output.read_text())
        self.native[name] = result
        self.artifact_paths[name] = str(output.relative_to(self.root))
        if result.get("status") not in ["PASS", "PREPARED_NOT_EXECUTED"]:
            raise RuntimeError("Native " + name + " verification failed")
        return result

    def diagnostics_and_gate(self):
        diagnostic = self.capture([self.python, "-I", "-B", "-c", IMPORT_DIAGNOSTIC, self.repo, self.wheel_manifest], "imports_and_metadata")
        self.diagnostic = json.loads(diagnostic["stdout"])
        save_once(self.evidence / "dependency_import_diagnostic.json", self.diagnostic)
        self.verify_native("source", "--manifest", self.snapshot_path)
        self.verify_native("environment", "--constraints", self.preparation / "requirements-kaggle-core.constraints.txt", "--target", "kaggle")
        self.verify_native("gate")
        self.capture([self.python, "-B", "-m", "compileall", "-q", "src"], "source_compileall", cwd=self.repo)

    def verify_dataset(self):
        name = "diabetes_binary_health_indicators_BRFSS2015.csv"
        expected = "19f367e3e3350768f0c144c5d73ee5b355f67a57eaaa86ca7bd8aec594d8b1d0"
        candidates = [Path(self.data_override)] if self.data_override else sorted(self.input_root.rglob(name))
        items = []
        for p in candidates:
            p = p.resolve()
            if self.input_root.resolve() not in p.parents or p.name != name or not p.is_file():
                raise ValueError("Choose a canonical read-only Kaggle input CSV")
            items.append({"path": str(p), "bytes": p.stat().st_size, "sha256": sha(p)})
        matched = [x for x in items if x["sha256"] == expected]
        save_once(self.path("dataset_discovery"), {"candidates": items, "exact_matches": len(matched)})
        if len(matched) != 1:
            raise ValueError("Canonical CSV missing, mismatched or ambiguous")
        self.data = Path(matched[0]["path"])
        self.verify_native("dataset", "--data", self.data)
        self.capture([self.python, "-B", self.repo / "shared_splits/verify_shared_split.py", "--csv", self.data,
            "--indices", self.repo / "shared_splits/shared_split_indices.npz", "--manifest", self.repo / "shared_splits/shared_split_manifest.json"],
            "canonical_shared_split_cli", cwd=self.repo)

    def compatibility_and_regression(self):
        self.verify_native("compatibility", "--work-root", self.root / ("SYNTHETIC_ONLY_compatibility_" + uuid.uuid4().hex[:8]))
        xml_path = self.path("regression", ".xml")
        log = self.capture([self.python, "-B", "-m", "pytest", "research/lead_modeling/a4_a5/tests", "-q", "--junitxml=" + str(xml_path)],
                           "v3_regression", cwd=self.repo, required=False)
        counts = {k: 0 for k in ["tests", "failures", "errors", "skipped"]}
        cases = 0
        if xml_path.is_file():
            root = ET.parse(xml_path).getroot()
            suites = [root] if root.tag == "testsuite" else root.findall("testsuite")
            counts = {k: sum(int(s.attrib.get(k, 0)) for s in suites) for k in counts}
            cases = len(root.findall(".//testcase"))
        self.regression = {"status": "PASS" if log["returncode"] == 0 and counts == {"tests": 295, "failures": 0, "errors": 0, "skipped": 0}
                           and cases == 295 else "BLOCKED", "counts": counts, "actual_testcase_count": cases, "command_elapsed_seconds": log["elapsed_seconds"]}
        save_once(self.path("regression_summary"), self.regression)

    def official_plan(self):
        self.plan = self.verify_native("plan", "--data", self.data, "--work-root", self.root, "--manifest", self.snapshot_path)
        save_once(self.evidence / "official_runtime_environment.json", {k: self.env[k] for k in ["PYTHONHASHSEED", "MPLBACKEND", "MPLCONFIGDIR", "NUMBA_CACHE_DIR"]})
        print("PREPARED ONLY — DO NOT EXECUTE; authorization remains", self.native["gate"]["release_decision"]["status"])
        print("cd " + shlex.quote(str(self.repo)))
        print(shlex.join(self.plan["a4_command"]))
        print(shlex.join(self.plan["a5_command"]))

    def startup_diagnostics(self):
        inherited = dict(os.environ, MPLBACKEND="Agg")
        self.capture([sys.executable, "-B", "-c", STARTUP_DIAGNOSTIC], "base_startup_diagnostic", required=False, environment=inherited)
        self.capture([sys.executable, "-I", "-B", "-c", STARTUP_DIAGNOSTIC], "base_isolated_startup_diagnostic", required=False)
        self.capture([self.python, "-I", "-B", "-c", STARTUP_DIAGNOSTIC], "frozen_isolated_startup_diagnostic", required=False)
        # Do not install wrapt or change the lock; preserve startup stderr and explicit traceback.

    def final_integrity(self):
        self.verify_native("source", "--manifest", self.snapshot_path, name="source_final")
        final = self.capture([self.python, "-I", "-B", "-m", "pip", "list", "--format=json"], "final_package_inventory")
        actual = {x["name"].lower().replace("_", "-").replace(".", "-"): x["version"] for x in json.loads(final["stdout"])}
        self.drift = {"source": all(sha(self.repo / k) == v for k, v in self.snapshot["tracked_file_hashes"].items()),
            "dataset": sha(self.data) == self.native["dataset"]["verification"]["csv_sha256"],
            "gate": sha(self.repo / "research/lead_modeling/a4_a5/config/PROTOCOL_AMENDMENTS_V3.json") == self.native["gate"]["amendments_sha256"],
            "lock": sha(self.lock) == self.transport["lock_sha256"], "wheel_manifest": sha(self.wheel_manifest) == self.transport["wheelhouse_manifest_sha256"],
            "wheels": all(sha(self.wheelhouse / x["filename"]) == x["sha256"] for x in self.wheels.values()),
            "environment": actual == self.frozen["versions"]}
        save_once(self.path("final_drift_verification"), self.drift)

    def collect_resources(self):
        self.resources = resource_snapshot(self.root)
        self.resources.update(run_id=self.root.name, kaggle_context=self.context,
            scientific_release_status=self.native["gate"]["release_decision"]["status"], official_execution_authorized=False,
            legacy_filename_note="Created by code cell 13 of the revised notebook; separate from the original supplementary file")
        self.resource_path = self.path("M5_CELL13_RESOURCE_EVIDENCE")
        save_once(self.resource_path, self.resources)
        print(json.dumps({k: v for k, v in self.resources.items() if k not in ["memory_info", "proc_self_mountinfo", "cgroup_readings"]}, indent=2))

    def readiness(self):
        identity_ok = all(isinstance(self.context.get(k), str) and self.context[k].strip() for k in ["notebook_version_url", "session_identifier", "image_identifier"])
        quota_ok = all(type(self.context.get(k)) is int and self.context[k] > 0 for k in ["session_time_limit_seconds", "output_quota_bytes"])
        resources = self.resources
        commands = lambda k: k in self.commands and self.commands[k][-1]["returncode"] == 0
        official_absent = all(not Path(self.plan[k]).exists() for k in ["a4_directory", "a5_directory"])
        checks = {
            "user_designated_source_bound": self.snapshot.get("user_designated_candidate") is True,
            "complete_root_source": self.native["source"]["status"] == "PASS",
            "live_origin_main_verified": self.live["status"] == "PASS" and bool(self.live["refs"].get("refs/heads/main")),
            "pinned_origin_Hung_ref_matches_canonical": self.live["pinned_origin_Hung_ref_matches_canonical"] is True and self.live["status"] == "PASS",
            "base64_source_and_wheel_transport_verified": self.transport_verification["status"] == "PASS",
            "audited_python_and_package_profile_exact": platform.python_version() == self.transport["profile"]["python_version"] and self.frozen["versions"] == self.resolution["versions"],
            "environment_versions_imports_requirements": self.native["environment"]["status"] == "PASS" and self.diagnostic["status"] == "PASS",
            "offline_hashed_environment_replay": self.replay["status"] == "PASS",
            "pip_check": self.frozen["pip_check"],
            "canonical_dataset_and_exact_shared_split": self.native["dataset"]["status"] == "PASS",
            "canonical_verifier_cli": commands("canonical_shared_split_cli"),
            "native_authorization_gate_inspected_and_enforced": self.native["gate"]["status"] == "PASS" and self.native["gate"]["gate_enforced"] is True,
            "synthetic_actual_XGBoost_sklearn_SHAP_LIME": self.native["compatibility"]["status"] == "PASS",
            "regression_295_passed": self.regression["status"] == "PASS",
            "source_compileall": commands("source_compileall"),
            "source_dataset_gate_unchanged": all(self.drift[k] for k in ["source", "dataset", "gate"]),
            "environment_unchanged": self.drift["environment"], "lock_and_wheelhouse_unchanged": all(self.drift[k] for k in ["lock", "wheel_manifest", "wheels"]),
            "target_runtime_resources_recorded": bool(resources["host_cpu_count"]) and bool(resources["memory_info"]) and resources["filesystem"]["free_bytes"] > 0,
            "kaggle_session_identity_recorded": identity_ok, "kaggle_session_quotas_recorded": quota_ok,
            "official_commands_prepared_only": self.plan["official_a4_or_a5_executed"] is False and official_absent,
            "all_preparation_steps_successful": all(s["status"] == "PASS" for s in self.steps),
        }
        blockers = [k for k, v in checks.items() if not v]
        return {"status": "PREFLIGHT CHECKS PASSED — EXPORT VERIFICATION PENDING" if not blockers else "BLOCKED — PREFLIGHT INCOMPLETE",
            "scope": "PREFLIGHT_ONLY", "run_id": self.root.name, "checks": checks, "preflight_blockers": blockers,
            "source_commit": self.transport["approved_commit"], "source_tree": self.transport["approved_tree"],
            "source_archive_sha256": self.snapshot["archive_sha256"], "hashed_environment_lock_sha256": sha(self.lock),
            "dataset_sha256": self.native["dataset"]["verification"]["csv_sha256"], "split_archive_sha256": self.native["dataset"]["verification"]["archive_sha256"],
            "scientific_release_status": self.native["gate"]["release_decision"], "official_execution_authorized": False,
            "official_a4_or_a5_executed": False, "official_experiment_success_established": False,
            "full_data_runtime_and_official_explanations_established": False,
            "native_artifact_paths": self.artifact_paths, "resource_evidence_path": str(self.resource_path.relative_to(self.root)),
            "kaggle_context": self.context, "run_version_relationship_requires_external_review": True,
            "full_run_capacity_review": "PENDING; measurements and recorded limits do not establish full-workload feasibility",
            "next_step": "Review actual clean Kaggle evidence and missing metadata; obtain separate scientific release approval. No official commands are executed here."}

    def export(self, incomplete=False):
        export_dir = self.root / ("exports_" + uuid.uuid4().hex[:12])
        export_dir.mkdir(exist_ok=False)
        if incomplete:
            report = {"status": "BLOCKED — PREFLIGHT INCOMPLETE", "scope": "FAILED_ATTEMPT_EVIDENCE_ONLY", "run_id": self.root.name,
                "steps": self.steps, "preflight_blockers": ["fatal_preparation_step"], "scientific_release_status": "PENDING",
                "official_execution_authorized": False, "official_a4_or_a5_executed": False}
        else:
            report = self.readiness()
        save_once(export_dir / "M5_PREFLIGHT_CHECKS.json", report)
        runtime_manifest = None
        if not incomplete:
            runtime_manifest = export_dir / "runtime_manifest.json"
            save_once(runtime_manifest, {"schema": "M5_PREFLIGHT_RUNTIME_V2", "run_id": self.root.name, "recorded_at_utc": now(),
                "scope": "PREFLIGHT_ONLY", "source_commit": self.transport["approved_commit"], "source_tree": self.transport["approved_tree"],
                "source_archive_sha256": self.snapshot["archive_sha256"], "source_manifest_sha256": sha(self.snapshot_path),
                "transport_manifest_sha256": self.manifest_sha, "hashed_lock_sha256": sha(self.lock),
                "wheelhouse_manifest_sha256": sha(self.wheel_manifest), "installed_distributions": self.frozen["versions"],
                "python_version": platform.python_version(), "python_full_version": sys.version,
                "base_python_launcher": sys.executable, "frozen_python_launcher": str(self.python), "python_binary_sha256": sha(self.python),
                "platform": platform.platform(), "kaggle_context": self.context,
                "resource_evidence_path": str(self.resource_path.relative_to(self.root)), "native_artifact_paths": self.artifact_paths,
                "command_evidence_paths": {k: [c["evidence_path"] for c in v] for k, v in self.commands.items()},
                "scientific_release_decision": self.native["gate"]["release_decision"],
                "official_commands": {"a4": self.plan["a4_command"], "a5": self.plan["a5_command"]},
                "official_commands_executed": False, "official_execution_authorized": False})
        files = [p for base in [self.evidence, self.preparation, self.environment, *self.root.glob("SYNTHETIC_ONLY_compatibility_*")]
                 if base.exists() for p in base.rglob("*") if p.is_file() and not p.is_symlink()]
        files += [export_dir / "M5_PREFLIGHT_CHECKS.json"]
        if runtime_manifest is not None:
            files.append(runtime_manifest)
        files = sorted(set(files))
        hashes = {str(p.relative_to(self.root)): sha(p) for p in files}
        index = export_dir / "artifact_inventory.json"
        save_once(index, {"scope": "M5_PREFLIGHT_ONLY", "run_id": self.root.name, "file_hashes": hashes, "official_a4_or_a5_executed": False})
        archive_path = export_dir / (self.root.name + ("_failed_attempt_export.zip" if incomplete else "_preflight_export.zip"))
        if shutil.disk_usage(self.root).free < sum(p.stat().st_size for p in files) + 100_000_000:
            save_once(export_dir / "EXPORT_BLOCKED.json", {"reason": "Insufficient measured filesystem headroom for a complete export", "official_a4_or_a5_executed": False})
            raise RuntimeError("Preserve the working directory; insufficient space for evidence export")
        expected = dict(hashes, **{str(index.relative_to(self.root)): sha(index)})
        with zipfile.ZipFile(archive_path, "x", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
            for path in [*files, index]:
                z.write(path, str(path.relative_to(self.root)))
        with zipfile.ZipFile(archive_path) as z:
            validate_zip(z, expected)
            for name, digest in expected.items():
                h = hashlib.sha256()
                with z.open(name) as f:
                    for block in iter(lambda: f.read(1024 * 1024), b""):
                        h.update(block)
                if h.hexdigest() != digest or sha(self.root / name) != digest:
                    raise ValueError("Immutable export verification failed: " + name)
        checksum = {"archive": archive_path.name, "sha256": sha(archive_path), "bytes": archive_path.stat().st_size,
                    "artifact_inventory_sha256": sha(index), "members": len(expected)}
        save_once(export_dir / "export_checksum.json", checksum)
        final = dict(report, export=checksum)
        final["checks"] = dict(report.get("checks", {}), artifact_export_integrity=True)
        if not incomplete and not report["preflight_blockers"]:
            final["status"] = "READY FOR OFFICIAL RELEASE REVIEW"
        save_once(export_dir / "M5_KAGGLE_READINESS.json", final)
        print("Download:", archive_path, index, export_dir / "export_checksum.json", export_dir / "M5_KAGGLE_READINESS.json")
        print("Review status:", final["status"], "; scientific authorization remains PENDING")
        return final
