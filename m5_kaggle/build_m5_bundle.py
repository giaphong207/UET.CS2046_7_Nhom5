"""Build an M5 draft from a complete, explicit Git commit without changing Git.

This reads Git objects, creates a source archive and notebook, and never fetches,
checks out, commits, pushes, merges, trains, or changes the release amendment.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import textwrap
import zipfile


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def stage_support(output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    source = Path(__file__).resolve().parent
    names = ["m5_preflight.py", "build_m5_bundle.py", "requirements-kaggle-core.constraints.txt",
             "requirements-kaggle-tools.constraints.txt", "ENVIRONMENT_DATASET_CHECKLIST.md",
             "OFFICIAL_A4_A5_EXECUTION_PLAN.md", "M5_EXECUTION_READINESS_REPORT.md",
             "validate_m5_preparation.py"]
    for name in names:
        if (source / name).is_file() and not (output / name).exists():
            shutil.copyfile(source / name, output / name)


def notebook(manifest, support_hashes, manifest_hash):
    cells = []

    def markdown(value):
        cells.append({"cell_type": "markdown", "metadata": {},
                      "source": textwrap.dedent(value).strip() + "\n"})

    def code(value):
        cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                      "outputs": [], "source": textwrap.dedent(value).strip() + "\n"})

    source_description = (
        f"The complete root source candidate is {manifest['candidate_commit']}. "
        "Its designation and Git observations are recorded in the source manifest."
        if manifest.get("candidate_commit") else
        "**Source binding is required.** The user requested another approved V3 commit, "
        "but its full hash has not been supplied. This template stops before source "
        "copy or package installation until a bound bundle is built."
    )
    markdown(f"""
        # M5 — Official Kaggle execution readiness

        **Draft blocked for release review. No official A4/A5 has been executed.**
        {source_description}
        Preparation requires the **complete root repository**. The observed local
        checkout and cached origin/main reverted the prior V3 integration. This bundle
        uses the designated reviewed source; a live upstream check remains required.

        Run All performs setup, immutable input checks, dependency checks, the V3
        regression suite, and **synthetic-only** XGBoost/sklearn/SHAP/LIME compatibility
        checks. It prints official commands and exports preflight evidence. It cannot
        execute the official commands. The native scientific authorization gate is
        inspected without changing it. The historical reference status is **PENDING**;
        the designated source's actual decision is verified at runtime.

        Attach `m5_kaggle_preparation_bundle.zip` as a **private** Kaggle input (Kaggle
        may unpack it automatically), and attach the original dataset separately:
        https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset
        Use Linux x86_64, a Python **3.11 or later** interpreter, CPU execution, and Internet
        enabled for package resolution and the read-only upstream check. The first
        resolution is a candidate environment; the notebook then builds a wheelhouse,
        hashes a complete lock, and verifies an offline replay before declaring it usable.
        Actual Kaggle installation, SHAP/LIME, and full-run resource needs remain pending.
        Fill `KAGGLE_CONTEXT` in cell 1 with actual notebook/session/image identifiers
        and session/output limits. Missing values keep readiness blocked. Recording
        limits does not establish full-data runtime capacity; review it before execution.
        Keep the preparation and exports private until research release review.

        If Python, installation, hashes, split order, compatibility, or regression checks
        fail, retain the evidence and correct the input/environment through review.
        Do not relax constraints or scientific checks to obtain a green status.
    """)

    code("""
        # 1. Standard-library setup; set runtime context and explicit paths when needed.
        from datetime import datetime, timezone
        from pathlib import Path
        import hashlib, json, os, platform, shutil, subprocess, sys, tarfile, uuid, zipfile

        PREPARATION_INPUT = None  # Optional directory containing source_snapshot_manifest.json.
        DATA_OVERRIDE = None      # Optional canonical CSV path under /kaggle/input.
        # Record actual Kaggle UI/runtime values. Missing values keep release review blocked.
        # These describe this preparation session and do not grant scientific authorization.
        KAGGLE_CONTEXT = {
            'notebook_version_url': None,
            'session_identifier': None,
            'image_identifier': os.environ.get('KAGGLE_KERNEL_DOCKER_IMAGE'),
            'session_time_limit_seconds': None,
            'output_quota_bytes': None,
        }
        INPUT_ROOT = Path('/kaggle/input').resolve()
        WORKING_ROOT = Path('/kaggle/working').resolve()
        if not INPUT_ROOT.is_dir() or not WORKING_ROOT.is_dir():
            raise RuntimeError('Execute the preparation notebook in Kaggle; no local fallback is used.')
        RUN_ID = 'm5_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '_' + uuid.uuid4().hex[:12]
        RUN_ROOT = WORKING_ROOT / RUN_ID
        RUN_ROOT.mkdir(exist_ok=False)
        EVIDENCE = RUN_ROOT / 'evidence'
        EVIDENCE.mkdir(exist_ok=False)
        ENVIRONMENT = RUN_ROOT / 'environment'
        ENVIRONMENT.mkdir(exist_ok=False)
        CACHE = RUN_ROOT / 'cache'
        CACHE.mkdir(exist_ok=False)
        RUN_ENV = dict(os.environ)
        RUN_ENV.update(PYTHONHASHSEED='42', MPLBACKEND='Agg',
                       MPLCONFIGDIR=str(CACHE / 'matplotlib'), PIP_CACHE_DIR=str(CACHE / 'pip'),
                       NUMBA_CACHE_DIR=str(CACHE / 'numba'))

        def sha256_file(path):
            value = hashlib.sha256()
            with Path(path).open('rb') as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b''):
                    value.update(block)
            return value.hexdigest()

        def save_json(path, value):
            with Path(path).open('x', encoding='utf-8') as handle:
                json.dump(value, handle, indent=2, allow_nan=False)
                handle.write('\n')

        COMMAND_RESULTS = {}
        def capture(command, label, *, cwd=None, timeout=None, required=True):
            # Preparation has an additional refusal guard. Native scientific checks stay intact.
            forbidden = {'run_a4.py', 'run_a5.py', 'diabetes-a4', 'diabetes-a5'}
            if any(Path(str(argument)).name in forbidden for argument in command):
                raise RuntimeError('Official A4/A5 commands may only be printed by this notebook.')
            try:
                result = subprocess.run([str(x) for x in command], cwd=cwd, env=RUN_ENV,
                                        text=True, capture_output=True, check=False, timeout=timeout)
                record = {'command': [str(x) for x in command], 'returncode': result.returncode,
                          'stdout': result.stdout, 'stderr': result.stderr}
            except (OSError, subprocess.TimeoutExpired) as exc:
                record = {'command': [str(x) for x in command], 'returncode': None, 'error': str(exc)}
            save_json(EVIDENCE / (label + '.command.json'), record)
            COMMAND_RESULTS[label] = record
            print(label, 'PASS' if record['returncode'] == 0 else 'BLOCKED')
            if required and record['returncode'] != 0:
                raise RuntimeError(label + ' failed; inspect its evidence log and keep official execution blocked.')
            return record

        setup = {'scope': 'PREFLIGHT_ONLY', 'run_id': RUN_ID, 'python': sys.version,
                 'python_executable': sys.executable, 'platform': platform.platform(),
                 'architecture': platform.machine(), 'cpu_count': os.cpu_count(),
                 'working_disk_free_bytes': shutil.disk_usage(WORKING_ROOT).free,
                 'kaggle_context': KAGGLE_CONTEXT,
                 'runtime_environment': {key: os.environ.get(key) for key in
                     ['KAGGLE_KERNEL_RUN_TYPE', 'KAGGLE_KERNEL_DOCKER_IMAGE']},
                 'official_a4_or_a5_executed': False}
        save_json(EVIDENCE / 'setup.json', setup)
        if sys.version_info[:2] < (3, 11) or platform.system() != 'Linux' or platform.machine() != 'x86_64':
            raise RuntimeError('The merged package requires Python 3.11 or later; this Kaggle profile requires Linux x86_64.')
        print('Unique preflight output:', RUN_ROOT)
    """.replace("handle.write('\n')", "handle.write('\\n')"))

    constants = {"EXPECTED_COMMIT": manifest["candidate_commit"],
                 "ARCHIVE_NAME": manifest["archive_filename"],
                 "EXPECTED_ARCHIVE_SHA256": manifest["archive_sha256"],
                 "EXPECTED_MANIFEST_SHA256": manifest_hash,
                 "EXPECTED_SOURCE_REF": manifest.get("candidate_remote_ref"),
                 "SUPPORT_HASHES": support_hashes}
    code("# 2. Pinned source and preparation identities; regenerate the bundle after an approved source change.\n" +
         "\n".join(f"{key} = {value!r}" for key, value in constants.items()) +
         "\nif not EXPECTED_COMMIT or not EXPECTED_ARCHIVE_SHA256 or not EXPECTED_MANIFEST_SHA256:\n" +
         "    raise RuntimeError('Source binding required: provide the full approved V3 commit hash and build a bound M5 bundle. No release source is presumed.')\n")

    code("""
        # 3. Discover the complete preparation input and safely copy its root source archive.
        def verified_manifests(parent):
            return [p for p in sorted(Path(parent).rglob('source_snapshot_manifest.json'))
                    if p.is_file() and sha256_file(p) == EXPECTED_MANIFEST_SHA256]

        if PREPARATION_INPUT is not None:
            candidates = verified_manifests(Path(PREPARATION_INPUT))
        else:
            candidates = verified_manifests(INPUT_ROOT)
        if not candidates and PREPARATION_INPUT is None:
            bundles = sorted(INPUT_ROOT.rglob('m5_kaggle_preparation_bundle.zip'))
            if len(bundles) != 1:
                raise RuntimeError('Attach one complete M5 preparation bundle or set PREPARATION_INPUT.')
            unpacked = RUN_ROOT / 'attached_preparation'
            unpacked.mkdir(exist_ok=False)
            with zipfile.ZipFile(bundles[0]) as archive:
                seen = set()
                for entry in archive.infolist():
                    relative = Path(entry.filename)
                    target = (unpacked / relative).resolve()
                    if (relative.is_absolute() or '..' in relative.parts or unpacked not in target.parents
                            or (entry.external_attr >> 16) & 0o170000 == 0o120000 or target in seen):
                        raise RuntimeError('Unsafe or duplicate preparation ZIP entry: ' + entry.filename)
                    seen.add(target)
                    if entry.is_dir():
                        target.mkdir(parents=True, exist_ok=True)
                    else:
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with archive.open(entry) as source, target.open('xb') as output:
                            shutil.copyfileobj(source, output)
            candidates = verified_manifests(unpacked)
        if len(candidates) != 1:
            raise RuntimeError('Preparation input is missing or ambiguous; select its exact directory.')
        attached = candidates[0].parent
        PREPARATION = RUN_ROOT / 'preparation'
        PREPARATION.mkdir(exist_ok=False)
        for name, expected in SUPPORT_HASHES.items():
            path = attached / name
            if not path.is_file() or sha256_file(path) != expected:
                raise RuntimeError('Preparation checksum mismatch: ' + name)
            shutil.copyfile(path, PREPARATION / name)
        shutil.copyfile(candidates[0], PREPARATION / 'source_snapshot_manifest.json')
        SOURCE_MANIFEST = PREPARATION / 'source_snapshot_manifest.json'
        SNAPSHOT = json.loads(SOURCE_MANIFEST.read_text())
        if SNAPSHOT['candidate_commit'] != EXPECTED_COMMIT:
            raise RuntimeError('Candidate commit differs from this notebook.')
        source_archive = attached / ARCHIVE_NAME
        if sha256_file(source_archive) != EXPECTED_ARCHIVE_SHA256:
            raise RuntimeError('Complete root source archive checksum mismatch.')
        shutil.copyfile(source_archive, PREPARATION / ARCHIVE_NAME)
        # Copy user-facing preparation documents when they are attached.
        for name in ['M5_Kaggle_Preparation.ipynb', 'ENVIRONMENT_DATASET_CHECKLIST.md',
                     'OFFICIAL_A4_A5_EXECUTION_PLAN.md', 'M5_EXECUTION_READINESS_REPORT.md']:
            if (attached / name).is_file():
                shutil.copyfile(attached / name, PREPARATION / name)
        REPO_ROOT = RUN_ROOT / 'UET.CS2046_7_Nhom5'
        REPO_ROOT.mkdir(exist_ok=False)
        with tarfile.open(PREPARATION / ARCHIVE_NAME, 'r:gz') as archive:
            seen = set()
            for entry in archive.getmembers():
                relative = Path(entry.name)
                target = (REPO_ROOT / relative).resolve()
                if (relative.is_absolute() or '..' in relative.parts or REPO_ROOT not in target.parents
                        or target in seen or not (entry.isdir() or entry.isfile())):
                    raise RuntimeError('Unsafe or duplicate source archive entry: ' + entry.name)
                seen.add(target)
                if entry.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    if entry.name not in SNAPSHOT['tracked_file_hashes']:
                        raise RuntimeError('Source archive contains an unlisted file.')
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with archive.extractfile(entry) as source, target.open('xb') as output:
                        shutil.copyfileobj(source, output)
        for name, expected in SNAPSHOT['tracked_file_hashes'].items():
            if sha256_file(REPO_ROOT / name) != expected:
                raise RuntimeError('Root repository asset checksum mismatch: ' + name)
        os.chdir(REPO_ROOT)
        print('Full repository root:', REPO_ROOT)
        print('Verified tracked files:', len(SNAPSHOT['tracked_file_hashes']))
    """)

    code("""
        # 4. Read-only live origin/main and source-ref lookup; the source COMMIT stays frozen.
        remote = capture(['git', 'ls-remote', 'https://github.com/giaphong207/UET.CS2046_7_Nhom5.git',
                          'refs/heads/main', *([EXPECTED_SOURCE_REF] if EXPECTED_SOURCE_REF else [])],
                         'origin_main_lookup', timeout=30, required=False)
        rows = remote.get('stdout', '').strip().splitlines()
        live_refs = {}
        if remote['returncode'] == 0:
            for row in rows:
                fields = row.split()
                if len(fields) == 2 and len(fields[0]) == 40 and all(c in '0123456789abcdef' for c in fields[0]):
                    live_refs[fields[1]] = fields[0]
        live_commit = live_refs.get('refs/heads/main')
        source_ref_head = live_refs.get(EXPECTED_SOURCE_REF)
        LIVE_SOURCE = {'status': 'PASS' if live_commit else 'BLOCKED',
                       'expected_candidate': EXPECTED_COMMIT, 'live_origin_main': live_commit,
                       'source_ref': EXPECTED_SOURCE_REF, 'live_source_ref_head': source_ref_head,
                       'source_ref_head_matches_candidate': source_ref_head == EXPECTED_COMMIT,
                       'observed_local_git': SNAPSHOT['git_observation'],
                       'reason': None if live_commit else 'Latest origin/main remains unverified.',
                       'source_policy': 'Use the user-designated immutable commit; record moving refs without changing the candidate.'}
        save_json(EVIDENCE / 'live_source.json', LIVE_SOURCE)
        print(json.dumps(LIVE_SOURCE, indent=2))
    """)

    markdown("""
        Package installation is confined to two new virtual environments. The first
        resolves the merged `[dev,explain]` requirements under the observed core and
        tool constraints. SHAP, LIME, numba and their transitive dependencies are **not
        claimed locked or compatible until this target runtime passes**. The second
        environment replays only hashed wheels without Internet. Official commands
        will refer to that second environment. Keep its exact Python and package
        versions unchanged between A4 and A5.
    """)

    code("""
        # 5. Candidate resolution and complete dependency installation from the ROOT repository.
        RESOLVE_VENV = RUN_ROOT / 'venv_resolution'
        capture([sys.executable, '-m', 'venv', RESOLVE_VENV], 'create_resolution_venv')
        RESOLVE_PYTHON = RESOLVE_VENV / 'bin/python'
        CORE_CONSTRAINTS = PREPARATION / 'requirements-kaggle-core.constraints.txt'
        TOOL_CONSTRAINTS = PREPARATION / 'requirements-kaggle-tools.constraints.txt'
        tool_requirements = [line.strip() for line in TOOL_CONSTRAINTS.read_text().splitlines()
                             if line.strip() and not line.startswith('#')]
        capture([RESOLVE_PYTHON, '-m', 'pip', 'install', '-c', TOOL_CONSTRAINTS,
                 *tool_requirements], 'install_pinned_build_tools')
        capture([RESOLVE_PYTHON, '-m', 'pip', 'install', '--no-build-isolation',
                 '-c', CORE_CONSTRAINTS, '-c', TOOL_CONSTRAINTS,
                 '-e', str(REPO_ROOT) + '[dev,explain]'], 'install_root_dev_explain')
        resolved = capture([RESOLVE_PYTHON, '-m', 'pip', 'list', '--format=json'], 'resolved_package_list')
        packages = json.loads(resolved['stdout'])
        ROOT_DISTRIBUTION = 'uet-diabetes-research'
        def canonical_name(name):
            return name.lower().replace('_', '-').replace('.', '-')
        resolved_packages = {canonical_name(p['name']): p['version'] for p in packages
                             if canonical_name(p['name']) != ROOT_DISTRIBUTION}
        RESOLVED_REQUIREMENTS = ENVIRONMENT / 'requirements-resolved.txt'
        with RESOLVED_REQUIREMENTS.open('x') as handle:
            handle.write(''.join(name + '==' + version + '\n' for name, version in sorted(resolved_packages.items())))
        frozen = capture([RESOLVE_PYTHON, '-m', 'pip', 'freeze', '--all'], 'resolution_pip_freeze')
        with (ENVIRONMENT / 'pip-freeze-resolution.txt').open('x') as handle:
            handle.write(frozen['stdout'])
        inspected = capture([RESOLVE_PYTHON, '-m', 'pip', 'inspect', '--local'], 'resolution_pip_inspect')
        save_json(ENVIRONMENT / 'pip-inspect-resolution.json', json.loads(inspected['stdout']))
        print('Candidate SHAP/LIME versions:', {key: resolved_packages.get(key) for key in ['shap', 'lime', 'numba', 'llvmlite']})
    """.replace("version + '\n'", "version + '\\n'"))

    lock_script = textwrap.dedent(r"""
        import hashlib, json, platform, sys
        from pathlib import Path
        from packaging.utils import canonicalize_name, parse_wheel_filename
        wheels, requirements, lock_path, manifest_path = map(Path, sys.argv[1:])
        expected = dict(line.strip().split('==', 1) for line in requirements.read_text().splitlines() if line.strip())
        found = {}
        for path in sorted(wheels.iterdir()):
            if path.suffix != '.whl':
                raise RuntimeError('Only wheels may enter the offline replay.')
            name, version, build, tags = parse_wheel_filename(path.name)
            name = canonicalize_name(name)
            if name in found or expected.get(name) != str(version):
                raise RuntimeError('Wheel distribution/version differs from the resolved environment: ' + path.name)
            value = hashlib.sha256(path.read_bytes()).hexdigest()
            found[name] = {'version': str(version), 'filename': path.name, 'sha256': value,
                           'tags': sorted(str(tag) for tag in tags)}
        if set(found) != set(expected):
            raise RuntimeError('Offline wheelhouse is incomplete.')
        with lock_path.open('x') as handle:
            for name, item in sorted(found.items()):
                handle.write(name + '==' + item['version'] + ' --hash=sha256:' + item['sha256'] + '\n')
        with manifest_path.open('x') as handle:
            json.dump({'status': 'SEALED_PENDING_REPLAY', 'python': sys.version,
                       'python_version': platform.python_version(), 'platform': platform.platform(),
                       'architecture': platform.machine(), 'wheels': found}, handle, indent=2)
            handle.write('\n')
    """)
    code(textwrap.dedent("""
        # 6. Build and hash every resolved dependency wheel, including the build tools.
        WHEELHOUSE = ENVIRONMENT / 'wheelhouse'
        WHEELHOUSE.mkdir(exist_ok=False)
        capture([RESOLVE_PYTHON, '-m', 'pip', 'wheel', '--no-deps', '--no-build-isolation',
                 '--wheel-dir', WHEELHOUSE, '-r', RESOLVED_REQUIREMENTS], 'build_offline_wheelhouse')
        HASHED_LOCK = ENVIRONMENT / 'requirements-kaggle.lock'
        WHEEL_MANIFEST = ENVIRONMENT / 'wheelhouse_manifest.json'
    """) + "\nLOCK_SCRIPT = " + repr(lock_script) + "\n" + textwrap.dedent("""
        capture([RESOLVE_PYTHON, '-c', LOCK_SCRIPT, WHEELHOUSE, RESOLVED_REQUIREMENTS,
                 HASHED_LOCK, WHEEL_MANIFEST], 'seal_hashed_environment')
        print('Exact replay lock:', HASHED_LOCK)
    """))

    code("""
        # 7. Offline replay: dependencies come only from the hashed wheelhouse.
        REPLAY_VENV = RUN_ROOT / 'venv_frozen'
        capture([sys.executable, '-m', 'venv', REPLAY_VENV], 'create_replay_venv')
        PYTHON = REPLAY_VENV / 'bin/python'
        capture([PYTHON, '-m', 'pip', 'install', '--no-index', '--find-links', WHEELHOUSE,
                 '--require-hashes', '-r', HASHED_LOCK], 'offline_hashed_replay')
        # All dependencies are already replayed; root editable metadata is bound to the source archive.
        capture([PYTHON, '-m', 'pip', 'install', '--no-index', '--no-deps', '--no-build-isolation',
                 '-e', str(REPO_ROOT) + '[dev,explain]'], 'offline_root_install')
        replay = capture([PYTHON, '-m', 'pip', 'list', '--format=json'], 'replayed_package_list')
        actual = {canonical_name(p['name']): p['version'] for p in json.loads(replay['stdout'])
                  if canonical_name(p['name']) != ROOT_DISTRIBUTION}
        sealed = json.loads(WHEEL_MANIFEST.read_text())
        REPLAY = {'status': 'PASS' if actual == resolved_packages and sealed['python_version'] == platform.python_version() else 'BLOCKED',
                  'resolved_packages': resolved_packages, 'replayed_packages': actual,
                  'hashed_lock_sha256': sha256_file(HASHED_LOCK),
                  'wheelhouse_manifest_sha256': sha256_file(WHEEL_MANIFEST),
                  'python_version': platform.python_version(), 'network_used_for_replay': False}
        save_json(EVIDENCE / 'environment_replay.json', REPLAY)
        if REPLAY['status'] != 'PASS':
            raise RuntimeError('Frozen environment replay differs; do not prepare official execution from it.')
        pip_check = capture([PYTHON, '-m', 'pip', 'check'], 'frozen_pip_check', required=False)
        freeze = capture([PYTHON, '-m', 'pip', 'freeze', '--all'], 'frozen_pip_freeze')
        with (ENVIRONMENT / 'pip-freeze-frozen.txt').open('x') as handle:
            handle.write(freeze['stdout'])
        inspect = capture([PYTHON, '-m', 'pip', 'inspect', '--local'], 'frozen_pip_inspect')
        save_json(ENVIRONMENT / 'pip-inspect-frozen.json', json.loads(inspect['stdout']))

        PREFLIGHT = {}
        def verify(action, *arguments, evidence_name=None):
            name = evidence_name or action
            output = EVIDENCE / (name + '.json')
            capture([PYTHON, PREPARATION / 'm5_preflight.py', action, '--repo', REPO_ROOT,
                     '--output', output, *arguments], name + '_verification', cwd=REPO_ROOT, required=False)
            result = json.loads(output.read_text())
            PREFLIGHT[name] = result
            print(name, result['status'])
            return result

        verify('source', '--manifest', SOURCE_MANIFEST)
        verify('environment', '--constraints', CORE_CONSTRAINTS, '--target', 'kaggle')
        verify('gate')  # Native gate is called without fitting or changing the amendment.
        capture([PYTHON, '-m', 'compileall', '-q', 'src'], 'source_compileall',
                cwd=REPO_ROOT, required=False)
    """)

    code("""
        # 8. Discover the ORIGINAL binary CSV; validate full bytes before any data analysis.
        DATASET_NAME = 'diabetes_binary_health_indicators_BRFSS2015.csv'
        DATASET_SHA256 = '19f367e3e3350768f0c144c5d73ee5b355f67a57eaaa86ca7bd8aec594d8b1d0'
        paths = [Path(DATA_OVERRIDE).resolve()] if DATA_OVERRIDE is not None else sorted(INPUT_ROOT.rglob(DATASET_NAME))
        inventory = []
        for path in paths:
            if INPUT_ROOT not in path.resolve().parents or path.name != DATASET_NAME or not path.is_file():
                raise RuntimeError('Select the canonical binary CSV from a read-only /kaggle/input mount.')
            inventory.append({'path': str(path.resolve()), 'bytes': path.stat().st_size, 'sha256': sha256_file(path)})
        matches = [row for row in inventory if row['sha256'] == DATASET_SHA256]
        save_json(EVIDENCE / 'dataset_discovery.json', {'candidates': inventory, 'exact_matches': len(matches)})
        if len(matches) != 1:
            raise RuntimeError('Canonical CSV missing, mismatched, or ambiguous; attach exact bytes or set DATA_OVERRIDE.')
        DATA = Path(matches[0]['path'])
        verify('dataset', '--data', DATA)
        # Executable canonical verifier checks archive bytes, original .npy hashes, complete coverage,
        # zero original-row overlap, and exact two-stage stratified MEMBERSHIP AND ORDER.
        capture([PYTHON, REPO_ROOT / 'shared_splits/verify_shared_split.py', '--csv', DATA,
                 '--indices', REPO_ROOT / 'shared_splits/shared_split_indices.npz',
                 '--manifest', REPO_ROOT / 'shared_splits/shared_split_manifest.json'], 'canonical_shared_split_cli',
                 cwd=REPO_ROOT, required=False)
        print('Canonical dataset:', DATA)
        print('Locked split counts:', PREFLIGHT['dataset'].get('split_counts'))
    """)

    markdown("""
        The next cell tests actual installed libraries with 104 constructed toy rows.
        Only 96 synthetic rows enter estimator fits. It exercises sklearn clone/CV,
        the V3 exact-k selector, native XGBoost, trusted toy serialization, and the V3
        SHAP/LIME callbacks. Reduced SHAP budgets apply **only to this synthetic check**;
        official SHAP remains 500/100, and LIME remains 1,000 perturbations per case.
        This establishes compatibility at toy scale, not official explanations or
        full-data runtime success. No canonical row enters a compatibility fit.
    """)

    code("""
        # 9. Actual library compatibility on independent synthetic data, followed by root regressions.
        verify('compatibility', '--work-root', RUN_ROOT / 'SYNTHETIC_ONLY_compatibility')
        REGRESSION_XML = EVIDENCE / 'regression.xml'
        regression = capture([PYTHON, '-m', 'pytest', 'research/lead_modeling/a4_a5/tests', '-q',
                              '--junitxml=' + str(REGRESSION_XML)], 'v3_regression', cwd=REPO_ROOT, required=False)
        import xml.etree.ElementTree as ET
        counts = {'tests': 0, 'failures': 0, 'errors': 0, 'skipped': 0}
        if REGRESSION_XML.is_file():
            xml = ET.parse(REGRESSION_XML).getroot()
            suites = [xml] if xml.tag == 'testsuite' else list(xml.findall('testsuite'))
            counts = {key: sum(int(suite.attrib.get(key, 0)) for suite in suites) for key in counts}
        REGRESSION = {'status': 'PASS' if regression['returncode'] == 0 and counts ==
                      {'tests': 295, 'failures': 0, 'errors': 0, 'skipped': 0} else 'BLOCKED', 'counts': counts}
        save_json(EVIDENCE / 'regression_summary.json', REGRESSION)
        print('Regression:', REGRESSION)
    """)

    code("""
        # 10. Prepare immutable paired output paths and PRINT official commands. Never execute them.
        verify('plan', '--data', DATA, '--work-root', RUN_ROOT, '--manifest', SOURCE_MANIFEST)
        PLAN = PREFLIGHT['plan']
        if PLAN['status'] != 'PREPARED_NOT_EXECUTED':
            raise RuntimeError('Could not prepare a source-bound official command plan.')
        import shlex
        A4_COMMAND, A5_COMMAND = PLAN['a4_command'], PLAN['a5_command']
        A4_OUTPUT, A5_OUTPUT = Path(PLAN['a4_directory']), Path(PLAN['a5_directory'])
        if A4_OUTPUT.exists() or A5_OUTPUT.exists():
            raise RuntimeError('An official output path already exists; allocate a new paired run root.')
        print('PREPARED ONLY — scientific authorization required')
        print('cd ' + shlex.quote(str(REPO_ROOT)))
        OFFICIAL_ENVIRONMENT = {key: RUN_ENV[key] for key in
                               ['PYTHONHASHSEED', 'MPLBACKEND', 'MPLCONFIGDIR', 'NUMBA_CACHE_DIR']}
        save_json(EVIDENCE / 'official_runtime_environment.json', OFFICIAL_ENVIRONMENT)
        ENV_PREFIX = ['env', *(key + '=' + value for key, value in OFFICIAL_ENVIRONMENT.items())]
        print(shlex.join(ENV_PREFIX + A4_COMMAND))
        print(shlex.join(ENV_PREFIX + A5_COMMAND))
        print('Official release status:', PLAN['authorization']['release_decision']['status'])
    """)

    markdown("""
        Before official execution, the scientific release reviewer must explicitly
        authorize full-data A4 **training and held-out scoring**, plus A5's fixed
        paired bootstrap and SHAP/LIME analysis, for an identified source/environment
        and new paired run IDs. A4 contains test scoring after its selection lock;
        it is not a training-only CLI. Historical LightGBM test results have already
        been seen, so no untouched confirmatory-test claim is authorized.

        The exact machine gate is
        `PROTOCOL_AMENDMENTS_V3.json → decisions.official_run_release.status == APPROVED`
        via `provenance.require_official_release()`. A review-ready preflight is not
        that approval. **Do not edit PENDING to APPROVED in Kaggle**, monkeypatch the
        gate, use demo/quick/allow-smoke flags, or run a lower-level fit to evade it.
        A separately authorized reviewed source revision must record a genuine release
        decision; regenerate the archive/notebook identities and rerun preflight after
        that source change. No commit/push/merge is part of this M5 preparation.

        Only after review and release authorization should an operator use the printed
        commands outside this preparation notebook. Execute A4 once, preserve its entire
        directory and selection lock, confirm it completed, then execute A5 in the same
        environment/source. A5 validates original cases, labels, probabilities, artifact
        hashes and model-library versions before trusted model loading; it performs no
        refit or selection. Preserve failed/partial outputs and use new paths on retries.
        Do not reduce trials/CV, feature budgets, thresholds, bootstrap pairs or SHAP/LIME
        budgets to fit a session quota. Review resources and exports before execution.
    """)

    code("""
        # 11. Preflight checks before export. Scientific approval is reported separately.
        # Check that source, dataset, and environment have not drifted during verification.
        verify('source', '--manifest', SOURCE_MANIFEST, evidence_name='source_final')
        current_hashes = {name: sha256_file(REPO_ROOT / name) for name in SNAPSHOT['tracked_file_hashes']}
        source_unchanged = current_hashes == SNAPSHOT['tracked_file_hashes'] and PREFLIGHT['source_final']['status'] == 'PASS'
        data_unchanged = sha256_file(DATA) == DATASET_SHA256
        gate_unchanged = sha256_file(REPO_ROOT / 'research/lead_modeling/a4_a5/config/PROTOCOL_AMENDMENTS_V3.json') == PREFLIGHT['gate'].get('amendments_sha256')
        lock_unchanged = sha256_file(HASHED_LOCK) == REPLAY['hashed_lock_sha256'] and sha256_file(WHEEL_MANIFEST) == REPLAY['wheelhouse_manifest_sha256']
        wheels_unchanged = all(sha256_file(WHEELHOUSE / item['filename']) == item['sha256']
                               for item in sealed['wheels'].values())
        final_packages = capture([PYTHON, '-m', 'pip', 'list', '--format=json'], 'final_package_inventory')
        final_versions = {canonical_name(p['name']): p['version'] for p in json.loads(final_packages['stdout'])
                          if canonical_name(p['name']) != ROOT_DISTRIBUTION}
        checks = {'user_designated_source_bound': SNAPSHOT.get('user_designated_candidate', False),
                  'complete_root_source': PREFLIGHT['source']['status'] == 'PASS',
                  'live_origin_main_verified': LIVE_SOURCE['status'] == 'PASS',
                  'environment_versions_imports_requirements': PREFLIGHT['environment']['status'] == 'PASS',
                  'offline_hashed_environment_replay': REPLAY['status'] == 'PASS',
                  'pip_check': pip_check['returncode'] == 0,
                  'canonical_dataset_and_exact_shared_split': PREFLIGHT['dataset']['status'] == 'PASS',
                  'canonical_verifier_cli': COMMAND_RESULTS['canonical_shared_split_cli']['returncode'] == 0,
                  'native_authorization_gate_inspected_and_enforced': PREFLIGHT['gate']['status'] == 'PASS',
                  'synthetic_actual_XGBoost_sklearn_SHAP_LIME': PREFLIGHT['compatibility']['status'] == 'PASS',
                  'regression_295_passed': REGRESSION['status'] == 'PASS',
                  'source_compileall': COMMAND_RESULTS['source_compileall']['returncode'] == 0,
                  'source_dataset_gate_unchanged': source_unchanged and data_unchanged and gate_unchanged,
                  'environment_unchanged': final_versions == resolved_packages,
                  'lock_and_wheelhouse_unchanged': lock_unchanged and wheels_unchanged,
                  'target_runtime_resources_recorded': bool(PREFLIGHT['environment'].get('cpu_count'))
                       and bool(PREFLIGHT['environment'].get('memory_info'))
                       and PREFLIGHT['environment'].get('disk_free_bytes', 0) > 0,
                  'kaggle_session_identity_recorded': all(isinstance(KAGGLE_CONTEXT.get(key), str)
                       and KAGGLE_CONTEXT[key].strip() for key in
                       ['notebook_version_url', 'session_identifier', 'image_identifier']),
                  'kaggle_session_quotas_recorded': all(type(KAGGLE_CONTEXT.get(key)) is int
                       and KAGGLE_CONTEXT[key] > 0 for key in
                       ['session_time_limit_seconds', 'output_quota_bytes']),
                  'official_commands_prepared_only': PLAN['official_a4_or_a5_executed'] is False
                       and not A4_OUTPUT.exists() and not A5_OUTPUT.exists()}
        blockers = [name for name, passed in checks.items() if not passed]
        RELEASE_REVIEW_STATUS = 'PREFLIGHT CHECKS PASSED — EXPORT VERIFICATION PENDING' if not blockers else 'BLOCKED — PREFLIGHT INCOMPLETE'
        readiness = {'status': RELEASE_REVIEW_STATUS, 'scope': 'PREFLIGHT_ONLY', 'run_id': RUN_ID,
                     'checks': checks, 'preflight_blockers': blockers,
                     'scientific_release_status': PREFLIGHT['gate'].get('release_decision'),
                     'official_execution_authorized': PREFLIGHT['gate'].get('official_execution_authorized', False),
                     'source_commit': EXPECTED_COMMIT, 'source_archive_sha256': EXPECTED_ARCHIVE_SHA256,
                     'hashed_environment_lock_sha256': sha256_file(HASHED_LOCK),
                     'dataset_sha256': DATASET_SHA256,
                     'split_archive_sha256': '26f95eee418ae5510ce7e2f27369f02cf3385104dadb0b327715ef924c11bae3',
                     'official_a4_or_a5_executed': False, 'official_experiment_success_established': False,
                     'full_data_runtime_and_official_explanations_established': False,
                     'next_step': 'Review complete preflight evidence, source and runtime resources; obtain separate scientific release authorization.'}
        save_json(EVIDENCE / 'M5_PREFLIGHT_CHECKS.json', readiness)
        print(json.dumps(readiness, indent=2))
    """)

    code("""
        # 12. Immutable export: evidence + complete source archive + exact lock + wheelhouse.
        # Virtual environments/caches are excluded; no official experiment outputs exist.
        EXPORTS = RUN_ROOT / 'exports'
        EXPORTS.mkdir(exist_ok=False)
        files = sorted(path for base in [EVIDENCE, ENVIRONMENT, PREPARATION,
                                        RUN_ROOT / 'SYNTHETIC_ONLY_compatibility']
                       for path in base.rglob('*') if path.is_file() and not path.is_symlink())
        file_hashes = {str(path.relative_to(RUN_ROOT)): sha256_file(path) for path in files}
        ARTIFACT_INDEX = EXPORTS / 'artifact_inventory.json'
        save_json(ARTIFACT_INDEX, {'scope': 'M5_PREFLIGHT_ONLY', 'run_id': RUN_ID,
                                 'file_hashes': file_hashes, 'official_a4_or_a5_executed': False})
        EXPORT_ARCHIVE = EXPORTS / (RUN_ID + '_preflight_export.zip')
        with zipfile.ZipFile(EXPORT_ARCHIVE, 'x', compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
            for path in [*files, ARTIFACT_INDEX]:
                archive.write(path, arcname=str(path.relative_to(RUN_ROOT)))
        for name, expected in file_hashes.items():
            if sha256_file(RUN_ROOT / name) != expected:
                raise RuntimeError('Artifact changed during export: ' + name)
        with zipfile.ZipFile(EXPORT_ARCHIVE) as archive:
            expected_members = dict(file_hashes)
            expected_members[str(ARTIFACT_INDEX.relative_to(RUN_ROOT))] = sha256_file(ARTIFACT_INDEX)
            if (len(archive.namelist()) != len(expected_members)
                    or set(archive.namelist()) != set(expected_members)):
                raise RuntimeError('Export archive membership differs from the file inventory.')
            for name, expected in expected_members.items():
                value = hashlib.sha256()
                with archive.open(name) as handle:
                    for block in iter(lambda: handle.read(1024 * 1024), b''):
                        value.update(block)
                if value.hexdigest() != expected:
                    raise RuntimeError('Export archive checksum mismatch: ' + name)
        export_checksum = {'archive': EXPORT_ARCHIVE.name,
                           'sha256': sha256_file(EXPORT_ARCHIVE),
                           'artifact_inventory_sha256': sha256_file(ARTIFACT_INDEX)}
        save_json(EXPORTS / 'export_checksum.json', export_checksum)
        # The final readiness report is external to the ZIP to avoid a circular archive hash.
        RELEASE_REVIEW_STATUS = 'READY FOR OFFICIAL RELEASE REVIEW' if not blockers else 'BLOCKED — PREFLIGHT INCOMPLETE'
        final_readiness = dict(readiness, status=RELEASE_REVIEW_STATUS,
                               checks=dict(checks, artifact_export_integrity=True),
                               export=export_checksum)
        save_json(EXPORTS / 'M5_KAGGLE_READINESS.json', final_readiness)
        print('Download and retain:', EXPORT_ARCHIVE)
        print('Download its separate export_checksum.json and artifact_inventory.json as well.')
        print('Download the final M5_KAGGLE_READINESS.json; it is issued only after export verification.')
        print('Review status:', RELEASE_REVIEW_STATUS)
    """)

    markdown("""
        Download the ZIP, both checksum/index files and final `M5_KAGGLE_READINESS.json`
        from Kaggle's **Output** panel. The ZIP contains the pre-export checks; the
        separate final report records verified export integrity and release-review status.
        Retain the notebook version, console logs and Kaggle image/session identifiers
        with them. Verify the ZIP SHA-256 after download and every indexed member after
        extraction. This export contains preflight and synthetic compatibility evidence
        only. It is not an official result bundle.

        For a future authorized A4/A5 pair, export both complete stage directories,
        their native manifests, selection lock, protocol/amendment/exposure snapshots,
        source identity and environment lock. Use a new export path, hash every file,
        and hash the final archive externally. Do not replace incomplete stage outputs
        or rerun with changed source/package versions. A5 requires the same Python
        major/minor and exact numpy/pandas/scikit-learn/xgboost/scipy/joblib versions;
        this M5 plan additionally freezes the entire installed environment.
    """)
    for index, cell in enumerate(cells):
        cell["id"] = f"m5-{index:02d}"
    return {"nbformat": 4, "nbformat_minor": 5,
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"},
                         "m5": {"scope": "PREPARATION_ONLY", "candidate_commit": manifest["candidate_commit"],
                                "official_commands_executed": False}}, "cells": cells}


def build(repo, commit, output, observation):
    repo, output = Path(repo).resolve(), Path(output).resolve()
    full_commit = subprocess.check_output(["git", "rev-parse", commit + "^{commit}"], cwd=repo, text=True).strip()
    tree = subprocess.check_output(["git", "rev-parse", full_commit + "^{tree}"], cwd=repo, text=True).strip()
    names = subprocess.check_output(["git", "ls-tree", "-r", "--name-only", full_commit],
                                    cwd=repo, text=True)
    if not names.strip():
        raise ValueError("Requested commit lacks complete V3 root assets: empty tracked tree")
    raw_tar = subprocess.check_output(["git", "archive", "--format=tar", full_commit], cwd=repo)
    contents = {}
    with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:") as archive:
        for entry in archive.getmembers():
            if entry.isfile() and not Path(entry.name).is_absolute() and ".." not in Path(entry.name).parts:
                if entry.name in contents:
                    raise ValueError("Duplicate Git archive member")
                contents[entry.name] = archive.extractfile(entry).read()
            elif not entry.isdir():
                raise ValueError("Unexpected Git archive member")
    if set(contents) != set(names.splitlines()):
        raise ValueError("Requested commit lacks complete V3 root assets: Git archive omits tracked files")
    component = "research/lead_modeling/a4_a5/"
    required = ["README.md", "pyproject.toml", "requirements.txt", "requirements-dev.txt", "requirements-explain.txt",
                "src/diabetes_research/provenance.py", component + "README.md",
                component + "config/A2_protocol_v3.yaml", component + "config/PROTOCOL_AMENDMENTS_V3.json",
                component + "scripts/run_a4.py", component + "scripts/run_a5.py",
                "shared_splits/shared_split_indices.npz", "shared_splits/shared_split_manifest.json",
                "shared_splits/verify_shared_split.py"]
    missing = sorted(set(required) - set(contents))
    if missing:
        raise ValueError("Requested commit lacks complete V3 root assets: " + ", ".join(missing))
    fixed_archive_hash = "26f95eee418ae5510ce7e2f27369f02cf3385104dadb0b327715ef924c11bae3"
    fixed_dataset_hash = "19f367e3e3350768f0c144c5d73ee5b355f67a57eaaa86ca7bd8aec594d8b1d0"
    active_split = json.loads(contents["shared_splits/shared_split_manifest.json"])
    if (sha(contents["shared_splits/shared_split_indices.npz"]) != fixed_archive_hash
            or active_split["expected_dataset_full_sha256_from_user_terminal"] != fixed_dataset_hash
            or active_split["sizes"] != {"train": 177576, "validation": 38052, "test": 38052}
            or active_split["original_n_rows"] != 253680):
        raise ValueError("Requested source differs from the locked canonical dataset/split contract")
    tracked = {name: sha(raw) for name, raw in sorted(contents.items())}
    native_names = [name for name in contents if (
        (name.startswith("src/diabetes_research/") and name.count("/") == 2 and name.endswith(".py")) or
        (name.startswith(component + "scripts/") and name.count("/") == 4 and name.endswith(".py")) or
        (name.startswith(component + "notebooks/") and name.count("/") == 4 and name.endswith(".ipynb")) or
        (name.startswith("shared_splits/") and name.count("/") == 1 and Path(name).suffix in [".py", ".npz", ".json"]) or
        name in [component + "config/A2_protocol_v3.yaml", component + "config/PROTOCOL_AMENDMENTS_V3.json", "pyproject.toml"] or
        (name.startswith("requirements") and name.count("/") == 0 and name.endswith(".txt")) or
        (name.startswith(component + "requirements") and name.count("/") == 3 and name.endswith(".txt")))]
    native = {name: tracked[name] for name in sorted(native_names)}
    amendments = json.loads(contents[component + "config/PROTOCOL_AMENDMENTS_V3.json"])
    source_name = "uet_diabetes_v3_" + full_commit[:12] + "_root.tar.gz"
    compressed = gzip.compress(raw_tar, mtime=0)
    manifest = {"schema_version": 1, "scope": "M5_PREPARATION_ONLY_NOT_APPROVED_RELEASE",
                "candidate_commit": full_commit, "candidate_tree": tree,
                "candidate_remote_ref": observation.get("candidate_remote_ref"),
                "archive_filename": source_name, "archive_sha256": sha(compressed),
                "tracked_file_hashes": tracked,
                "tracked_files_sha256": sha(json.dumps(tracked, sort_keys=True, separators=(",", ":")).encode()),
                "native_source_files_sha256": sha(json.dumps(native, sort_keys=True, separators=(",", ":")).encode()),
                "native_source_file_hashes": native,
                "protocol_sha256": tracked[component + "config/A2_protocol_v3.yaml"],
                "amendments_sha256": tracked[component + "config/PROTOCOL_AMENDMENTS_V3.json"],
                "official_release_decision": amendments["decisions"]["official_run_release"],
                "git_observation": observation,
                "user_designated_candidate": observation.get("user_designated_candidate_commit") == full_commit,
                "archive_contains_dataset_or_run_results": False,
                "official_a4_or_a5_executed": False,
                "archive_basis": "All tracked root repository files from explicit commit; no .git, ignored datasets, venvs or results"}
    stage_support(output)
    manifest_raw = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode()
    support_names = ["m5_preflight.py", "requirements-kaggle-core.constraints.txt", "requirements-kaggle-tools.constraints.txt"]
    support_hashes = {name: sha((output / name).read_bytes()) for name in support_names}
    nb = notebook(manifest, support_hashes, sha(manifest_raw))
    generated = {source_name: compressed, "source_snapshot_manifest.json": manifest_raw,
                 "M5_Kaggle_Preparation.ipynb": (json.dumps(nb, indent=2, ensure_ascii=False) + "\n").encode()}
    for name, raw in generated.items():
        with (output / name).open("xb") as handle:
            handle.write(raw)
    return manifest


def template(output, observation):
    output = Path(output).resolve()
    stage_support(output)
    manifest = {"candidate_commit": None, "archive_filename": None, "archive_sha256": None}
    names = ["m5_preflight.py", "requirements-kaggle-core.constraints.txt", "requirements-kaggle-tools.constraints.txt"]
    hashes = {name: sha((output / name).read_bytes()) for name in names}
    nb = notebook(manifest, hashes, None)
    with (output / "M5_Kaggle_Preparation.ipynb").open("x") as handle:
        json.dump(nb, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    state = {"status": "BLOCKED_SOURCE_BINDING_REQUIRED", "scope": "M5_PREPARATION_TEMPLATE",
             "user_requested_source": "Another approved V3 commit; full hash pending",
             "git_observation": observation, "source_archive_included": False,
             "official_a4_or_a5_executed": False,
             "next_step": "Supply the user-designated full source commit hash; build a complete source-bound bundle in a new output directory."}
    with (output / "source_binding_required.json").open("x") as handle:
        json.dump(state, handle, indent=2)
        handle.write("\n")
    return state


def package(output):
    output = Path(output).resolve()
    required = ["M5_Kaggle_Preparation.ipynb", "source_snapshot_manifest.json", "m5_preflight.py",
                "build_m5_bundle.py", "validate_m5_preparation.py",
                "requirements-kaggle-core.constraints.txt", "requirements-kaggle-tools.constraints.txt",
                "ENVIRONMENT_DATASET_CHECKLIST.md", "OFFICIAL_A4_A5_EXECUTION_PLAN.md", "M5_EXECUTION_READINESS_REPORT.md"]
    manifest_path = output / "source_snapshot_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        required.append(manifest["archive_filename"])
        scope = "M5_PREPARATION_SOURCE_BOUND"
    else:
        required.remove("source_snapshot_manifest.json")
        required.append("source_binding_required.json")
        scope = "M5_PREPARATION_TEMPLATE_SOURCE_UNBOUND"
    evidence_root = output / "evidence"
    if evidence_root.is_dir():
        required += sorted(str(path.relative_to(output)) for path in evidence_root.rglob("*")
                           if path.is_file() and not path.is_symlink())
    hashes = {name: sha((output / name).read_bytes()) for name in required}
    archive_path = output / "m5_kaggle_preparation_bundle.zip"
    with zipfile.ZipFile(archive_path, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(required):
            archive.write(output / name, arcname=name)
    index = {"scope": scope, "files": hashes,
             "bundle_filename": archive_path.name, "bundle_sha256": sha(archive_path.read_bytes()),
             "official_a4_or_a5_executed": False}
    with (output / "preparation_artifact_checksums.json").open("x") as handle:
        json.dump(index, handle, indent=2)
        handle.write("\n")
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--commit")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--git-observation", type=Path)
    parser.add_argument("--package-only", action="store_true")
    parser.add_argument("--template-only", action="store_true")
    args = parser.parse_args()
    if args.template_only:
        if not args.git_observation:
            parser.error("Template requires --git-observation")
        print(json.dumps(template(args.output, json.loads(args.git_observation.read_text())), indent=2))
    elif args.package_only:
        result = package(args.output)
        print(json.dumps({k: v for k, v in result.items() if k != "files"}, indent=2))
    else:
        if not args.repo or not args.commit or not args.git_observation:
            parser.error("Build requires --repo, --commit, and --git-observation")
        result = build(args.repo, args.commit, args.output, json.loads(args.git_observation.read_text()))
        print(json.dumps({k: v for k, v in result.items() if k not in
                          ["tracked_file_hashes", "native_source_file_hashes"]}, indent=2))


if __name__ == "__main__":
    main()
