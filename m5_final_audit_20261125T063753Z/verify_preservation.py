"""Read-only final preservation check; writes evidence only in this audit directory."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess

AUDIT = Path(__file__).resolve().parent
PROJECT = AUDIT.parent


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def git(*args):
    return subprocess.check_output(['git', *args], cwd=PROJECT,
        env=dict(os.environ, GIT_OPTIONAL_LOCKS='0'), text=True).strip()


def main():
    before = json.loads((AUDIT / 'preservation/workspace_before.json').read_text())
    expected = before['git_before']
    current = {'branch': git('branch', '--show-current'), 'head': git('rev-parse', 'HEAD'),
        'references': git('for-each-ref', '--format=%(refname) %(objectname)').splitlines(),
        'staged_diff': git('diff', '--cached', '--name-status'), 'worktree_status': git('status', '--porcelain')}
    expected_status = expected['worktree_status'].splitlines()
    actual_without_audit = [line for line in current['worktree_status'].splitlines() if line != '?? ' + AUDIT.name + '/']
    file_differences = []
    for name, old_sha in before['protected_existing_file_sha256'].items():
        p = PROJECT / name
        if not p.is_file() or sha(p) != old_sha:
            file_differences.append(name)
    original_differences = []
    for name, old in before['original_downloads'].items():
        p = Path(name)
        if not p.is_file() or p.stat().st_size != old['bytes'] or sha(p) != old['sha256']:
            original_differences.append(name)
    supplement = json.loads((AUDIT / 'supplementary_resource_audit.json').read_text())
    supplementary_unchanged = sha(supplement['original_path']) == supplement['sha256'] and Path(supplement['original_path']).stat().st_size == supplement['bytes']
    checks = {'branch_and_HEAD_unchanged': current['branch'] == expected['branch'] and current['head'] == expected['head'],
        'all_refs_unchanged': current['references'] == expected['references'],
        'staging_unchanged': current['staged_diff'] == expected['staged_diff'],
        'only_new_audit_directory_in_status': actual_without_audit == expected_status,
        'all_preexisting_files_unchanged': not file_differences,
        'original_downloads_unchanged': not original_differences,
        'supplementary_original_unchanged': supplementary_unchanged}
    result = {'status': 'PASS' if all(checks.values()) else 'FAIL', 'verified_at_utc': datetime.now(timezone.utc).isoformat(),
        'checks': checks, 'git_after': current, 'preserved_preexisting_files': len(before['protected_existing_file_sha256']),
        'preserved_original_downloads': len(before['original_downloads']), 'preserved_refs': len(current['references']),
        'supplementary_sha256': supplement['sha256'], 'file_differences': file_differences, 'original_download_differences': original_differences,
        'official_training_or_heldout_scoring_performed': False}
    with (AUDIT / 'preservation/workspace_after.json').open('x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'git_after'}, indent=2))
    if result['status'] != 'PASS':
        raise SystemExit(2)


if __name__ == '__main__':
    main()
