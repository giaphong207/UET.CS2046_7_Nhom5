#!/usr/bin/env python3
"""Build reviewer drafts and import authenticated JSON records without retyping technical fields."""
import argparse
import copy
import hashlib
import json
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(HERE))
import prepare_final as prep

DECISIONS = ('governance_amendment_accepted', 'scientific_protocol_accepted', 'qa_accepted',
             'capacity_accepted', 'smoke_waiver_accepted', 'provenance_exceptions_accepted')
ACKS = ('risk_acceptance_approved', 'residual_uncertainty_acknowledged',
        'upper_bounds_and_reserve_unproven', 'provider_restrictions_acknowledged',
        'failure_evidence_preserved', 'private_execution_required',
        'exclusive_operator_control_required', 'no_automatic_retry')
LIMITS = ('time_seconds', 'memory_bytes', 'storage_bytes', 'output_bytes')

def technical():
    a = prep.read(HERE / 'authorization.json')
    cfg = prep.read(HERE / 'a5_final_runtime_v6.json')
    report = prep.read(PROJECT / 'provider_resource_review.json')
    evidence = prep.read(HERE / 'reviewed_capacity_evidence.json')
    subject = a['subject']
    if a['status'] != 'PENDING' or prep.digest(subject) != prep.SUBJECT or a['subject_sha256'] != prep.SUBJECT:
        raise ValueError('Subject/template mismatch')
    for key, filename in (('qa_evidence_sha256','reviewed_qa_evidence.zip'), ('capacity_evidence_sha256','reviewed_capacity_evidence.json')):
        if prep.sha(HERE / filename) != a[key]:
            raise ValueError('Evidence hash mismatch: ' + filename)
    for key, path in (('candidate_source_sha256', PROJECT/'A5_V4_Candidate_v7_Source.zip'), ('notebook_sha256', PROJECT/'A5_V4_Official_FINAL_Kaggle.ipynb')):
        if prep.sha(path) != subject[key]: raise ValueError('Technical file mismatch: ' + str(path))
    for key in ('notebook_version', 'run_identity', 'candidate_source_sha256'):
        if cfg[key] != subject[key]: raise ValueError('Runtime configuration mismatch: ' + key)
    if cfg['mode'] != 'SUBJECT_ONLY': raise ValueError('Base runtime must remain SUBJECT_ONLY')
    if report['subject_sha256'] != prep.SUBJECT or evidence['subject_sha256'] != prep.SUBJECT or report['run_identity'] != subject['run_identity'] or evidence['run_identity'] != subject['run_identity']:
        raise ValueError('Provider evidence identity mismatch')
    if report['capacity_decision_mode'] != a['capacity']['decision_mode'] or evidence['decision_mode'] != a['capacity']['decision_mode']:
        raise ValueError('Capacity decision mode mismatch')
    for k in LIMITS:
        if a['capacity'][k] != {'verified_limit': report['proposed_limits'][k], 'upper_estimate': None} or evidence['reviewer_reported_accepted_limits'][k] != report['proposed_limits'][k] or evidence['upper_estimates'][k] is not None:
            raise ValueError('Proposed resource limits or estimates mismatch: ' + k)
    if a['capacity']['provider_evidence_reference'] != report['documentation'] or a['capacity']['provider_evidence_reference'] != evidence['provider_documentation']['reference']:
        raise ValueError('Provider documentation reference mismatch')
    for akey, ekey in (('uncertainty_and_assumptions','uncertainty'), ('monitoring_and_stop_rules','monitoring_and_stop_rules'), ('failure_handling','failure_handling')):
        if a['capacity'][akey] != evidence[ekey]: raise ValueError('Capacity terms mismatch: ' + akey)
    return a, cfg, evidence

def drafts(a, evidence):
    decision = copy.deepcopy(a)
    # These names are reported proposals, never evidence of a decision.
    decision['reviewer'] = evidence['operator_report']['reviewer']
    decision['operator'] = 'Hung'
    decision['historical_team_exposure_accepted'] = False
    decision['draft_context'] = {'identity_and_agreement': 'Operator-reported, unauthenticated. Reviewer must independently decide and record all required facts.',
        'limits': 'Proposed for review; verified_limit is the validator field name and does not establish session capacity.',
        'instructions': 'Review all exact subject and capacity terms; leave false unless accepted. Set status APPROVED and acceptance fields true only in the authentic reviewer decision; fill actual reference, UTC timestamp, custody and restrictions.'}
    register = prep.read(HERE/'register.json')
    register['reviewer'], register['operator'] = decision['reviewer'], decision['operator']
    # An empty attempt history and control status must come from the real register.
    register['prior_attempts'] = None
    register['draft_context'] = {'identity': 'Ngan and Hung are operator-reported and require confirmation.',
        'instructions': 'Draft only, not an external register entry. Only transcribe actual reviewer-controlled events and attestations after they exist; fill actual history, even if empty.'}
    return decision, register

def write_draft(path, value):
    if path.exists():
        if prep.read(path) != value:
            print('Preserving existing edited draft; compare it with current evidence:', path, file=sys.stderr)
        return
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')

def choose(label):
    if sys.platform == 'darwin':
        script = 'POSIX path of (choose file with prompt ' + json.dumps(label) + ')'
        try:
            return pathlib.Path(subprocess.check_output(['osascript', '-e', script], text=True).strip()).expanduser().resolve(strict=True)
        except (OSError, subprocess.CalledProcessError):
            pass
    return pathlib.Path(input(label + ' path: ').strip()).expanduser().resolve(strict=True)

def check_records(a, decision, register, decision_path):
    # Reviewer must explicitly accept exact technical terms, rather than inheriting approval from the draft.
    for k in ('schema', 'subject', 'subject_sha256', 'reviewer', 'qa_evidence_sha256', 'capacity_evidence_sha256'):
        if decision.get(k) != a.get(k): raise ValueError('Decision does not bind expected ' + k)
    if decision.get('operator') != 'Hung': raise ValueError('Decision must confirm the reported operator Hung')
    if decision.get('status') != 'APPROVED' or any(decision.get(k) is not True for k in DECISIONS) or decision.get('historical_team_exposure_accepted') is not True:
        raise ValueError('All independent decisions, exact-subject approval and historical exposure acceptance required')
    cap, baseline = decision['capacity'], a['capacity']
    for k in ('provider_evidence_reference','decision_mode','uncertainty_and_assumptions','provider_restrictions','failure_handling','monitoring_and_stop_rules', *LIMITS):
        if cap.get(k) != baseline[k]: raise ValueError('Decision does not bind expected capacity term: ' + k)
    if any(cap.get(k) is not True for k in ACKS): raise ValueError('All explicit capacity acknowledgments required')
    # The unchanged gate also rejects missing references, identity, malformed hashes, bad prior attempts and register state.
    prep.validate(a['subject'], decision, register)
    approved = prep.utc(decision['approved_at_utc'])
    reserved = prep.utc(register['reserved_at_utc'])
    started = prep.utc(register['test_started_at_utc'])
    if not approved <= reserved <= started: raise ValueError('Required chronology: approval <= RESERVED <= TEST_STARTED')
    if not decision_path.is_file(): raise ValueError('Decision must be a file')

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--decision', type=pathlib.Path, help='Authenticated reviewer decision JSON')
    p.add_argument('--register', type=pathlib.Path, help='Actual external register JSON snapshot or faithful transcription')
    p.add_argument('--drafts-only', action='store_true', help='Generate reviewer drafts without preparing a runtime')
    args = p.parse_args()
    a, cfg, evidence = technical()
    decision_draft, register_draft = drafts(a, evidence)
    write_draft(HERE/'reviewer_decision_draft.json', decision_draft)
    write_draft(HERE/'external_register_draft.json', register_draft)
    print('Reviewer drafts ready:', HERE/'reviewer_decision_draft.json', 'and', HERE/'external_register_draft.json', flush=True)
    if args.drafts_only: return
    decision_path = args.decision.expanduser().resolve(strict=True) if args.decision else choose('Select authenticated reviewer decision JSON')
    register_path = args.register.expanduser().resolve(strict=True) if args.register else choose('Select actual external register JSON snapshot')
    decision_bytes, register_bytes = decision_path.read_bytes(), register_path.read_bytes()
    decision, register = json.loads(decision_bytes), json.loads(register_bytes)
    check_records(a, decision, register, decision_path)
    print('Decision SHA256:', hashlib.sha256(decision_bytes).hexdigest(), '\nRegister snapshot SHA256:', hashlib.sha256(register_bytes).hexdigest(), flush=True)
    print('Structural checks cannot authenticate records, establish their custody, or prevent concurrent execution.', flush=True)
    prep.yes('You independently authenticated Ngan’s decision and confirmed this register snapshot faithfully transcribes genuine externally recorded RESERVED and TEST_STARTED events')
    # Invoke the existing preparation flow without retyping any technical value. It repeats
    # the unchanged gate, checks local hashes and atomically stages exactly one runtime.
    with tempfile.TemporaryDirectory(prefix='.records_', dir=HERE) as temp:
        # Keep the exact checked bytes stable throughout the original preparation flow.
        temp = pathlib.Path(temp)
        decision_copy, register_copy = temp/'decision.json', temp/'register.json'
        decision_copy.write_bytes(decision_bytes); register_copy.write_bytes(register_bytes)
        inputs = [str(decision_copy), decision['reference'], decision['capacity']['authenticated_decision_reference'],
                  decision['approved_at_utc'], decision['operator'], decision['custody'], decision['access_restrictions'],
                  decision['qa_evidence_sha256'], decision['capacity_evidence_sha256'], 'YES', 'YES', str(register_copy), 'YES']
        if any('\n' in x or '\r' in x for x in inputs): raise ValueError('Record fields must be single-line')
        result = subprocess.run([sys.executable, str(HERE/'prepare_final.py')], input='\n'.join(inputs)+'\n', text=True, cwd=PROJECT)
        if result.returncode: raise ValueError('Existing preparation script rejected the records; no new attempt should be created')

if __name__ == '__main__':
    try: main()
    except (ValueError, KeyError, TypeError, OSError, EOFError, PermissionError, json.JSONDecodeError) as exc:
        print('STOP:', exc, file=sys.stderr)
        sys.exit(1)
