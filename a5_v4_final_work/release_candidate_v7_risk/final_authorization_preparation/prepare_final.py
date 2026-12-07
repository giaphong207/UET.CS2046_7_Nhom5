#!/usr/bin/env python3
"""Transcribe authentic reviewer records and stage one validated runtime. No model/data access."""
import datetime, hashlib, json, os, pathlib, shutil, sys, tempfile
ROOT = pathlib.Path(__file__).resolve().parent
PROJECT = ROOT.parent
sys.path.insert(0, str(PROJECT / 'src'))
from manual_governance import digest, validate

SUBJECT = 'ffda0da9fb1a252442e05456ed8be65c7ef8e1c95115875e16fcf807ac6157e9'
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def read(path):
    return json.loads(path.read_text())
def ask(label):
    value = input(label + ': ').strip()
    if not value or any(x in value.upper() for x in ('PENDING','UNKNOWN','REPLACE','SYNTHETIC','FIXTURE')):
        raise ValueError('Missing or placeholder value: ' + label)
    return value
def yes(label):
    if input(label + ' [type YES]: ').strip() != 'YES':
        raise ValueError('Required confirmation not given: ' + label)
def utc(value):
    d = datetime.datetime.fromisoformat(value.replace('Z', '+00:00'))
    if d.utcoffset() != datetime.timedelta(0) or d > datetime.datetime.now(datetime.timezone.utc):
        raise ValueError('Timestamp must be UTC and not in the future')
    return d

def main():
    a = read(ROOT / 'authorization.json')
    if a['status'] != 'PENDING' or digest(a['subject']) != SUBJECT or a['subject_sha256'] != SUBJECT:
        raise ValueError('Unexpected authorization template or subject')
    for key, filename in [('qa_evidence_sha256','reviewed_qa_evidence.zip'), ('capacity_evidence_sha256','reviewed_capacity_evidence.json')]:
        if sha(ROOT / filename) != a[key]: raise ValueError('Evidence changed: ' + filename)
    if sha(PROJECT / 'A5_V4_Candidate_v7_Source.zip') != a['subject']['candidate_source_sha256'] or sha(PROJECT / 'A5_V4_Official_FINAL_Kaggle.ipynb') != a['subject']['notebook_sha256']:
        raise ValueError('Source or notebook hash mismatch')
    print('Subject:', SUBJECT, '\nQA SHA256:', a['qa_evidence_sha256'], '\nCapacity SHA256:', a['capacity_evidence_sha256'])
    print('Use the authenticated reviewer-controlled decision and register records. This script cannot authenticate them or enforce exclusivity.')
    path = pathlib.Path(ask('Path to actual authenticated reviewer decision record')).expanduser().resolve(strict=True)
    if not path.is_file(): raise ValueError('Decision record must be a file')
    record_hash = sha(path)
    print('Decision record file SHA256:', record_hash)
    a['reference'] = ask('Exact authorization decision reference in that record')
    a['capacity']['authenticated_decision_reference'] = ask('Exact capacity risk decision reference in that record')
    a['approved_at_utc'] = ask('Exact approval timestamp in the record (UTC ISO 8601)')
    approved = utc(a['approved_at_utc'])
    a['operator'] = ask('Designated operator in record')
    if a['operator'] != 'Hung': raise ValueError('Operator differs from reported Hung; resolve reviewer decision before proceeding')
    a['custody'] = ask('Decision and evidence custody location from record')
    a['access_restrictions'] = ask('Decision and evidence access restrictions from record')
    if ask('QA SHA256 explicitly bound by decision') != a['qa_evidence_sha256'] or ask('Capacity SHA256 explicitly bound by decision') != a['capacity_evidence_sha256']:
        raise ValueError('Decision evidence hashes do not match the prepared files')
    yes('Authentic Ngan decision independently accepts the exact subject, designated operator, governance, protocol, QA, capacity risk and limits, smoke waiver, provenance exceptions and historical exposure, and binds both hashes')
    yes('Decision explicitly accepts the uncertainty, provider restrictions, failure handling, monitoring and stop rules, private execution, exclusive operator control and no automatic retry')
    for key in ('governance_amendment_accepted','scientific_protocol_accepted','qa_accepted','capacity_accepted','smoke_waiver_accepted','provenance_exceptions_accepted'): a[key]=True
    for key in ('risk_acceptance_approved','residual_uncertainty_acknowledged','upper_bounds_and_reserve_unproven','provider_restrictions_acknowledged','failure_evidence_preserved','private_execution_required','exclusive_operator_control_required','no_automatic_retry'): a['capacity'][key]=True
    a['status']='APPROVED'
    a['decision_record_sha256']=record_hash
    regpath=pathlib.Path(ask('Path to actual external register JSON snapshot or faithful transcription')).expanduser().resolve(strict=True)
    reg=read(regpath)
    yes('Reviewer has genuinely recorded RESERVED and TEST_STARTED in the external register; this snapshot faithfully matches it, including real timestamps, prior attempts, identity and sole-operator control')
    reserved=utc(reg['reserved_at_utc']); started=utc(reg['test_started_at_utc'])
    if not approved <= reserved <= started: raise ValueError('Required chronology: approval <= RESERVED <= TEST_STARTED')
    validate(a['subject'], a, reg)
    cfg=read(ROOT/'a5_final_runtime_v6.json'); cfg['mode']='AUTHORIZED_FINAL'
    target=ROOT/'ready_runtime'
    if target.exists(): raise FileExistsError('ready_runtime already exists; preserve it and resolve before preparing another attempt')
    with tempfile.TemporaryDirectory(prefix='.stage_',dir=ROOT) as d:
        stage=pathlib.Path(d)/'ready_runtime'; stage.mkdir()
        def write(name,obj): (stage/name).write_text(json.dumps(obj,indent=2)+'\n')
        write('authorization.json',a); write('register.json',reg); write('a5_final_runtime_v6.json',cfg)
        for f in ('reviewed_qa_evidence.zip','reviewed_capacity_evidence.json'): shutil.copyfile(ROOT/f,stage/f)
        shutil.copyfile(PROJECT/'deploy/runtime/dataset-metadata.json',stage/'dataset-metadata.json')
        validate(a['subject'],read(stage/'authorization.json'),read(stage/'register.json'))
        for key,name in [('qa_evidence_sha256','reviewed_qa_evidence.zip'),('capacity_evidence_sha256','reviewed_capacity_evidence.json')]:
            if sha(stage/name)!=a[key]: raise ValueError('Staged evidence mismatch')
        os.rename(stage,target)
    print('\nValidated using unchanged v7 manual_governance.validate. This is structural validation, not authentication.')
    for name in ('a5_final_runtime_v6.json','authorization.json','register.json','reviewed_qa_evidence.zip','reviewed_capacity_evidence.json'): print(sha(target/name), name)
    print("\nUpload: kaggle datasets version -p final_authorization_preparation/ready_runtime -m 'Independently authorized successor attempt' -r skip")
    print('Attach that exact private dataset version; independent reviewer must attest the actual session and mounted hashes before cell 8.')
if __name__ == '__main__':
    try: main()
    except (ValueError, KeyError, OSError, PermissionError, json.JSONDecodeError, EOFError) as e:
        print('STOP:', e, file=sys.stderr); sys.exit(1)
