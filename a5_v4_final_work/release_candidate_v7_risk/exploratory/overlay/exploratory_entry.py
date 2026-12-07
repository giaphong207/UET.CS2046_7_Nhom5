"""Exploratory execution only. The official FINAL entry point is untouched."""
import datetime, hashlib, json, os, pathlib, sys, traceback, zipfile
from production_loader import subject_only, input_path
from exploratory_loader import exploratory_load
from exploratory_output import output
from exploratory_verify import verify
from output_contract import write_json, sha

STATUS = 'EXPLORATORY_NOT_INDEPENDENTLY_APPROVED'
def event(work, name, **details):
    record = {'time_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'event': name, **details}
    with (work/'access_log.jsonl').open('a') as f:
        f.write(json.dumps(record, sort_keys=True)+'\n'); f.flush(); os.fsync(f.fileno())

def run(config, work):
    work = pathlib.Path(work); work.mkdir(parents=True, exist_ok=False)
    try:
        cfg = json.loads(pathlib.Path(config).read_text())
        permission_path = input_path(cfg['team_permission'])
        permission = json.loads(permission_path.read_text())
        required = ('granted_by', 'recorded_at_utc', 'reference', 'operator', 'evidence_description')
        if permission.get('scope') != 'A5_V4_EXPLORATORY_HELD_OUT' or permission.get('permission_granted') is not True or any(not isinstance(permission.get(k), str) or not permission[k].strip() or 'REPLACE' in permission[k].upper() for k in required):
            raise PermissionError('Genuine team permission covering exploratory held-out access is required; fill the permission record from real evidence.')
        datetime.datetime.fromisoformat(permission['recorded_at_utc'].replace('Z', '+00:00'))
        if permission.get('granted_at_utc') is not None:
            datetime.datetime.fromisoformat(permission['granted_at_utc'].replace('Z', '+00:00'))
        evidence = input_path(permission_path.parent / permission['evidence_file'])
        if evidence.parent != permission_path.parent or sha(evidence) != permission['evidence_sha256']:
            raise PermissionError('Authorization message evidence missing or hash mismatch')
        (work/'authorization_message.txt').write_bytes(evidence.read_bytes())
        if permission.get('operator_attests_genuine_permission') is not True:
            raise PermissionError('The actual operator must attest that the permission is genuine and covers this use.')
        write_json(work/'team_permission_record.json', permission)
        event(work, 'PERMISSION_RECORDED', permission_sha256=sha(permission_path), reference=permission['reference'], authentication='operator attestation; not independently authenticated')
        event(work, 'DATASET_FULL_BYTE_READ_START', purpose='input integrity hashing; no row parsing yet', path=cfg['data'])
        subject, ctx = subject_only(cfg, work)
        subject['scope'] = STATUS
        subject['governance_mode'] = 'TEAM_PERMISSION_ONLY_NOT_INDEPENDENT_REVIEW'
        write_json(work/'subject.json', subject)
        event(work, 'INPUT_INTEGRITY_PASSED', dataset_sha256=subject['inputs']['dataset_sha256'])
        event(work, 'HELD_OUT_PARSE_AND_MODEL_INFERENCE_START', implication='The held-out set is exposed to this analysis; it is not a fresh untouched confirmatory test for this team. Preserve access logs and use independently protected new data for future confirmatory evaluation.')
        payload = exploratory_load(ctx)
        event(work, 'HELD_OUT_LOADED', count=len(payload['ids']))
        out = output(payload, subject, permission, work/'exploratory_output')
        import numpy as np
        with np.load(ctx['split'], allow_pickle=False) as z: ids=z['test'].copy(); train=z['train'].copy()
        thresholds={**ctx['selection']['thresholds'], 'A1':.5}; thresholds['FINAL']=thresholds['B3']; thresholds['REDUCED']=thresholds['A3-10']
        result=verify(out,subject,permission,ids,train,thresholds)
        write_json(work/'verification_report.json', result)
        event(work, 'ANALYSIS_AND_CONTENT_VERIFICATION_COMPLETE', result=result['status'])
        archive=work/'exploratory_export.zip'
        with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
            for p in sorted(work.rglob('*')):
                if p.is_symlink(): raise ValueError('symlink forbidden')
                if p.is_file() and (p.is_relative_to(out) or p.name in ('access_log.jsonl','team_permission_record.json','authorization_message.txt','subject.json','verification_report.json')):
                    z.write(p,p.relative_to(work).as_posix())
        with zipfile.ZipFile(archive) as z:
            if z.testzip() is not None or len(z.namelist()) != len(set(z.namelist())): raise ValueError('invalid export')
        (work/'exploratory_export.zip.sha256').write_text(sha(archive)+'  '+archive.name+'\n')
        print(json.dumps({'status':STATUS,'verification':result,'export':str(archive)},indent=2))
    except BaseException:
        event(work, 'FAILED', error=traceback.format_exc(), note='Preserve partial outputs and access log; held-out access may have occurred.')
        raise
if __name__=='__main__':
    run(sys.argv[1], sys.argv[2])
