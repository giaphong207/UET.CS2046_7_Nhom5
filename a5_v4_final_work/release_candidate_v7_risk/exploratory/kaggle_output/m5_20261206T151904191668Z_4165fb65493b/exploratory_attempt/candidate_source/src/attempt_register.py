"""Synthetic-review prototype: durable append-only register on a shared POSIX mount.

A local file lock cannot establish cross-session shared custody or authenticate a human.
Production callers must independently establish those controls and authorize a release.
This module alone does not enable FINAL.
"""
import fcntl, json, os, pathlib

def transition(path, event):
 path=pathlib.Path(path)
 if not path.parent.is_dir():raise ValueError('register parent missing')
 with path.open('a+',encoding='utf8') as f:
  fcntl.flock(f,fcntl.LOCK_EX)
  try:
   f.seek(0);lines=f.readlines();events=[]
   for line in lines:
    if not line.endswith('\n'):raise ValueError('incomplete register record')
    v=json.loads(line)
    if not isinstance(v,dict) or not v.get('type') or not v.get('subject_sha256') or not v.get('attempt_id'):raise ValueError('invalid register record')
    events.append(v)
   subject=event.get('subject_sha256');attempt=event.get('attempt_id');kind=event.get('type')
   if not all(isinstance(x,str) and x.strip() for x in (subject,attempt,kind)):raise ValueError('missing event identity')
   if any(x['subject_sha256']!=subject for x in events):raise ValueError('mixed subject register')
   if kind=='test_started':
    if any(x['type']=='test_started' and x['attempt_id']==attempt for x in events):raise ValueError('attempt already exists')
    if events:
     last=events[-1]
     if last['type']!='infrastructure_failure' or last.get('metric_generated_or_viewed') is not False or not last.get('evidence_ref') or not event.get('independent_retry_authorization_ref'):raise PermissionError('retry blocked')
   elif kind in ('test_completed','infrastructure_failure'):
    if not events or events[-1]['type']!='test_started' or events[-1]['attempt_id']!=attempt:raise ValueError('missing active attempt')
    if kind=='test_completed' and not all(event.get(k) for k in ('output_inventory_sha256','verifier_sha256')):raise ValueError('completion evidence missing')
    if kind=='infrastructure_failure' and (not isinstance(event.get('metric_generated_or_viewed'),bool) or not event.get('evidence_ref')):raise ValueError('failure evidence missing')
   else:raise ValueError('invalid event type')
   f.seek(0,os.SEEK_END);f.write(json.dumps(event,sort_keys=True,separators=(',',':'))+'\n');f.flush();os.fsync(f.fileno())
  finally:fcntl.flock(f,fcntl.LOCK_UN)
