"""Verify detached Ed25519 reviewer approval against subject-pinned public key."""
import base64,hashlib,json,pathlib,subprocess,tempfile

def verify_approval(subject,record,public_key):
 raw=pathlib.Path(public_key).read_bytes()
 if hashlib.sha256(raw).hexdigest()!=subject.get('reviewer_public_key_sha256'):raise PermissionError('reviewer key mismatch')
 if record.get('schema')!='A5_V4_SIGNED_FINAL_APPROVAL_5' or record.get('status')!='APPROVED' or record.get('subject')!=subject or not all(isinstance(record.get(k),str) and record[k].strip() for k in ('reviewer','approved_at_utc','reference','custody','access_restrictions','signature_base64')):raise PermissionError('exact approval required')
 import datetime
 try:
  t=datetime.datetime.fromisoformat(record['approved_at_utc'].replace('Z','+00:00'))
  if t.utcoffset()!=datetime.timedelta(0):raise ValueError()
  sig=base64.b64decode(record['signature_base64'],validate=True)
 except (TypeError,ValueError):raise PermissionError('invalid approval format')
 unsigned={k:v for k,v in record.items() if k!='signature_base64'};message=json.dumps(unsigned,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()
 with tempfile.TemporaryDirectory() as d:
  root=pathlib.Path(d);(root/'message').write_bytes(message);(root/'signature').write_bytes(sig)
  r=subprocess.run(['openssl','pkeyutl','-verify','-pubin','-inkey',str(public_key),'-rawin','-in',str(root/'message'),'-sigfile',str(root/'signature')],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
  if r.returncode:raise PermissionError('reviewer signature verification failed')
 return record

def verify_retry_approval(subject,failed_attempt,record,public_key):
 raw=pathlib.Path(public_key).read_bytes()
 if hashlib.sha256(raw).hexdigest()!=subject.get('reviewer_public_key_sha256'):raise PermissionError('reviewer key mismatch')
 if record.get('schema')!='A5_V4_SIGNED_RETRY_APPROVAL_5' or record.get('status')!='APPROVED' or record.get('subject')!=subject or record.get('failed_attempt')!=failed_attempt or not all(isinstance(record.get(k),str) and record[k].strip() for k in ('reviewer','approved_at_utc','reference','failure_evidence','signature_base64')):raise PermissionError('exact retry approval required')
 import datetime
 try:
  t=datetime.datetime.fromisoformat(record['approved_at_utc'].replace('Z','+00:00'))
  if t.utcoffset()!=datetime.timedelta(0):raise ValueError()
  sig=base64.b64decode(record['signature_base64'],validate=True)
 except (TypeError,ValueError):raise PermissionError('invalid retry approval format')
 unsigned={k:v for k,v in record.items() if k!='signature_base64'};message=json.dumps(unsigned,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()
 with tempfile.TemporaryDirectory() as d:
  root=pathlib.Path(d);(root/'message').write_bytes(message);(root/'signature').write_bytes(sig)
  r=subprocess.run(['openssl','pkeyutl','-verify','-pubin','-inkey',str(public_key),'-rawin','-in',str(root/'message'),'-sigfile',str(root/'signature')],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
  if r.returncode:raise PermissionError('retry signature verification failed')
 return hashlib.sha256(message).hexdigest()
