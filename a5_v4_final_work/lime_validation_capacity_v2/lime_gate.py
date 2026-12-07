import datetime,hashlib,json,pathlib

def filehash(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()

def implementation_hash():
 root=pathlib.Path(__file__).resolve().parent
 manifest=root/'source_manifest.json'
 m=json.loads(manifest.read_text())
 if m.get('schema')!='A5_V4_LIME_CAPACITY_SOURCE_2':raise PermissionError('source manifest schema mismatch')
 for name,digest in m['files'].items():
  path=(root/name).resolve()
  if root not in path.parents or filehash(path)!=digest:raise PermissionError('source implementation mismatch')
 return filehash(manifest)

def approval_check(protocol,approval,models):
 p=json.loads(pathlib.Path(protocol).read_text());a=json.loads(pathlib.Path(approval).read_text())
 if a.get('fixture') is not None or a.get('schema')!='A5_V4_LIME_CAPACITY_APPROVAL_2' or a.get('status')!='APPROVED' or a.get('implementation_manifest_sha256')!=implementation_hash() or a.get('protocol_sha256')!=filehash(protocol) or a.get('approved_models')!=p['models'] or models!=p['models'] or a.get('scope')!=p['scope']:raise PermissionError('LIME capacity approval or scope mismatch')
 for k in ('reviewer','approved_at_utc','reference','output_custody','access_restrictions'):
  v=a.get(k)
  if not isinstance(v,str) or not v.strip() or 'FIXTURE' in v.upper() or 'SYNTHETIC' in v.upper():raise PermissionError('missing authentic approval field '+k)
 try:
  if datetime.datetime.fromisoformat(a['approved_at_utc'].replace('Z','+00:00')).utcoffset()!=datetime.timedelta(0):raise ValueError()
 except (ValueError,TypeError):raise PermissionError('invalid UTC timestamp')
 return p,a
