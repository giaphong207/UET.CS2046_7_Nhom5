"""Transport and approval checks; no model or data access."""
import base64,datetime,hashlib,io,json,pathlib,zipfile

def sha(data):return hashlib.sha256(data).hexdigest()
def filehash(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def require_protocol_digest(protocol_path,expected):
 if filehash(protocol_path)!=expected:raise PermissionError('protocol digest mismatch')

def approval_check(protocol_path, approval_path, *, models):
 p=json.loads(pathlib.Path(protocol_path).read_text());a=json.loads(pathlib.Path(approval_path).read_text())
 if a.get('fixture') is not None or a.get('schema')!='A5_V4_SHAP_BENCHMARK_APPROVAL_1' or a.get('status')!='APPROVED' :raise PermissionError('missing or mismatched benchmark approval')
 require_protocol_digest(protocol_path,a.get('protocol_sha256'))
 if not isinstance(models,list) or not models or models[0]!='B3' or len(set(models))!=len(models) or any(m not in ('B3','A3-10') for m in models) or models!=a.get('approved_models'):raise PermissionError('model scope mismatch')
 for k in ('evaluation_rows','background_rows','budgets','seeds'):
  if a.get(k)!=p[k]:raise PermissionError('approval mismatch: '+k)
 if a.get('data_scope')!=p['scope'] or a.get('selection_rule_approved') is not True:raise PermissionError('scope or selection rule not approved')
 for k in ('reviewer','reference','output_custody','access_restrictions','approved_at_utc'):
  if not isinstance(a.get(k),str) or not a[k].strip() or a[k].startswith('REPLACE') or 'SYNTHETIC' in a[k].upper() or 'FIXTURE' in a[k].upper():raise PermissionError('missing '+k)
 try:
  dt=datetime.datetime.fromisoformat(a['approved_at_utc'].replace('Z','+00:00'))
  if dt.utcoffset()!=datetime.timedelta(0):raise ValueError()
 except (ValueError,TypeError):raise PermissionError('invalid UTC approval time')
 limits=a.get('capacity_limits')
 if limits is not None and (not isinstance(limits,dict) or set(limits)!={'max_seconds_per_model','max_peak_rss_bytes'} or any(not isinstance(v,(int,float)) or isinstance(v,bool) or not 0<v<float('inf') for v in limits.values())):raise PermissionError('invalid capacity limits')
 return p,a

def read_zip(blob):
 with zipfile.ZipFile(io.BytesIO(blob)) as z:
  names=z.namelist()
  if len(names)!=len(set(names)):raise ValueError('duplicate member')
  for i in z.infolist():
   p=pathlib.PurePosixPath(i.filename)
   if i.is_dir() or p.is_absolute() or '..' in p.parts or '\\' in i.filename or ((i.external_attr>>16)&0o170000)==0o120000:raise ValueError('unsafe zip member')
  return {n:z.read(n) for n in names}

def recover_m0(encoded,dest):
 outer=base64.b64decode(pathlib.Path(encoded).read_bytes(),validate=True)
 if sha(outer)!='b20a79dd9d67f191c0adf7b0c05586cf6eebd11d25d8dbd6e86ae387f7610805':raise ValueError('M0 outer mismatch')
 files=read_zip(outer);m=files.pop('manifest.json')
 if sha(m)!='757f6ee8af2814a712bb6d40fdb7c8fbe7e9284dba37579ef09092daa79ed5be':raise ValueError('M0 manifest mismatch')
 manifest=json.loads(m)
 if set(files)!=set(manifest['files']) or any(sha(files[n])!=v for n,v in manifest['files'].items()):raise ValueError('M0 member mismatch')
 enc=files['a4_dev_original.zip.base64.txt'];dev=base64.b64decode(enc,validate=True)
 if sha(enc)!=manifest['dev_archive_encoded_sha256'] or sha(dev)!=manifest['dev_archive_decoded_sha256'] or sha(dev)!='a336e8c2760ab46b4beeae38b3a3beeb326190fa8aa42f02035b0e6202bc596d':raise ValueError('DEV mismatch')
 root=pathlib.Path(dest);root.mkdir();(root/'original_dev.zip').write_bytes(dev);(root/'A4_DEV_AUTHORIZATION.json').write_bytes(files['A4_DEV_AUTHORIZATION.json'])
 for n,b in read_zip(files['reviewed_a4_source.zip']).items():
  path=root/'a4'/n;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(b)
 return root
