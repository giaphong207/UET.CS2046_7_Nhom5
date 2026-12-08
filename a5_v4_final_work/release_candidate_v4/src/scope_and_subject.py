"""Subject-only candidate inspection: no data, models, predictions or FINAL loader."""
import hashlib,json,pathlib,stat,zipfile

def digest(raw):return hashlib.sha256(raw).hexdigest()
def extract_source(blob, destination, expected_zip_sha):
 """Verify whole ZIP and members before extracting, preserving manifest bytes."""
 import io
 if digest(blob)!=expected_zip_sha:raise ValueError('source ZIP digest mismatch')
 with zipfile.ZipFile(io.BytesIO(blob)) as z:
  infos=z.infolist();names=[i.filename for i in infos]
  if len(names)!=len(set(names)):raise ValueError('duplicate ZIP member')
  for i in infos:
   n=i.filename;p=pathlib.PurePosixPath(n)
   if i.is_dir() or p.is_absolute() or not n or '\\' in n or '..' in p.parts or any(x in ('','.','..') for x in n.split('/')) or stat.S_IFMT(i.external_attr>>16) not in (0,stat.S_IFREG):raise ValueError('unsafe ZIP member')
  raw=z.read('source_manifest.json');m=json.loads(raw)
  if m.get('schema')!='A5_V4_CANDIDATE_SOURCE_4' or set(names)!=set(m['files'])|{'source_manifest.json'} or any(digest(z.read(n))!=h for n,h in m['files'].items()):raise ValueError('source manifest mismatch')
  destination=pathlib.Path(destination);destination.mkdir(parents=True,exist_ok=False)
  for n in names:
   p=destination/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(z.read(n))
 return digest(raw)

def require_subject_approval(subject, approval):
 if approval.get('status')!='APPROVED' or approval.get('schema')!='A5_V4_FINAL_APPROVAL_4' or approval.get('subject')!=subject or not all(isinstance(approval.get(k),str) and approval[k].strip() for k in ('reviewer','approved_at_utc','reference','custody','access_restrictions')):raise PermissionError('exact subject approval required')
 raise PermissionError('candidate intentionally cannot execute FINAL; release integration and governance are pending')

def runtime_config(paths,input_root):
 """Resolve candidate input paths without opening input contents."""
 root=pathlib.Path(input_root).resolve();configs=list(root.rglob('a5_final_runtime_v4.json'))
 if len(configs)!=1:raise ValueError('expected exactly one runtime configuration')
 for k,v in paths.items():
  p=pathlib.Path(v).resolve()
  if root not in p.parents or not p.is_file():raise ValueError('invalid input path: '+k)
 return True

def verify_dataset_identity(path, expected):
 """Byte identity gate; caller must obtain authorization before any data access."""
 h=hashlib.sha256()
 with pathlib.Path(path).open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 if h.hexdigest()!=expected:raise ValueError('dataset identity mismatch')
 return h.hexdigest()

def require_durable_attempt_authorization(*args,**kwargs):
 """No cross-session durable atomic service is configured: fail closed."""
 raise PermissionError('durable single-execution register and retry authorization unavailable')
