"""Build source transport and notebook artifacts; source remains immutable."""
import base64,hashlib,json,pathlib,zipfile
D=pathlib.Path(__file__).resolve().parent;R=D.parent
files=sorted([p for sub in ('src','tests','integration_tests') for p in (D/sub).rglob('*.py')]+[D/'protocol_candidate.json',D/'execution_contract.md',D/'environment_kaggle.lock'])
contents={p.relative_to(D).as_posix():p.read_bytes() for p in files};h=lambda b:hashlib.sha256(b).hexdigest()
m={'schema':'A5_V4_CANDIDATE_SOURCE_5','files':{n:h(b) for n,b in contents.items()}};manifest=(json.dumps(m,indent=2,sort_keys=True)+'\n').encode();(D/'source_manifest.json').write_bytes(manifest)
zipfile_path=D/'A5_V4_Candidate_v5_Source.zip'
with zipfile.ZipFile(zipfile_path,'w',zipfile.ZIP_DEFLATED) as z:
 for n,b in sorted({**contents,'source_manifest.json':manifest}.items()):
  i=zipfile.ZipInfo(n,(2020,1,1,0,0,0));i.external_attr=0o100644<<16;i.compress_type=zipfile.ZIP_DEFLATED;z.writestr(i,b)
raw=zipfile_path.read_bytes();(D/'A5_V4_Candidate_v5_Source.zip.base64.txt').write_bytes(base64.b64encode(raw));sha=h(raw)
def cell(s):return {'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':s.splitlines(keepends=True)}
setup='''from pathlib import Path
import base64,hashlib,io,json,stat,zipfile
INPUT_ROOT=Path('/kaggle/input');RUN_ROOT=Path('/kaggle/working')
candidates=list(INPUT_ROOT.rglob('A5_V4_Candidate_v5_Source.zip.base64.txt'))
if len(candidates)!=1:raise RuntimeError('attach exactly one candidate source')
raw=base64.b64decode(candidates[0].read_bytes(),validate=True)
if hashlib.sha256(raw).hexdigest()!='HASH':raise ValueError('source ZIP mismatch')
with zipfile.ZipFile(io.BytesIO(raw)) as z:
 infos=z.infolist();names=z.namelist()
 if len(names)!=len(set(names)):raise ValueError('duplicate ZIP members')
 if any(i.is_dir() or Path(i.filename).is_absolute() or '..' in Path(i.filename).parts or chr(92) in i.filename or stat.S_IFMT(i.external_attr>>16) not in (0,stat.S_IFREG) for i in infos):raise ValueError('unsafe ZIP members')
 manifest_raw=z.read('source_manifest.json');m=json.loads(manifest_raw)
 if m.get('schema')!='A5_V4_CANDIDATE_SOURCE_5' or set(names)!=set(m['files'])|{'source_manifest.json'} or any(hashlib.sha256(z.read(n)).hexdigest()!=h for n,h in m['files'].items()):raise ValueError('invalid manifest')
 CODE=RUN_ROOT/'candidate_v5_source'
 CODE.mkdir(exist_ok=False)
 for n in names:
  dest=CODE/n;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(z.read(n))
print('verified source ZIP and extracted original manifest:',hashlib.sha256(manifest_raw).hexdigest())
'''.replace('HASH',sha)
subject=json.loads((R/'lime_validation_capacity_v2/A5_V4_LIME_Capacity_v2_Synthetic_Smoke_Kaggle.ipynb').read_text());subject['cells']=[{'cell_type':'markdown','metadata':{},'source':['# Candidate v5: source subject inspection only — FINAL disabled\n']},cell(setup),cell('''# Only inspected identities; no dataset, labels, fitted model, inference or FINAL access.
print(json.dumps({'scope':'SUBJECT_INSPECTION_ONLY','source_zip_sha256':hashlib.sha256(raw).hexdigest(),'source_manifest_sha256':hashlib.sha256(manifest_raw).hexdigest(),'protocol_sha256':hashlib.sha256((CODE/'protocol_candidate.json').read_bytes()).hexdigest(),'environment_lock_sha256':hashlib.sha256((CODE/'environment_kaggle.lock').read_bytes()).hexdigest(),'status':'PENDING','final_execution_enabled':False},indent=2))
''')]
(D/'A5_V4_Candidate_v5_Subject_Only_Kaggle.ipynb').write_text(json.dumps(subject,indent=1,ensure_ascii=False)+'\n')
nb=json.loads((R/'lime_validation_capacity_v2/A5_V4_LIME_Capacity_v2_Synthetic_Smoke_Kaggle.ipynb').read_text());nb['cells']=nb['cells'][:7];nb['cells'][0]['source']=['# Candidate v5 synthetic rehearsal only — no real data or registry\n'];nb['cells'].append(cell(setup.replace("INPUT_ROOT=Path('/kaggle/input');RUN_ROOT=Path('/kaggle/working')","INPUT_ROOT=Path('/kaggle/input')")));nb['cells'].append(cell('''# Consolidated synthetic regression: real LIME and XGBoost, no standalone smoke.
import os,subprocess
env=dict(m5.env,PYTHONPATH=str(CODE/'src'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
for suite in ['tests','integration_tests']:
 r=subprocess.run([str(m5.python),'-B','-m','unittest','discover','-s',str(CODE/suite),'-v'],env=env,cwd=CODE,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
 (RUN_ROOT/('candidate_v5_'+suite+'.log')).write_text(r.stdout);print(r.stdout)
 if r.returncode or 'skipped=' in r.stdout or 'Ran 0 tests' in r.stdout:raise RuntimeError('Consolidated regression failed or skipped; retain partial evidence')
'''))
nb['cells'].append(cell('''# Synthetic-only rehearsal; import candidate source, no external data paths.
import os,subprocess
out=RUN_ROOT/'candidate_v5_synthetic_output';env=dict(m5.env,PYTHONPATH=str(CODE/'src'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
r=subprocess.run([str(m5.python),'-B',str(CODE/'src/synthetic_rehearsal.py'),'--output',str(out)],env=env,cwd=CODE,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
(RUN_ROOT/'candidate_v5_synthetic_rehearsal.log').write_text(r.stdout);print(r.stdout)
if r.returncode:raise RuntimeError('Synthetic rehearsal failed; retain partial run evidence')
r=subprocess.run([str(m5.python),'-B',str(CODE/'src/verify_synthetic.py'),str(out)],env=env,cwd=CODE,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
(RUN_ROOT/'candidate_v5_synthetic_verification.log').write_text(r.stdout);print(r.stdout)
if r.returncode:raise RuntimeError('Independent verification failed; retain partial run evidence')
'''))
nb['cells'].append(cell('''# Export only synthetic artifacts and M5 evidence; retain full run until reviewed.
import zipfile
folders=['evidence','environment','candidate_v5_source','candidate_v5_synthetic_output']
paths=[p for name in folders if (RUN_ROOT/name).exists() for p in (RUN_ROOT/name).rglob('*') if p.is_file() and not p.is_symlink() and 'wheelhouse' not in p.parts and '__pycache__' not in p.parts]
for name in ['candidate_v5_tests.log','candidate_v5_integration_tests.log','candidate_v5_synthetic_rehearsal.log','candidate_v5_synthetic_verification.log']:
 p=RUN_ROOT/name
 if p.is_file():paths.append(p)
items={p.relative_to(RUN_ROOT).as_posix():p.read_bytes() for p in paths}
items['SHA256SUMS']=''.join(hashlib.sha256(b).hexdigest()+'  '+n+chr(10) for n,b in sorted(items.items())).encode()
export=RUN_ROOT.parent/(RUN_ROOT.name+'_CANDIDATE_V4_SYNTHETIC.zip')
if export.exists():raise FileExistsError(export)
with zipfile.ZipFile(export,'x',zipfile.ZIP_DEFLATED) as z:
 for n,b in sorted(items.items()):z.writestr(n,b)
digest=hashlib.sha256(export.read_bytes()).hexdigest();export.with_name(export.name+'.sha256').write_text(digest+'  '+export.name+chr(10))
print('Synthetic evidence export:',export,'SHA256:',digest)
'''))
(D/'A5_V4_Candidate_v5_Synthetic_Rehearsal_Kaggle.ipynb').write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n')
for f in D.glob('*.ipynb'):
 for c in json.loads(f.read_text())['cells']:
  if c['cell_type']=='code':compile(''.join(c['source']),str(f),'exec')
print('source',sha,'manifest',h(manifest))
