"""Build source transport and notebook artifacts; source remains immutable."""
import base64,hashlib,json,pathlib,zipfile
D=pathlib.Path(__file__).resolve().parent;R=D.parent
files=sorted([p for sub in ('src','tests','integration_tests') for p in (D/sub).rglob('*.py')]+[D/'protocol_candidate.json',D/'execution_contract.md',D/'environment_kaggle.lock'])
contents={p.relative_to(D).as_posix():p.read_bytes() for p in files};h=lambda b:hashlib.sha256(b).hexdigest()
m={'schema':'A5_V4_CANDIDATE_SOURCE_6','files':{n:h(b) for n,b in contents.items()}};manifest=(json.dumps(m,indent=2,sort_keys=True)+'\n').encode();(D/'source_manifest.json').write_bytes(manifest)
zipfile_path=D/'A5_V4_Candidate_v7_Source.zip'
with zipfile.ZipFile(zipfile_path,'w',zipfile.ZIP_DEFLATED) as z:
 for n,b in sorted({**contents,'source_manifest.json':manifest}.items()):
  i=zipfile.ZipInfo(n,(2020,1,1,0,0,0));i.external_attr=0o100644<<16;i.compress_type=zipfile.ZIP_DEFLATED;z.writestr(i,b)
raw=zipfile_path.read_bytes();(D/'A5_V4_Candidate_v7_Source.zip.base64.txt').write_bytes(base64.b64encode(raw));sha=h(raw)
def cell(s):return {'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':s.splitlines(keepends=True)}
setup='''from pathlib import Path
import base64,hashlib,io,json,stat,zipfile
INPUT_ROOT=Path('/kaggle/input');RUN_ROOT=Path('/kaggle/working')
candidates=list(INPUT_ROOT.rglob('A5_V4_Candidate_v7_Source.zip.base64.txt'))
if len(candidates)!=1:raise RuntimeError('attach exactly one candidate source')
raw=base64.b64decode(candidates[0].read_bytes(),validate=True)
if hashlib.sha256(raw).hexdigest()!='HASH':raise ValueError('source ZIP mismatch')
with zipfile.ZipFile(io.BytesIO(raw)) as z:
 infos=z.infolist();names=z.namelist()
 if len(names)!=len(set(names)):raise ValueError('duplicate ZIP members')
 if any(i.is_dir() or Path(i.filename).is_absolute() or '..' in Path(i.filename).parts or chr(92) in i.filename or stat.S_IFMT(i.external_attr>>16) not in (0,stat.S_IFREG) for i in infos):raise ValueError('unsafe ZIP members')
 manifest_raw=z.read('source_manifest.json');m=json.loads(manifest_raw)
 if m.get('schema')!='A5_V4_CANDIDATE_SOURCE_6' or set(names)!=set(m['files'])|{'source_manifest.json'} or any(hashlib.sha256(z.read(n)).hexdigest()!=h for n,h in m['files'].items()):raise ValueError('invalid manifest')
 CODE=RUN_ROOT/'candidate_v6_source'
 CODE.mkdir(exist_ok=False)
 for n in names:
  dest=CODE/n;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(z.read(n))
print('verified source ZIP and extracted original manifest:',hashlib.sha256(manifest_raw).hexdigest())
'''.replace('HASH',sha)
subject=json.loads((R/'lime_validation_capacity_v2/A5_V4_LIME_Capacity_v2_Synthetic_Smoke_Kaggle.ipynb').read_text());subject['cells']=[{'cell_type':'markdown','metadata':{},'source':['# Candidate v6: source subject inspection only — FINAL disabled\n']},cell(setup),cell('''# Only inspected identities; no dataset, labels, fitted model, inference or FINAL access.
print(json.dumps({'scope':'SUBJECT_INSPECTION_ONLY','source_zip_sha256':hashlib.sha256(raw).hexdigest(),'source_manifest_sha256':hashlib.sha256(manifest_raw).hexdigest(),'protocol_sha256':hashlib.sha256((CODE/'protocol_candidate.json').read_bytes()).hexdigest(),'environment_lock_sha256':hashlib.sha256((CODE/'environment_kaggle.lock').read_bytes()).hexdigest(),'status':'PENDING','final_execution_enabled':False},indent=2))
''')]
(D/'A5_V4_Candidate_v6_Subject_Only_Kaggle.ipynb').write_text(json.dumps(subject,indent=1,ensure_ascii=False)+'\n')
nb=json.loads((R/'lime_validation_capacity_v2/A5_V4_LIME_Capacity_v2_Synthetic_Smoke_Kaggle.ipynb').read_text());nb['cells']=nb['cells'][:7];nb['cells'][0]['source']=['# Candidate v6 synthetic rehearsal only — no real data or registry\n'];nb['cells'][1]['source'].insert(0,'import time\nSESSION_START=time.perf_counter()\n');nb['cells'].append(cell(setup.replace("INPUT_ROOT=Path('/kaggle/input');RUN_ROOT=Path('/kaggle/working')","INPUT_ROOT=Path('/kaggle/input')")));nb['cells'].append(cell('''# Consolidated synthetic regression: real LIME and XGBoost, no standalone smoke.
SETUP_SECONDS=time.perf_counter()-SESSION_START
import os,subprocess
env=dict(m5.env,PYTHONPATH=str(CODE/'src'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
for suite in ['tests','integration_tests']:
 r=subprocess.run([str(m5.python),'-B','-m','unittest','discover','-s',str(CODE/suite),'-v'],env=env,cwd=CODE,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
 (RUN_ROOT/('candidate_v6_'+suite+'.log')).write_text(r.stdout);print(r.stdout)
 if r.returncode or 'skipped=' in r.stdout or 'Ran 0 tests' in r.stdout:raise RuntimeError('Consolidated regression failed or skipped; retain partial evidence')
'''))
nb['cells'].append(cell('''# Synthetic-only rehearsal; import candidate source, no external data paths.
import os,subprocess
out=RUN_ROOT/'candidate_v6_synthetic_output';env=dict(m5.env,PYTHONPATH=str(CODE/'src'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
r=subprocess.run([str(m5.python),'-B',str(CODE/'src/synthetic_rehearsal.py'),'--output',str(out)],env=env,cwd=CODE,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
(RUN_ROOT/'candidate_v6_synthetic_rehearsal.log').write_text(r.stdout);print(r.stdout)
if r.returncode:raise RuntimeError('Synthetic rehearsal failed; retain partial run evidence')
r=subprocess.run([str(m5.python),'-B',str(CODE/'src/verify_synthetic.py'),str(out)],env=env,cwd=CODE,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
(RUN_ROOT/'candidate_v6_synthetic_verification.log').write_text(r.stdout);print(r.stdout)
if r.returncode:raise RuntimeError('Independent verification failed; retain partial run evidence')
'''))
nb['cells'].append(cell('''# Export only synthetic artifacts and M5 evidence; retain full run until reviewed.
import zipfile,resource,shutil
EXPORT_START=time.perf_counter()
def read_resource(p):
 try:return Path(p).read_text().strip()
 except OSError:return None
disk=shutil.disk_usage(RUN_ROOT)
(RUN_ROOT/'candidate_v6_session_resources.json').write_text(json.dumps({'scope':'SYNTHETIC_ONLY','session_wall_before_export_seconds':time.perf_counter()-SESSION_START,'environment_setup_seconds':SETUP_SECONDS,'notebook_process_maxrss_platform_units':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'cgroup_memory_current':read_resource('/sys/fs/cgroup/memory.current'),'cgroup_memory_peak':read_resource('/sys/fs/cgroup/memory.peak'),'cgroup_memory_max':read_resource('/sys/fs/cgroup/memory.max'),'disk_free_bytes':disk.free,'provider_session_time_limit':'UNKNOWN','provider_memory_limit':'UNKNOWN','provider_output_quota':'UNKNOWN','details':'Synthetic subprocess stage timings and process RSS in synthetic_output resources and run_manifest.'},indent=2))
folders=['evidence','environment','candidate_v6_source','candidate_v6_synthetic_output']
paths=[p for name in folders if (RUN_ROOT/name).exists() for p in (RUN_ROOT/name).rglob('*') if p.is_file() and not p.is_symlink() and 'wheelhouse' not in p.parts and '__pycache__' not in p.parts]
for name in ['candidate_v6_tests.log','candidate_v6_integration_tests.log','candidate_v6_synthetic_rehearsal.log','candidate_v6_synthetic_verification.log','candidate_v6_session_resources.json']:
 p=RUN_ROOT/name
 if p.is_file():paths.append(p)
items={p.relative_to(RUN_ROOT).as_posix():p.read_bytes() for p in paths}
items['SHA256SUMS']=''.join(hashlib.sha256(b).hexdigest()+'  '+n+chr(10) for n,b in sorted(items.items())).encode()
export=RUN_ROOT.parent/(RUN_ROOT.name+'_CANDIDATE_V6_SYNTHETIC.zip')
if export.exists():raise FileExistsError(export)
with zipfile.ZipFile(export,'x',zipfile.ZIP_DEFLATED) as z:
 for n,b in sorted(items.items()):z.writestr(n,b)
digest=hashlib.sha256(export.read_bytes()).hexdigest();export.with_name(export.name+'.sha256').write_text(digest+'  '+export.name+chr(10))
(RUN_ROOT/'candidate_v6_export_resources.json').write_text(json.dumps({'export_seconds':time.perf_counter()-EXPORT_START,'total_session_wall_seconds':time.perf_counter()-SESSION_START,'archive_bytes':export.stat().st_size},indent=2))
print('Synthetic evidence export:',export,'SHA256:',digest,'Download export resources separately:',RUN_ROOT/'candidate_v6_export_resources.json')
'''))
(D/'A5_V4_Consolidated_QA_Kaggle.ipynb').write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n')
for f in D.glob('*.ipynb'):
 for c in json.loads(f.read_text())['cells']:
  if c['cell_type']=='code':compile(''.join(c['source']),str(f),'exec')
# Official notebook uses the exact same audited bootstrap and source extractor.
official=json.loads((R/'lime_validation_capacity_v2/A5_V4_LIME_Capacity_v2_Synthetic_Smoke_Kaggle.ipynb').read_text());official['cells']=official['cells'][:7]
official['cells'][0]['source']=['# A5 V4 successor v7 FINAL — SUBJECT_ONLY by default; FINAL requires reviewer authorization\n'];official['cells'][1]['source'].insert(0,'import time\nSESSION_START=time.perf_counter()\n')
official['cells'].append(cell(setup.replace("INPUT_ROOT=Path('/kaggle/input');RUN_ROOT=Path('/kaggle/working')","INPUT_ROOT=Path('/kaggle/input')")))
official['cells'].append(cell("""# Runtime JSON and reviewed notebook bytes must be attached as a private dataset.
SETUP_SECONDS=time.perf_counter()-SESSION_START
import os,subprocess
configs=list(INPUT_ROOT.rglob('a5_final_runtime_v6.json'))
if len(configs)!=1:raise RuntimeError('Attach exactly one v6 runtime configuration')
cfg=json.loads(configs[0].read_text());mode=cfg.get('mode','SUBJECT_ONLY')
if mode not in ('SUBJECT_ONLY','AUTHORIZED_FINAL'):raise ValueError('invalid mode')
notebook=Path(cfg['release_notebook']).resolve()
if INPUT_ROOT.resolve() not in notebook.parents or not notebook.is_file():raise ValueError('reviewed notebook must be an attached input')
# Compare execution history with the attached, byte-hashed notebook: an editable copy must not silently differ.
nb=json.loads(notebook.read_text());expected=[''.join(c['source']).strip() for c in nb['cells'] if c['cell_type']=='code']
history=[x.strip() for x in get_ipython().history_manager.input_hist_raw if x.strip()]
if history[-len(expected):]!=expected:raise RuntimeError('Executed notebook cells differ from attached reviewed notebook or were rerun out of order')
env=dict(m5.env,PYTHONPATH=str(CODE/'src'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
cmd=[str(m5.python),'-B',str(CODE/'src/production_entry.py'),mode,'--config',str(configs[0]),'--work',str(RUN_ROOT/'production_attempt')]
if mode=='AUTHORIZED_FINAL':cmd+=['--approval',cfg['authorization']]
r=subprocess.run(cmd,env=env,cwd=CODE,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
(RUN_ROOT/'production_attempt.log').write_text(r.stdout);print(r.stdout)
(RUN_ROOT/'notebook_session_resources.json').write_text(json.dumps({'environment_setup_seconds':SETUP_SECONDS,'session_wall_seconds':time.perf_counter()-SESSION_START,'provider_limits':'UNKNOWN unless independently verified'},indent=2))
if r.returncode:raise RuntimeError('Preflight or execution failed; preserve all partial evidence and consult reviewer')
"""))
(D/'A5_V4_Official_FINAL_Kaggle.ipynb').write_text(json.dumps(official,indent=1,ensure_ascii=False)+'\n')
for f in D.glob('*.ipynb'):
 for c in json.loads(f.read_text())['cells']:
  if c['cell_type']=='code':compile(''.join(c['source']),str(f),'exec')
print('source',sha,'manifest',h(manifest))
