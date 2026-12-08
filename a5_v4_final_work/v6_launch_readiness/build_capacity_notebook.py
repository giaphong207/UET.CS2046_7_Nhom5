import base64,hashlib,json,pathlib,zipfile
root=pathlib.Path(__file__).resolve().parent;work=root.parent
script=(root/'validation_capacity/validation_capacity.py').read_bytes();sha=hashlib.sha256(script).hexdigest();encoded=base64.b64encode(script).decode()
base=json.loads((work/'release_candidate_v6/A5_V4_Consolidated_QA_Kaggle.ipynb').read_text());base['cells']=base['cells'][:8];base['cells'][0]['source']=['# Validation-only capacity assessment\n','Run privately with internet disabled. Only validation feature rows and synthetic labels are used; no retraining, no real held-out observations. Bootstrap and XAI benchmarks are not repeated. Temporary predictions are deleted after success.\n']
code=f'''import base64, hashlib, os, pathlib, subprocess, time, json, zipfile
probe=RUN_ROOT/'validation_capacity.py'
raw=base64.b64decode({encoded!r},validate=True)
if hashlib.sha256(raw).hexdigest()!={sha!r}: raise ValueError('probe hash mismatch')
probe.write_bytes(raw)
m0s=list(INPUT_ROOT.rglob('A5_V4_M0_Kaggle_Input_Bundle.zip.base64.txt'))
data=list(INPUT_ROOT.rglob('diabetes_binary_health_indicators_BRFSS2015.csv'))
if len(m0s)!=1 or len(data)!=1: raise RuntimeError('Attach exactly one M0 and one canonical dataset')
assert all(INPUT_ROOT.resolve() in p.resolve().parents for p in m0s+data)
env=dict(m5.env, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
cmd=[str(m5.python),'-B',str(probe),'--source',str(CODE),'--m0',str(m0s[0]),'--data',str(data[0]),'--work',str(RUN_ROOT/'validation_capacity')]
r=subprocess.run(cmd,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
(RUN_ROOT/'validation_capacity.log').write_text(r.stdout)
print(r.stdout)
if r.returncode: raise RuntimeError('Capacity exercise failed; preserve full run directory privately; do not rerun automatically')
(RUN_ROOT/'validation_session_resources.json').write_text(json.dumps({{'scope':'VALIDATION_FEATURES_ONLY_SYNTHETIC_LABELS_NO_FIT','session_seconds_before_export':time.perf_counter()-SESSION_START,'probe_sha256':hashlib.sha256(raw).hexdigest(),'provider_limits':'UNKNOWN; capture separately'}},indent=2)+'\\n')
def read_resource(name):
 try: return pathlib.Path(name).read_text().strip()
 except OSError: return None
st=os.statvfs(str(RUN_ROOT))
(RUN_ROOT/'provider_runtime_observations.json').write_text(json.dumps({{'proc_self_cgroup':read_resource('/proc/self/cgroup'),'cgroup_memory_max':read_resource('/sys/fs/cgroup/memory.max'),'cgroup_memory_high':read_resource('/sys/fs/cgroup/memory.high'),'cgroup_memory_peak':read_resource('/sys/fs/cgroup/memory.peak'),'working_filesystem_total_bytes':st.f_blocks*st.f_frsize,'working_filesystem_available_bytes':st.f_bavail*st.f_frsize,'session_time_limit':'UNKNOWN','provider_output_quota':'UNKNOWN','parent_visibility':'UNKNOWN; obtain provider evidence','note':'Observed session snapshots; not provider entitlement'}},indent=2)+'\\n')
files=[RUN_ROOT/'validation_capacity/capacity_report.json',RUN_ROOT/'validation_capacity/SCOPE.txt',RUN_ROOT/'validation_capacity.log',RUN_ROOT/'validation_session_resources.json',RUN_ROOT/'provider_runtime_observations.json',probe]
for folder in ('evidence','environment'):
 files.extend(p for p in (RUN_ROOT/folder).rglob('*') if p.is_file() and not p.is_symlink() and 'wheelhouse' not in p.parts and '__pycache__' not in p.parts)
items={{str(p.relative_to(RUN_ROOT)):p for p in files}}
if len(items)!=len(files):raise RuntimeError('duplicate export paths')
inv=''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+n+'\\n' for n,p in sorted(items.items()))
out=pathlib.Path('/kaggle/working')/(RUN_ID+'_VALIDATION_CAPACITY_EVIDENCE.zip')
with zipfile.ZipFile(out,'x',zipfile.ZIP_DEFLATED) as z:
 for n,p in sorted(items.items()): z.write(p,n)
 z.writestr('SHA256SUMS',inv)
with zipfile.ZipFile(out) as z:
 if z.testzip() is not None or len(z.namelist())!=len(set(z.namelist())):raise ValueError('invalid evidence ZIP')
digest=hashlib.sha256(out.read_bytes()).hexdigest();out.with_name(out.name+'.sha256').write_text(digest+'  '+out.name+'\\n')
print('PRIVATE EVIDENCE:',out,'SHA256:',digest)
'''
base['cells'].append({'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':code.splitlines(keepends=True)})
out=root/'A5_V4_V6_Validation_Capacity_Kaggle.ipynb';out.write_text(json.dumps(base,indent=1)+'\n');
for c in base['cells']:
 if c['cell_type']=='code':compile(''.join(c['source']),'cell','exec')
files=[out,root/'validation_capacity/validation_capacity.py'];inventory=''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+f.name+'\n' for f in files);(root/'SHA256SUMS').write_text(inventory)
with zipfile.ZipFile(root/'A5_V4_V6_Validation_Capacity_Input_Bundle.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in files+[root/'SHA256SUMS']:z.write(f,f.name)
p=root/'A5_V4_V6_Validation_Capacity_Input_Bundle.zip';(root/(p.name+'.sha256')).write_text(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n')
print('notebook',hashlib.sha256(out.read_bytes()).hexdigest(),'script',sha,'bundle',hashlib.sha256(p.read_bytes()).hexdigest())
