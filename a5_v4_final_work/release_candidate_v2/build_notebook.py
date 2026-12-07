"""Build immutable v2 deployment notebook; runtime values come from an input JSON."""
import hashlib,json,pathlib
R=pathlib.Path(__file__).resolve().parents[1];D=pathlib.Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
nb=json.loads((R/'kaggle_xai_synthetic_qa/A5_V4_XAI_Synthetic_QA_Kaggle.ipynb').read_text());nb['cells']=nb['cells'][:7]
nb['cells'][0]['source']=['# A5 V4 FINAL v2 — reviewed immutable notebook\n','Runtime paths and subject/run mode are read from a separate attached JSON. FINAL remains pending.\n']
def cell(src):return {'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':src.splitlines(keepends=True)}
nb['cells'].append(cell('''# Load external runtime settings; no notebook code edits are needed.
import base64, io, subprocess
configs=sorted(INPUT_ROOT.rglob('a5_final_runtime.json'))
if len(configs)!=1:raise RuntimeError('Attach exactly one a5_final_runtime.json under /kaggle/input')
config=json.loads(configs[0].read_text())
def input_path(key):
 p=Path(config[key]).resolve()
 if INPUT_ROOT.resolve() not in p.parents or not p.exists():raise ValueError('input must exist under /kaggle/input: '+key)
 return p
M0_INPUT=input_path('m0_input');RELEASE_SOURCE=input_path('release_source');RELEASE_NOTEBOOK=input_path('release_notebook')
DATA=input_path('data');M0_EVIDENCE=input_path('m0_evidence');XAI_EVIDENCE=input_path('xai_evidence')
RELEASE_QA=input_path('release_qa');VALIDATION_REPORT=input_path('validation_report');TEAM=input_path('team');EXECUTION_ACCEPTANCE=input_path('execution_acceptance')
ACTION=config.get('action','subject')
if ACTION not in ('subject','run'):raise ValueError('action must be subject or run')
'''))
nb['cells'].append(cell('''# Recover and verify the original M0 ZIP and all its members, then original A4 bytes.
M0_ZIP_SHA='b20a79dd9d67f191c0adf7b0c05586cf6eebd11d25d8dbd6e86ae387f7610805'
M0_MANIFEST_SHA='757f6ee8af2814a712bb6d40fdb7c8fbe7e9284dba37579ef09092daa79ed5be'
DEV_SHA='a336e8c2760ab46b4beeae38b3a3beeb326190fa8aa42f02035b0e6202bc596d'
def sha(b):return hashlib.sha256(b).hexdigest()
outer=M0_INPUT.read_bytes()
if M0_INPUT.name.endswith('.base64.txt'):outer=base64.b64decode(outer,validate=True)
if sha(outer)!=M0_ZIP_SHA:raise ValueError('M0 ZIP identity mismatch')
def read_zip(blob):
 with zipfile.ZipFile(io.BytesIO(blob)) as z:
  names=z.namelist()
  if len(names)!=len(set(names)) or any(i.is_dir() or Path(i.filename).is_absolute() or '..' in Path(i.filename).parts or chr(92) in i.filename or ((i.external_attr>>16)&0o170000)==0o120000 for i in z.infolist()):raise ValueError('unsafe ZIP')
  return {n:z.read(n) for n in names}
assets=read_zip(outer);raw=assets.pop('manifest.json')
if sha(raw)!=M0_MANIFEST_SHA:raise ValueError('M0 manifest mismatch')
m0=json.loads(raw)
if set(assets)!=set(m0['files']) or any(sha(assets[n])!=h for n,h in m0['files'].items()):raise ValueError('M0 member mismatch')
if sha(assets['a4_dev_original.zip.base64.txt'])!=m0['dev_archive_encoded_sha256']:raise ValueError('encoded DEV mismatch')
dev=base64.b64decode(assets['a4_dev_original.zip.base64.txt'],validate=True)
if sha(dev)!=DEV_SHA or m0['dev_archive_decoded_sha256']!=DEV_SHA:raise ValueError('decoded DEV mismatch')
M0_ROOT=RUN_ROOT/'m0';M0_ROOT.mkdir();DEV=M0_ROOT/'original_dev.zip';DEV.write_bytes(dev)
DEV_AUTH=M0_ROOT/'A4_DEV_AUTHORIZATION.json';DEV_AUTH.write_bytes(assets['A4_DEV_AUTHORIZATION.json'])
A4_SOURCE=M0_ROOT/'a4';A4_SOURCE.mkdir()
for n,b in read_zip(assets['reviewed_a4_source.zip']).items():
 p=A4_SOURCE/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b)
SPLIT=A4_SOURCE/'shared_splits/shared_split_indices.npz'
del outer,dev,assets
print('Original A4 DEV bytes and M0 members verified')
'''))
source_sha=sha(R/'release_candidate_v1/A5_V4_FINAL_Release_Source_v1.zip')
nb['cells'].append(cell('''# Verify reviewed release source ZIP and extract its manifest-bound members.
raw=RELEASE_SOURCE.read_bytes()
if RELEASE_SOURCE.name.endswith('.base64.txt'):raw=base64.b64decode(raw,validate=False)
if sha(raw)!=EXPECTED_SHA:raise ValueError('release source ZIP checksum mismatch')
transport=RUN_ROOT/'release_source.zip';transport.write_bytes(raw)
assets=read_zip(raw);manifest=json.loads(assets.pop('release_manifest.json'))
if set(assets)!=set(manifest['files']) or any(sha(assets[n])!=h for n,h in manifest['files'].items()):raise ValueError('release source mismatch')
CODE=RUN_ROOT/'release_source';CODE.mkdir()
for n,b in assets.items():
 p=CODE/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b)
'''.replace('EXPECTED_SHA',repr(source_sha))))
nb['cells'].append(cell('''# Compare all executed raw input cells with the exact notebook whose bytes are bound.
# This is execution-history evidence, not provider attestation or a security boundary.
reviewed=json.loads(RELEASE_NOTEBOOK.read_text())
expected=[''.join(c['source']).strip() for c in reviewed['cells'] if c['cell_type']=='code']
shell=get_ipython()
if shell is None:raise RuntimeError('Jupyter execution history is required')
observed=[s.strip() for s in shell.history_manager.input_hist_raw if s.strip()]
if len(observed)<len(expected) or observed[-len(expected):]!=expected:raise RuntimeError('executed notebook cells differ from reviewed notebook or execution order')
(RUN_ROOT/'notebook_execution_identity.json').write_text(json.dumps({'notebook_sha256':sha(RELEASE_NOTEBOOK.read_bytes()),'code_cell_sha256':[sha(x.encode()) for x in observed[-len(expected):]],'source':'Jupyter raw input history; not provider attestation'},indent=2)+'\\n')
config_out={'dev':str(DEV),'dev_auth':str(DEV_AUTH),'source':str(A4_SOURCE),'data':str(DATA),'split':str(SPLIT),'m0_evidence':str(M0_EVIDENCE),'team':str(TEAM),'xai_evidence':str(XAI_EVIDENCE),'release_qa':str(RELEASE_QA),'validation_report':str(VALIDATION_REPORT),'execution_acceptance':str(EXECUTION_ACCEPTANCE),'release_transport':str(transport),'release_notebook':str(RELEASE_NOTEBOOK)}
config_path=RUN_ROOT/'release_config.json';config_path.write_text(json.dumps(config_out,indent=2))
cmd=[str(m5.python),'-B',str(CODE/'release_runner.py'),ACTION,'--config',str(config_path)]
if ACTION=='run':
 authorization=input_path('authorization');cmd+=['--authorization',str(authorization),'--output',str(RUN_ROOT/'FINAL_OUTPUT')]
env=dict(m5.env,PYTHONPATH=str(CODE),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLBACKEND='Agg')
result=subprocess.run(cmd,cwd=CODE,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
(RUN_ROOT/'release_runner.log').write_text(result.stdout);print(result.stdout)
if result.returncode:raise RuntimeError('Release gate or execution failed; retain run evidence')
'''))
for c in nb['cells']:
 if c['cell_type']=='code':compile(''.join(c['source']),'v2 notebook','exec')
(D/'A5_V4_FINAL_Release_v2_Kaggle.ipynb').write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n')
print('v2 notebook SHA256',sha(D/'A5_V4_FINAL_Release_v2_Kaggle.ipynb'),'release source SHA256',source_sha)
