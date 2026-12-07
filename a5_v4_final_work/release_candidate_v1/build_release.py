import hashlib,json,pathlib,zipfile,base64
R=pathlib.Path(__file__).resolve().parents[1];D=pathlib.Path(__file__).resolve().parent
names=['a5_core.py','final_consumer.py','verify_inputs.py','close_m0.py','explanation_interfaces.py','explanation_runner.py','independent_export_verify.py','release_runner.py','validation_xai_registry_check.py','A5_V4_XAI_POLICY_PROPOSAL.json','A5_V4_FINAL_CONSUMER_CONTRACT.md','kaggle_registry_revised/src/registry_contract.py']
assets={n:(R/n).read_bytes() for n in names};h=lambda x:hashlib.sha256(x).hexdigest()
manifest=json.dumps({'schema':'A5_RELEASE_SOURCE_V1','files':{n:h(b) for n,b in sorted(assets.items())}},indent=2,sort_keys=True).encode()+b'\n'
zpath=D/'A5_V4_FINAL_Release_Source_v1.zip'
with zipfile.ZipFile(zpath,'w',compression=zipfile.ZIP_DEFLATED) as z:
 for n,b in [('release_manifest.json',manifest),*sorted(assets.items())]:
  i=zipfile.ZipInfo(n,(2020,1,1,0,0,0));i.external_attr=0o100644<<16;i.compress_type=zipfile.ZIP_DEFLATED;z.writestr(i,b)
(D/'A5_V4_FINAL_Release_Source_v1.zip.base64.txt').write_text(base64.b64encode(zpath.read_bytes()).decode()+'\n')
nb=json.loads((R/'kaggle_xai_synthetic_qa/A5_V4_XAI_Synthetic_QA_Kaggle.ipynb').read_text());nb['cells']=nb['cells'][:7]
nb['cells'][0]['source']=['# A5 V4 FINAL release candidate — PENDING\n','Offline environment and integrity gates precede all authorization. Run mode requires exact human approval and full release QA; do not attach or run until independent review.\n']
def cell(src):return {'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':src.splitlines(keepends=True)}
nb['cells'].append(cell('''# Read-only attached paths; fill in exact reviewed files. No real scoring occurs in subject mode.
import base64, subprocess
RELEASE_SOURCE=Path('/kaggle/input/CHANGE_ME/A5_V4_FINAL_Release_Source_v1.zip.base64.txt')
DEV=Path('/kaggle/input/CHANGE_ME/A4_DEV.zip'); DEV_AUTH=Path('/kaggle/input/CHANGE_ME/A4_DEV_AUTHORIZATION.json')
A4_SOURCE=Path('/kaggle/input/CHANGE_ME/reviewed_a4_source'); DATA=Path('/kaggle/input/CHANGE_ME/diabetes_binary_health_indicators_BRFSS2015.csv')
SPLIT=A4_SOURCE/'shared_splits/shared_split_indices.npz'
M0_EVIDENCE=Path('/kaggle/input/CHANGE_ME/m0_registry_evidence_20261202')
XAI_EVIDENCE=Path('/kaggle/input/CHANGE_ME/xai_qa_evidence_20261203')
RELEASE_QA=Path('/kaggle/input/CHANGE_ME/release_qa_v3_output')
VALIDATION_REPORT=Path('/kaggle/input/CHANGE_ME/validation_adapter_report.json')
TEAM=Path('/kaggle/input/CHANGE_ME/team_acceptance.json')
EXECUTION_ACCEPTANCE=Path('/kaggle/input/CHANGE_ME/execution_acceptance.json')
RELEASE_NOTEBOOK=Path('/kaggle/input/CHANGE_ME/A5_V4_FINAL_Release_v1_Kaggle.ipynb')
FINAL_AUTHORIZATION=None # Path to authentic human authorization only after independent review.
ACTION='subject' # 'run' only after exact full subject is approved.
'''))
nb['cells'].append(cell('''# Decode and verify exact release source and safe archive membership.
raw=base64.b64decode(RELEASE_SOURCE.read_bytes(),validate=False)
if hashlib.sha256(raw).hexdigest()!=EXPECTED_RELEASE_SHA:raise ValueError('release source ZIP checksum mismatch')
transport=RUN_ROOT/'release_source.zip';transport.write_bytes(raw)
from io import BytesIO
with zipfile.ZipFile(BytesIO(raw)) as z:
 names=z.namelist()
 if len(names)!=len(set(names)) or any(Path(n).is_absolute() or '..' in Path(n).parts or chr(92) in n or ((i.external_attr>>16)&0o170000)==0o120000 for n,i in zip(names,z.infolist())):raise ValueError('unsafe source transport')
 manifest=json.loads(z.read('release_manifest.json'))
 if set(names)!=set(manifest['files'])|{'release_manifest.json'}:raise ValueError('source membership mismatch')
 if any(hashlib.sha256(z.read(n)).hexdigest()!=h for n,h in manifest['files'].items()):raise ValueError('source content mismatch')
 CODE=RUN_ROOT/'release_source';CODE.mkdir()
 for n in manifest['files']:
  p=CODE/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(z.read(n))
'''.replace('EXPECTED_RELEASE_SHA',repr(h(zpath.read_bytes())))))
nb['cells'].append(cell('''# The runner checks QA and validation evidence before computing the exact approval subject.
config={'dev':str(DEV),'dev_auth':str(DEV_AUTH),'source':str(A4_SOURCE),'data':str(DATA),'split':str(SPLIT),'m0_evidence':str(M0_EVIDENCE),'team':str(TEAM),'xai_evidence':str(XAI_EVIDENCE),'release_qa':str(RELEASE_QA),'validation_report':str(VALIDATION_REPORT),'execution_acceptance':str(EXECUTION_ACCEPTANCE),'release_transport':str(transport),'release_notebook':str(RELEASE_NOTEBOOK)}
config_path=RUN_ROOT/'release_config.json';config_path.write_text(json.dumps(config,indent=2))
cmd=[str(m5.python),'-B',str(CODE/'release_runner.py'),ACTION,'--config',str(config_path)]
if ACTION=='run':
 if FINAL_AUTHORIZATION is None:raise PermissionError('Authentic human FINAL authorization required')
 cmd+=['--authorization',str(FINAL_AUTHORIZATION),'--output',str(RUN_ROOT/'FINAL_OUTPUT')]
elif ACTION!='subject':raise ValueError('ACTION must be subject or run')
env=dict(m5.env,PYTHONPATH=str(CODE),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLBACKEND='Agg')
result=subprocess.run(cmd,cwd=CODE,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
(RUN_ROOT/'release_runner.log').write_text(result.stdout);print(result.stdout)
if result.returncode:raise RuntimeError('Release gate or execution failed; retain run evidence')
'''))
for c in nb['cells']:
 if c['cell_type']=='code':c['execution_count']=None;c['outputs']=[];compile(''.join(c['source']),'notebook','exec')
(D/'A5_V4_FINAL_Release_v1_Kaggle.ipynb').write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n')
print('source ZIP SHA256',h(zpath.read_bytes()),'manifest',h(manifest))
