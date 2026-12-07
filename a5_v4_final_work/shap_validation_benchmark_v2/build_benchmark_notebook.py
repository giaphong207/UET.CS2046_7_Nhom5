"""Build from the historically verified M5 bootstrap, without editing its bytes."""
import hashlib,json,pathlib
D=pathlib.Path(__file__).resolve().parent;R=D.parent
nb=json.loads((R/'kaggle_registry_byte_preserved/A5_V4_Registry_Verification_BytePreserved_Kaggle.ipynb').read_text());nb['cells']=nb['cells'][:7]
nb['cells'][0]['source']=['# A5 V4 SHAP validation benchmark v2 — human approval required\n','Validation features and training background only; no FINAL scoring.\n']
# Remove old M0 input configuration, retain the audited preparation bootstrap.
s=''.join(nb['cells'][1]['source']);s=s.replace("M0_INPUT = '/kaggle/input/datasets/humanormalife/uet-diabetes-a5-v4-m0-byte-preserved/A5_V4_M0_Kaggle_Input_Bundle.zip.base64.txt'","M0_INPUT = None")
s=s.replace("'output_quota_bytes': None,","'output_quota_bytes': None,\n    'provider_memory_limit_bytes': None,")
nb['cells'][1]['source']=s.splitlines(keepends=True)
def cell(s):return {'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':s.splitlines(keepends=True)}
sourcehash=hashlib.sha256((D/'A5_V4_SHAP_Validation_Benchmark_v2_Source.zip').read_bytes()).hexdigest()
nb['cells'].append(cell('''# Attach exactly one config file with read-only input paths and approved models.
import subprocess, shutil
configs=sorted(INPUT_ROOT.rglob('shap_benchmark_runtime.json'))
if len(configs)!=1:raise RuntimeError('Attach exactly one shap_benchmark_runtime.json')
config=json.loads(configs[0].read_text())
def input_path(key):
 p=Path(config[key]).resolve()
 if INPUT_ROOT.resolve() not in p.parents or not p.is_file():raise ValueError('input must be a file under /kaggle/input: '+key)
 return p
SOURCE_INPUT=input_path('source');M0_INPUT=input_path('m0_input');DATA=input_path('data');APPROVAL=input_path('approval')
MODELS=config.get('models',['B3','A3-10'])
if MODELS!=['B3','A3-10']:raise ValueError('invalid model scope')
'''))
nb['cells'].append(cell(('''# Verify source transport byte identity and exact manifest membership before extraction.
import base64,io
source_bytes=SOURCE_INPUT.read_bytes()
if SOURCE_INPUT.name.endswith('.base64.txt'):source_bytes=base64.b64decode(source_bytes,validate=True)
SOURCE=RUN_ROOT/'benchmark_source.zip';SOURCE.write_bytes(source_bytes)
if hashlib.sha256(source_bytes).hexdigest()!='EXPECTED_SOURCE_SHA':raise ValueError('source ZIP mismatch')
with zipfile.ZipFile(SOURCE) as z:
 infos=z.infolist();names=z.namelist()
 if len(names)!=len(set(names)) or any(i.is_dir() or Path(i.filename).is_absolute() or '..' in Path(i.filename).parts or chr(92) in i.filename or ((i.external_attr>>16)&0o170000)==0o120000 for i in infos):raise ValueError('unsafe ZIP')
 manifest=json.loads(z.read('qa_manifest.json'));files=manifest['files']
 if set(names)!=set(files)|{'qa_manifest.json'} or any(hashlib.sha256(z.read(n)).hexdigest()!=h for n,h in files.items()):raise ValueError('source manifest mismatch')
 CODE=RUN_ROOT/'benchmark_source';CODE.mkdir()
 for n in files:
  p=CODE/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(z.read(n))
 (CODE/'qa_manifest.json').write_bytes(z.read('qa_manifest.json'))
''').replace('EXPECTED_SOURCE_SHA',sourcehash)))
nb['cells'].append(cell('''# Fail closed before recovering/deserializing any DEV model. Hashing data is allowed; labels are never read.
sys.path.insert(0,str(CODE))
from benchmark_transport import approval_check,recover_m0,filehash
protocol=CODE/'benchmark_protocol.json'
approval_check(protocol,APPROVAL,models=MODELS)
if filehash(DATA)!='19f367e3e3350768f0c144c5d73ee5b355f67a57eaaa86ca7bd8aec594d8b1d0':raise ValueError('dataset hash mismatch')
M0=recover_m0(M0_INPUT,RUN_ROOT/'m0_recovered')
DEV=M0/'original_dev.zip';AUTH=M0/'A4_DEV_AUTHORIZATION.json';A4=M0/'a4';SPLIT=A4/'shared_splits/shared_split_indices.npz'
'''))
nb['cells'].append(cell('''# Invoke the isolated frozen-environment workers; retain failures and all logs.
OUTPUT=RUN_ROOT/'benchmark_output'
env=dict(m5.env,PYTHONPATH=str(CODE),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
cmd=[str(m5.python),'-B',str(CODE/'benchmark_runner.py'),'--protocol',str(protocol),'--approval',str(APPROVAL),'--archive',str(DEV),'--auth',str(AUTH),'--a4',str(A4),'--data',str(DATA),'--split',str(SPLIT),'--output',str(OUTPUT),'--models',*MODELS]
import time
benchmark_start=time.perf_counter()
r=subprocess.run(cmd,cwd=CODE,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
benchmark_wall_seconds=time.perf_counter()-benchmark_start
(RUN_ROOT/'benchmark_run.log').write_text(r.stdout);print(r.stdout)
if r.returncode:raise RuntimeError('Benchmark failed: retain partial run directory; do not mark complete')
'''))
nb['cells'].append(cell('''# Preserve environment evidence, source identities, configuration and log before final verification.
shutil.copyfile(RUN_ROOT/'benchmark_run.log',OUTPUT/'benchmark_run.log')
shutil.copyfile(SOURCE,OUTPUT/'benchmark_source.zip')
shutil.copyfile(SPLIT,OUTPUT/'canonical_split.npz')
shutil.copyfile(configs[0],OUTPUT/'runtime_config.json')
for folder in [m5.evidence,m5.environment]:
 for p in folder.rglob('*'):
  if p.is_file() and not p.is_symlink() and 'wheelhouse' not in p.parts:
   dest=OUTPUT/p.relative_to(RUN_ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
from benchmark_resources import capture_resources
capture_resources(OUTPUT,KAGGLE_CONTEXT,benchmark_wall_seconds)
cmd=[str(m5.python),'-B',str(CODE/'benchmark_verify.py'),str(OUTPUT),'--finalize','--source-sha256',filehash(SOURCE)]
r=subprocess.run(cmd,cwd=CODE,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
print(r.stdout)
if r.returncode:raise RuntimeError('Independent verification failed; retain partial evidence')
output_bytes=sum(p.stat().st_size for p in OUTPUT.rglob('*') if p.is_file())
sidecar={'complete_output_bytes':output_bytes,'inventory_sha256':filehash(OUTPUT/'SHA256SUMS'),'note':'Measured after completion; this sidecar is outside the inventoried output to avoid a cycle.'}
(RUN_ROOT/'output_size_sidecar.json').write_text(json.dumps(sidecar,indent=2)+'\\n')
print('Verified output:',OUTPUT,'inventory digest:',filehash(OUTPUT/'SHA256SUMS'),'complete bytes:',output_bytes)
print('Export only according to approved custody and access restrictions.')
'''))
for c in nb['cells']:
 if c['cell_type']=='code':compile(''.join(c['source']),'benchmark notebook','exec')
(D/'A5_V4_SHAP_Validation_Benchmark_v2_Kaggle.ipynb').write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n')
