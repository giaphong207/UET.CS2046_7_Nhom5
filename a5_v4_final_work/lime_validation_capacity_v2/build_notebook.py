import hashlib,json,pathlib
D=pathlib.Path(__file__).resolve().parent;R=D.parent
nb=json.loads((R/'shap_validation_benchmark_v2/A5_V4_SHAP_Validation_Benchmark_v2_Kaggle.ipynb').read_text());nb['cells']=nb['cells'][:7]
nb['cells'][0]['source']=['# LIME validation-only capacity study v2 — separate approval required\n','Training reference and validation features only; no SHAP, labels or FINAL.\n']
def cell(s):return {'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':s.splitlines(keepends=True)}
hashzip=hashlib.sha256((D/'A5_V4_LIME_Capacity_v2_Source.zip').read_bytes()).hexdigest()
nb['cells'].append(cell('''# External paths must point to attached read-only Kaggle inputs.
import subprocess,shutil,base64,io
configs=sorted(INPUT_ROOT.rglob('lime_capacity_runtime.json'))
if len(configs)!=1:raise RuntimeError('Attach exactly one LIME capacity runtime config')
cfg=json.loads(configs[0].read_text())
def inp(key):
 p=Path(cfg[key]).resolve()
 if INPUT_ROOT.resolve() not in p.parents or not p.is_file():raise ValueError('invalid Kaggle input '+key)
 return p
source_input=inp('source');M0_INPUT=inp('m0_input');DATA=inp('data');APPROVAL=inp('approval');MODELS=cfg['models']
if MODELS!=['B3','A3-10']:raise ValueError('model scope')
'''))
nb['cells'].append(cell(('''# Verify and extract separately versioned source.
raw=source_input.read_bytes()
if source_input.name.endswith('.base64.txt'):raw=base64.b64decode(raw,validate=True)
if hashlib.sha256(raw).hexdigest()!='SOURCE_SHA':raise ValueError('LIME source mismatch')
SOURCE=RUN_ROOT/'lime_source.zip';SOURCE.write_bytes(raw)
with zipfile.ZipFile(io.BytesIO(raw)) as z:
 infos=z.infolist();names=z.namelist()
 if len(names)!=len(set(names)) or any(i.is_dir() or Path(i.filename).is_absolute() or '..' in Path(i.filename).parts or chr(92) in i.filename or ((i.external_attr>>16)&0o170000)==0o120000 for i in infos):raise ValueError('unsafe source ZIP')
 manifest=json.loads(z.read('source_manifest.json'));files=manifest['files']
 if set(names)!=set(files)|{'source_manifest.json'} or any(hashlib.sha256(z.read(n)).hexdigest()!=h for n,h in files.items()):raise ValueError('manifest mismatch')
 CODE=RUN_ROOT/'lime_source';CODE.mkdir()
 for n in files:
  path=CODE/n;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(z.read(n))
''').replace('SOURCE_SHA',hashzip)))
nb['cells'].append(cell('''# Human approval before registry recovery or any real-model access.
sys.path.insert(0,str(CODE))
from lime_gate import approval_check,filehash
from m0_transport import recover_m0
protocol=CODE/'lime_protocol.json';approval_check(protocol,APPROVAL,MODELS)
if filehash(DATA)!='19f367e3e3350768f0c144c5d73ee5b355f67a57eaaa86ca7bd8aec594d8b1d0':raise ValueError('dataset hash mismatch')
M0=recover_m0(M0_INPUT,RUN_ROOT/'m0_recovered');DEV=M0/'original_dev.zip';AUTH=M0/'A4_DEV_AUTHORIZATION.json';A4=M0/'a4';SPLIT=A4/'shared_splits/shared_split_indices.npz'
'''))
nb['cells'].append(cell('''# Each model runs in an isolated process; preserve failures.
OUTPUT=RUN_ROOT/'lime_capacity_output';env=dict(m5.env,PYTHONPATH=str(CODE),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
cmd=[str(m5.python),'-B',str(CODE/'lime_runner.py'),'--protocol',str(protocol),'--approval',str(APPROVAL),'--archive',str(DEV),'--auth',str(AUTH),'--a4',str(A4),'--data',str(DATA),'--split',str(SPLIT),'--output',str(OUTPUT),'--models',*MODELS]
r=subprocess.run(cmd,cwd=CODE,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT);(RUN_ROOT/'lime_capacity.log').write_text(r.stdout);print(r.stdout)
if r.returncode:raise RuntimeError('Failed; retain entire partial run directory')
'''))
nb['cells'].append(cell('''# Preserve audited environment evidence; independently verify before completion.
shutil.copyfile(SOURCE,OUTPUT/'source.zip');shutil.copyfile(RUN_ROOT/'lime_capacity.log',OUTPUT/'lime_capacity.log');shutil.copyfile(configs[0],OUTPUT/'runtime_config.json')
for folder in [m5.evidence,m5.environment]:
 for p in folder.rglob('*'):
  if p.is_file() and not p.is_symlink() and 'wheelhouse' not in p.parts:
   dest=OUTPUT/p.relative_to(RUN_ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
cmd=[str(m5.python),'-B',str(CODE/'lime_verify.py'),str(OUTPUT),'--finalize','--source-sha256',filehash(SOURCE)]
r=subprocess.run(cmd,cwd=CODE,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT);print(r.stdout)
if r.returncode:raise RuntimeError('Verification failed; retain partial evidence')
print('Verified output:',OUTPUT,'inventory:',filehash(OUTPUT/'SHA256SUMS'))
'''))
for c in nb['cells']:
 if c['cell_type']=='code':compile(''.join(c['source']),'lime notebook','exec')
(D/'A5_V4_LIME_Capacity_v2_Kaggle.ipynb').write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n')
