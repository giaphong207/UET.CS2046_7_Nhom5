"""Read-only verification of the staged Kaggle deployment; no real-model access."""
import argparse,base64,hashlib,importlib.util,io,itertools,json,pathlib,sys,tempfile,zipfile
D=pathlib.Path(__file__).resolve().parent
SOURCE_SHA='18255c24c331eee36e789a5dc80e96a3c3d2885b716f5917df9cf541030aa981'
PROTOCOL_SHA='ff00a079b335a3f95d0c4483eea9b192834f958dea30f06c03b926781bb163a6'
NOTEBOOK_SHA='e52f502b7ba6bc62bdbee17cceab8eda4679abe5e6bf83e02a917ca359ab309f'
def digest(x):return hashlib.sha256(x).hexdigest()
def need(ok,message):
 if not ok:raise ValueError(message)
def main():
 p=argparse.ArgumentParser();p.add_argument('--require-approved',action='store_true');args=p.parse_args()
 entries={}
 for line in (D/'SHA256SUMS').read_text().splitlines():
  h,n=line.split('  ',1);need(n not in entries and len(h)==64 and not pathlib.PurePosixPath(n).is_absolute() and '..' not in pathlib.PurePosixPath(n).parts,'invalid inventory');entries[n]=h
 files={p.relative_to(D).as_posix() for p in D.rglob('*') if p.is_file() and p.name!='SHA256SUMS' and '__pycache__' not in p.parts}
 need(set(entries)==files,'deployment inventory membership mismatch')
 for n,h in entries.items():need(digest((D/n).read_bytes())==h,'deployment checksum mismatch: '+n)
 encoded=(D/'source_dataset/A5_V4_SHAP_Validation_Benchmark_v2_Source.zip.base64.txt').read_bytes();raw=base64.b64decode(encoded,validate=True)
 need(digest(raw)==SOURCE_SHA,'decoded source SHA mismatch')
 with zipfile.ZipFile(io.BytesIO(raw)) as z:
  infos=z.infolist();names=z.namelist();need(len(names)==len(set(names)),'duplicate source member')
  need(all(not i.is_dir() and not pathlib.PurePosixPath(i.filename).is_absolute() and '..' not in pathlib.PurePosixPath(i.filename).parts and '\\' not in i.filename and ((i.external_attr>>16)&0o170000)!=0o120000 for i in infos),'unsafe source member')
  manifest=json.loads(z.read('qa_manifest.json'));need(set(names)==set(manifest['files'])|{'qa_manifest.json'},'source membership mismatch')
  for n,h in manifest['files'].items():need(digest(z.read(n))==h,'source member mismatch: '+n)
  protocol_raw=z.read('benchmark_protocol.json');need(digest(protocol_raw)==PROTOCOL_SHA,'protocol SHA mismatch');protocol=json.loads(protocol_raw)
  approval_module=z.read('benchmark_transport.py')
 need(protocol['models']==['B3','A3-10'] and protocol['budgets']==[1,4,16] and protocol['seeds']==[11,23,47] and protocol['expected_configurations']==18,'benchmark scope mismatch')
 need(len(list(itertools.product(protocol['models'],protocol['budgets'],protocol['seeds'])))==18,'configuration count')
 config=json.loads((D/'runtime_dataset/shap_benchmark_runtime.json').read_text());need(set(config)=={'source','m0_input','data','approval','models'} and config['models']==protocol['models'],'runtime config schema')
 expected={'source':'/kaggle/input/datasets/humanormalife/uet-diabetes-a5-v4-shap-benchmark-v2/A5_V4_SHAP_Validation_Benchmark_v2_Source.zip.base64.txt','m0_input':'/kaggle/input/datasets/humanormalife/uet-diabetes-a5-v4-m0-byte-preserved/A5_V4_M0_Kaggle_Input_Bundle.zip.base64.txt','data':'/kaggle/input/datasets/alexteboul/diabetes-health-indicators-dataset/diabetes_binary_health_indicators_BRFSS2015.csv','approval':'/kaggle/input/datasets/humanormalife/uet-diabetes-a5-v4-shap-benchmark-runtime-v2/benchmark_approval.json'}
 need(all(config[k]==v for k,v in expected.items()),'runtime mounted paths differ from staged names')
 approval_path=D/'runtime_dataset/benchmark_approval.json';approval=json.loads(approval_path.read_text());need(approval.get('schema')=='A5_V4_SHAP_BENCHMARK_APPROVAL_2' and approval.get('protocol_sha256')==PROTOCOL_SHA and approval.get('approved_models')==protocol['models'],'approval schema or binding mismatch')
 for key in ('evaluation_rows','background_rows','budgets','seeds'):need(approval.get(key)==protocol[key],'approval field mismatch: '+key)
 need(approval.get('data_scope')==protocol['scope'] and approval.get('status') in ('PENDING','APPROVED'),'approval scope/status mismatch')
 need(set(approval.get('capacity_limits',{}))=={'provider_time_limit_seconds','provider_memory_limit_bytes','provider_output_quota_bytes'},'capacity fields mismatch')
 for k in ('reviewer','approved_at_utc','reference','output_custody','access_restrictions','selection_rule_approved'):need(k in approval,'missing approval field '+k)
 # Execute the exact bundled approval validator on the staged record; pending must fail closed.
 with tempfile.TemporaryDirectory() as td:
  tmp=pathlib.Path(td);(tmp/'benchmark_transport.py').write_bytes(approval_module);(tmp/'benchmark_protocol.json').write_bytes(protocol_raw)
  spec=importlib.util.spec_from_file_location('staged_benchmark_transport',tmp/'benchmark_transport.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
  try:mod.approval_check(tmp/'benchmark_protocol.json',approval_path,models=protocol['models']);accepted=True
  except PermissionError:accepted=False
 if approval['status']=='PENDING':need(not accepted,'pending approval was accepted')
 else:need(accepted,'approved record fails bundled validator')
 if args.require_approved:need(accepted,'authentic approved record is required; pending record rejected')
 nb_raw=(D/'A5_V4_SHAP_Validation_Benchmark_v2_Kaggle.ipynb').read_bytes();need(digest(nb_raw)==NOTEBOOK_SHA,'notebook hash mismatch');nb=json.loads(nb_raw)
 code=''
 for c in nb['cells']:
  if c['cell_type']=='code':
   src=''.join(c['source']);compile(src,'staged notebook','exec');code+=src
 need(SOURCE_SHA in code and "rglob('shap_benchmark_runtime.json')" in code and "approval_check(protocol,APPROVAL,models=MODELS)" in code,'notebook bindings mismatch')
 print('PASS: deployment inventory, source and protocol hashes, manifest, 18 configurations, runtime paths, approval schema and notebook compilation')
 print('Approval validator status:', 'ACCEPTED BY SCHEMA (human authenticity not established)' if accepted else 'PENDING — rejected as required')
 print('Dataset mount availability and provider identity not checked locally.')
if __name__=='__main__':main()
