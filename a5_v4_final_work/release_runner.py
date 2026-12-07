"""Release gate: bind reviewed evidence to an exact human authorization before FINAL."""
import argparse,hashlib,json,pathlib,xml.etree.ElementTree as ET
import final_consumer as consumer
from independent_export_verify import verify as verify_export
ROOT=pathlib.Path(__file__).resolve().parent

def sha(path):return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
def require(ok,msg):
 if not ok:raise ValueError(msg)
def inventory(root):
 root=pathlib.Path(root);items={}
 for line in (root/'SHA256SUMS').read_text().splitlines():
  digest,name=line.split('  ',1);p=pathlib.PurePosixPath(name)
  require(name not in items and not p.is_absolute() and '..' not in p.parts and len(digest)==64,'invalid inventory')
  f=root/name;require(f.is_file() and not f.is_symlink() and sha(f)==digest,'inventory mismatch: '+name);items[name]=digest
 require(set(items)=={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and p!=root/'SHA256SUMS'},'inventory membership mismatch')
 return items

def build_subject(c):
 # Read-only hash checks and validation evidence; no registry loading or held-out parsing.
 s=consumer.subject(c['dev'],c['dev_auth'],c['source'],c['data'],c['split'],c['m0_evidence'],c['team'])
 qa=pathlib.Path(c['release_qa']);items=inventory(qa)
 require({'release_qa_junit.xml','release_qa.log','registry_qa_junit.xml','registry_qa.log','synthetic_run.log','qa_manifest.json','synthetic_artifacts/benchmark/benchmark.json','synthetic_artifacts/integration/SHA256SUMS'}.issubset(items),'full QA evidence missing')
 manifest=json.loads((qa/'qa_manifest.json').read_text());require(manifest.get('schema')=='A5_SYNTHETIC_RELEASE_QA_V3','unsupported QA manifest')
 env_files=('evidence/setup.json','evidence/environment_replay.json','evidence/native_source.001.json','evidence/native_environment.001.json','evidence/native_gate.001.json')
 require(set(env_files).issubset(items),'audited environment evidence missing')
 setup=json.loads((qa/env_files[0]).read_text());replay=json.loads((qa/env_files[1]).read_text())
 require(setup.get('python','').startswith('3.13.18 ') and setup.get('platform','').startswith('Linux-') and replay.get('status')=='PASS','audited runtime mismatch')
 require(replay.get('resolved_packages')==replay.get('replayed_packages') and len(replay.get('replayed_packages',{}))==49,'offline environment replay mismatch')
 require(all(json.loads((qa/n).read_text()).get('status')=='PASS' for n in env_files[2:]),'environment, source or authorization gate failed')
 for name in ('a5_core.py','final_consumer.py','verify_inputs.py','close_m0.py','explanation_interfaces.py','explanation_runner.py','independent_export_verify.py','release_runner.py','A5_V4_XAI_POLICY_PROPOSAL.json','kaggle_registry_revised/src/registry_contract.py'):
  require(manifest['files'].get(name)==sha(ROOT/name),'QA tested source differs: '+name)
 xml=ET.parse(qa/'release_qa_junit.xml').getroot();suites=list(xml.iter('testsuite'))
 require(len(suites)==1 and all(int(suites[0].attrib.get(k,'0'))==0 for k in ('errors','failures','skipped')),'QA failures or skips')
 cases=list(xml.iter('testcase'));modules={x.attrib.get('classname','') for x in cases}
 require(all(any(w in x for x in modules) for w in ('test_core','test_unittest','test_final_m1_m3','test_xai','test_release_qa')),'incomplete test modules')
 legacy=ET.parse(qa/'registry_qa_junit.xml').getroot();ls=list(legacy.iter('testsuite'))
 require(len(ls)==1 and all(int(ls[0].attrib.get(k,'0'))==0 for k in ('errors','failures','skipped')) and any('test_m0' in x.attrib.get('classname','') for x in legacy.iter('testcase')),'registry QA incomplete')
 require(any('test_shap_real_synthetic_plots'==x.attrib.get('name') for x in cases) and any('test_lime_real_synthetic_reproducibility_and_plots'==x.attrib.get('name') for x in cases),'missing explainer tests')
 benchmark=json.loads((qa/'synthetic_artifacts/benchmark/benchmark.json').read_text());require(benchmark.get('budgets')==[1,4,16] and benchmark.get('seeds')==[11,23,47] and len(benchmark.get('records',[]))==9 and all('process_max_rss_platform_units' in x and 'seconds' in x for x in benchmark['records']),'benchmark evidence incomplete')
 verify_export(qa/'synthetic_artifacts/integration')
 import numpy as np
 with np.load(qa/'synthetic_artifacts/integration/bootstrap_draws.npz',allow_pickle=False) as data:require(data['indices'].shape[0]==1000,'synthetic integration missing bootstrap draws')
 validation=json.loads(pathlib.Path(c['validation_report']).read_text())
 require(validation.get('status')=='VALIDATION_ADAPTERS_PASSED' and validation.get('held_out_accessed') is False and validation.get('target_read') is False and validation.get('fit_calls_allowed') is False and validation.get('explanations_run') is False,'validation-only evidence missing')
 require(validation.get('identity')==s['inputs'],'validation identity mismatch')
 for alias,model in [('FINAL','B3'),('REDUCED','A3-10')]:
  v=validation['results'][alias];require(v['model']==model and v['class_order']==[0,1] and v['adapter_max_difference']<=1e-7,'validation adapter mismatch')
 decisions=json.loads(pathlib.Path(c['execution_acceptance']).read_text())
 require(decisions.get('status')=='ACCEPTED' and all(decisions.get(k) for k in ('reviewer','accepted_at','reference')),'execution decisions not accepted')
 require(all(decisions.get(k) is True for k in ('interactive_provenance','single_execution_policy','retry_policy','synthetic_qa_provenance','capacity_review','feature_semantics_review')),'execution decisions incomplete')
 require(decisions.get('xai_policy_sha256')==s['xai_policy_sha256'],'policy decision mismatch')
 require(all(isinstance(decisions.get(k),str) and decisions[k].strip() for k in ('accepted_single_execution_and_retry_details','evidence_and_provenance_review_references')),'execution/retry policy or review references missing')
 xai=inventory(c['xai_evidence']);require(len(xai)==39 and sha(pathlib.Path(c['xai_evidence'])/'SHA256SUMS')=='b3ae62f0452dbbc39228ef594eced80b86728dce182a8e237b9a2ba08560e8b6','targeted QA inventory mismatch')
 sourcefiles=('release_runner.py','independent_export_verify.py','validation_xai_registry_check.py')
 return {'schema':'A5_V4_FULL_RELEASE_SUBJECT_1','scope':'UNIFIED_A5_V4_FINAL','consumer_subject':s,'xai_policy_sha256':s['xai_policy_sha256'],'targeted_xai_evidence_inventory_sha256':sha(pathlib.Path(c['xai_evidence'])/'SHA256SUMS'),'full_release_qa_inventory_sha256':sha(qa/'SHA256SUMS'),'full_release_qa_source_manifest_sha256':sha(qa/'qa_manifest.json'),'validation_adapter_report_sha256':sha(c['validation_report']),'execution_acceptance_sha256':sha(c['execution_acceptance']),'release_transport_sha256':sha(c['release_transport']),'release_notebook_sha256':sha(c['release_notebook']),'release_source_sha256':{n:sha(ROOT/n) for n in sourcefiles},'protocol_sha256':'e98b23f99b316df472e2741b73f9cba4f279216e5cc9f57a7aeb3fb485b467c5','environment_lock_sha256':'6864913e08a80c69a6c8aae333bc7cfeb24e8e3264628d56f6346b827eb4b19d','execution_policy':'single authorized execution; retries require accepted retry policy and independent review'}

def main():
 p=argparse.ArgumentParser();p.add_argument('action',choices=('subject','run'));p.add_argument('--config',required=True);p.add_argument('--authorization');p.add_argument('--output');a=p.parse_args();c=json.loads(pathlib.Path(a.config).read_text());subject=build_subject(c)
 if a.action=='subject':print(json.dumps(subject,indent=2,sort_keys=True));return
 if not a.output:p.error('--output required')
 consumer.require_final_approval(a.authorization,subject)
 result=consumer.evaluate_authorized(a.authorization,subject,lambda:consumer.real_loader(c['dev'],c['source'],c['data'],c['split'],dev_auth=c['dev_auth'],evidence=c['m0_evidence'],team=c['team'],authorization=a.authorization,release_subject=subject),a.output)
 try:verify_export(result['directory'])
 except BaseException:
  out=pathlib.Path(result['directory']);(out/'SHA256SUMS').unlink(missing_ok=True);(out/'final_manifest.json').unlink(missing_ok=True)
  raise
 print(json.dumps(result,indent=2))
if __name__=='__main__':main()
