"""Read-only verification of supplied QA and validation archives and extracted trees."""
import hashlib,json,pathlib,zipfile,xml.etree.ElementTree as ET
import numpy as np
from independent_export_verify import verify as verify_export
ROOT=pathlib.Path(__file__).resolve().parent
sha=lambda b:hashlib.sha256(b).hexdigest()
def verify_tree(folder,archive):
 root=ROOT/folder;raw=(root/'SHA256SUMS').read_bytes();items={}
 for line in raw.decode().splitlines():
  h,n=line.split('  ',1);p=pathlib.PurePosixPath(n)
  if n in items or p.is_absolute() or '..' in p.parts:raise ValueError('unsafe inventory')
  f=root/n
  if f.is_symlink() or not f.is_file() or sha(f.read_bytes())!=h:raise ValueError('mismatch '+n)
  items[n]=h
 if set(items)!={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and p!=root/'SHA256SUMS'}:raise ValueError('membership mismatch')
 p=pathlib.Path.home()/'Downloads'/archive
 if p.with_name(p.name+'.sha256').read_text().split()[0]!=sha(p.read_bytes()):raise ValueError('sidecar mismatch')
 with zipfile.ZipFile(p) as z:
  ns=z.namelist()
  if len(ns)!=len(set(ns)) or set(ns)!=set(items)|{'SHA256SUMS'} or any(z.read(n)!=(root/n).read_bytes() for n in ns):raise ValueError('archive/extraction mismatch')
 return {'archive_sha256':sha(p.read_bytes()),'inventory_sha256':sha(raw),'entries':len(items),'items':items}
def report():
 qa=verify_tree('release_qa_v3_evidence_20261203','A5_V4_RELEASE_QA_V3_20261203.zip');validation=verify_tree('validation_adapter_evidence_20261203','A5_V4_VALIDATION_ADAPTERS_V1_20261203.zip')
 q=ROOT/'release_qa_v3_evidence_20261203';v=ROOT/'validation_adapter_evidence_20261203';integration=q/'synthetic_artifacts/integration';result=verify_export(integration)
 suites=[]
 for name in ('release_qa_junit.xml','registry_qa_junit.xml'):
  xml=ET.parse(q/name).getroot(); ss=list(xml.iter('testsuite'));assert len(ss)==1 and all(int(ss[0].attrib[k])==0 for k in ('errors','failures','skipped'));suites.append({'file':name,'attributes':ss[0].attrib,'cases':[c.attrib['classname']+'::'+c.attrib['name'] for c in xml.iter('testcase')]})
 with np.load(integration/'bootstrap_draws.npz',allow_pickle=False) as draws:
  shape=draws['indices'].shape;assert shape==(1000,16);assert int(draws['seed'])==42
  bootstrap={'shape':shape,'seed':int(draws['seed']),'attempted':int(draws['attempted']),'valid_draws':int(draws['valid'].sum())}
 plots={};metas={}
 for alias in ('FINAL','REDUCED'):
  folder=integration/'xai'/alias
  for png in folder.rglob('*.png'):
   assert png.read_bytes().startswith(b'\x89PNG\r\n\x1a\n')
  for pdf in folder.rglob('*.pdf'):
   assert pdf.read_bytes().startswith(b'%PDF-')
  plots[alias]={'png':len(list(folder.rglob('*.png'))),'pdf':len(list(folder.rglob('*.pdf')))}
  for kind in ('shap','lime'):metas[alias+'_'+kind]=json.loads((folder/kind/(kind+'_metadata.json')).read_text())
 m=json.loads((q/'qa_manifest.json').read_text());z=zipfile.ZipFile(v/'release_source.zip');r=json.loads(z.read('release_manifest.json'));common=set(m['files'])&set(r['files']);assert all(m['files'][n]==r['files'][n] for n in common);assert all(sha(z.read(n))==h for n,h in r['files'].items());assert z.read('release_manifest.json') and sha((v/'release_source.zip').read_bytes())==sha((ROOT/'release_candidate_v1/A5_V4_FINAL_Release_Source_v1.zip').read_bytes())
 val=json.loads((v/'validation_adapter_report.json').read_text());assert val['status']=='VALIDATION_ADAPTERS_PASSED' and val['validation_rows']==38052 and all(val[k] is False for k in ('fit_calls_allowed','held_out_accessed','target_read','explanations_run'))
 for alias,name,n,t in [('FINAL','B3',21,.11393939393939392),('REDUCED','A3-10',10,.4307070707070707)]:
  a=val['results'][alias];assert a['model']==name and len(a['features'])==n and a['class_order']==[0,1] and a['adapter_max_difference']==0 and a['validation_comparison']['exact_equal'] and a['validation_comparison']['max_absolute_error']==0 and a['applied_threshold']==t
 setupq=json.loads((q/'evidence/setup.json').read_text());setupv=json.loads((v/'evidence/setup.json').read_text())
 for root in (q,v):
  replay=json.loads((root/'evidence/environment_replay.json').read_text());assert replay['status']=='PASS' and replay['resolved_packages']==replay['replayed_packages'] and len(replay['replayed_packages'])==49
  for n in ('source','environment','gate'):assert json.loads((root/f'evidence/native_{n}.001.json').read_text())['status']=='PASS'
 return {'qa':{'schema':'RELEASE_QA_V3_EVIDENCE_BINDING_1',**qa,'run_id':setupq['run_id'],'junit':suites,'source_manifest_sha256':sha((q/'qa_manifest.json').read_bytes()),'source_common_members':sorted(common),'synthetic_integration':result,'bootstrap':bootstrap,'plots':plots,'xai_metadata':metas,'benchmark':json.loads((q/'synthetic_artifacts/benchmark/benchmark.json').read_text()),'provenance':setupq['kaggle_context']},'validation':{'schema':'VALIDATION_ADAPTER_EVIDENCE_BINDING_1',**validation,'run_id':setupv['run_id'],'report_sha256':sha((v/'validation_adapter_report.json').read_bytes()),'release_source_zip_sha256':sha((v/'release_source.zip').read_bytes()),'report':val,'provenance':setupv['kaggle_context']}}
if __name__=='__main__':
 result=report()
 for key,name in [('qa','RELEASE_QA_V3_EVIDENCE_BINDING.json'),('validation','VALIDATION_ADAPTER_EVIDENCE_BINDING.json')]:
  (ROOT/name).write_text(json.dumps(result[key],indent=2,sort_keys=True,allow_nan=False)+'\n')
 print('QA and validation archive/inventory checks passed; synthetic export:',result['qa']['synthetic_integration'])
