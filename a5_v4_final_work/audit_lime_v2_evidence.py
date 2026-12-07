"""Read-only evidence audit; never deserialize fitted models or read the CSV."""
import hashlib, json, pathlib, stat, zipfile, math, statistics, sys
import numpy as np
R=pathlib.Path(__file__).resolve().parent
L=R/'lime_benchmark_v2_evidence_20261204'; S=R/'shap_benchmark_v2_evidence_20261203/benchmark_output'
A=pathlib.Path('/Users/humanormal/Downloads/A5_V4_LIME_BENCHMARK_V2_20261204.zip'); SA=R/'shap_benchmark_v2_evidence_20261203/A5_V4_SHAP_BENCHMARK_V2_20261203.zip'
def h(b):return hashlib.sha256(b).hexdigest()
def sha(p):return h(p.read_bytes())
def require(x,msg):
 if not x:raise ValueError(msg)
def safe(names):
 require(len(names)==len(set(names)),'duplicate members')
 for n in names:
  p=pathlib.PurePosixPath(n);require(not p.is_absolute() and '..' not in p.parts and '\\' not in n and n and not n.startswith('/') and all(x not in ('','.','..') for x in n.split('/')),'unsafe path '+n)
def readzip(path):
 with zipfile.ZipFile(path) as z:
  infos=z.infolist();safe([i.filename for i in infos]);require(z.testzip() is None,'zip CRC')
  require(all(not i.is_dir() and stat.S_IFMT(i.external_attr>>16) not in (stat.S_IFLNK,stat.S_IFCHR,stat.S_IFBLK) for i in infos),'unsafe/non-file members')
  return {i.filename:z.read(i) for i in infos}
def inv(raw):
 result={}
 for l in raw.decode().splitlines():
  a,n=l.split('  ',1);require(n not in result and len(a)==64,'invalid inventory');result[n]=a
 safe(list(result));return result
def verify_archive(archive,sidecar,root,prefix='',extra=()):
 actual=sha(archive);side=pathlib.Path(str(archive)+'.sha256').read_text().split()[0];require(actual==side,'outer sidecar mismatch')
 z=readzip(archive);iz=inv(z[prefix+'SHA256SUMS']);expected={prefix+n for n in iz}|{prefix+'SHA256SUMS',prefix+'COMPLETE.json'}|set(extra)
 require(set(z)==expected,'archive members differ from inventory')
 disk={p.relative_to(root).as_posix():p for p in root.rglob('*') if p.is_file()};require(not any(p.is_symlink() for p in root.rglob('*')),'symlink in evidence')
 require(set(disk)==set(iz)|{'SHA256SUMS','COMPLETE.json'},'extracted inventory mismatch')
 for n,v in iz.items():require(h(z[prefix+n])==v and sha(disk[n])==v,'inventory mismatch '+n)
 for n in ('SHA256SUMS','COMPLETE.json'):require(z[prefix+n]==disk[n].read_bytes(),'archive/extracted mismatch '+n)
 complete=json.loads(disk['COMPLETE.json'].read_bytes());require(complete['status']=='COMPLETE' and complete['inventory_sha256']==sha(disk['SHA256SUMS']),'completion mismatch')
 return {'archive_sha256':actual,'archive_members':len(z),'inventory_entries':len(iz),'inventory_sha256':sha(disk['SHA256SUMS']),'output_bytes':sum(p.stat().st_size for p in disk.values())}
la=verify_archive(A,None,L);sa=verify_archive(SA,None,S,'benchmark_output/',('output_size_sidecar.json',))
require(la['inventory_sha256']=='0d92edecf82159cd4a40c60265ebebd17f3b64cf094cca276cd8d289ee34039a','unexpected lime inventory')
source=readzip(L/'source.zip');manifest=json.loads(source['source_manifest.json']);require(sha(L/'source.zip')=='099fcfc4d3300bebe083a3021572d070a7525eaeca4982564566f81ac1964cb2','source identity');require(h(source['source_manifest.json'])=='1246a5e9bfee6223b8af49523b2db568422efec4787bea84e7b349f676fb58bd','manifest identity');require(set(source)==set(manifest['files'])|{'source_manifest.json'} and all(h(source[n])==d for n,d in manifest['files'].items()),'source manifest')
p=json.loads((L/'lime_protocol.json').read_text());a=json.loads((L/'lime_approval.json').read_text());require(sha(L/'lime_protocol.json')=='9291707d082acf3060052f074a2e61f250da4855f982073653540666821a029f' and a['protocol_sha256']==sha(L/'lime_protocol.json') and a['implementation_manifest_sha256']==h(source['source_manifest.json']) and a['status']=='APPROVED' and a['scope']==p['scope'] and a['approved_models']==p['models'],'approval binding')
require(sha(L/'canonical_split.npz')=='26f95eee418ae5510ce7e2f27369f02cf3385104dadb0b327715ef924c11bae3','split digest')
with np.load(L/'canonical_split.npz',allow_pickle=False) as z:
 train,val,test=[z[k] for k in ('train','validation','test')];require(not any(np.intersect1d(x,y).size for x,y in ((train,val),(train,test),(val,test))),'overlap');ids=np.sort(np.random.default_rng(42).choice(np.sort(val),8,replace=False)).tolist()
f=json.loads((R/'A5_V4_FITTED_MODEL_IDENTITY_REPORT.json').read_text());stats={}
for model,key in [('B3','full_feature_order'),('A3-10','reduced_feature_order')]:
 d=json.loads((L/model/'results.json').read_text());c=d['cases'];require(d['model']==model and d['row_ids']==ids and [x['row_id'] for x in c]==ids and d['training_count']==len(train) and d['feature_names']==f[key] and d['num_samples']==5000 and len(c)==8,'model, IDs, settings')
 require(d['identity']['registry_sha256']==f['registry_sha256'] and d['identity']['archive_sha256']==f['archive_sha256'] and d['identity']['split_sha256']==f['split_sha256'],'registry identity')
 for x in c:
  require(x['prediction_rows']==5000 and x['prediction_calls']>0 and x['initialization_seconds']>=0 and x['explanation_seconds']>0 and x['fidelity_status']=='FINITE' and math.isfinite(x['weighted_r2']) and math.isclose(x['prediction_rows_per_second'],x['prediction_rows']/x['explanation_seconds'],rel_tol=1e-9),'case measurement')
  require(all(isinstance(i,int) and 0<=i<len(d['feature_names']) and math.isfinite(v) for i,v in x['contributions']) and len(x['contributions'])<=10,'contributions')
 init=[x['initialization_seconds'] for x in c];elapsed=[x['explanation_seconds'] for x in c];r2=[x['weighted_r2'] for x in c]
 stats[model]={'cases':8,'initialization_total_seconds':sum(init),'initialization_median_seconds':statistics.median(init),'initialization_max_seconds':max(init),'explanation_total_seconds':sum(elapsed),'explanation_median_seconds':statistics.median(elapsed),'explanation_max_seconds':max(elapsed),'case_init_plus_explain_median_seconds':statistics.median(i+j for i,j in zip(init,elapsed)),'case_init_plus_explain_max_seconds':max(i+j for i,j in zip(init,elapsed)),'worker_wall_seconds':d['process_wall_seconds'],'cold_start_other_seconds':d['cold_start_other_seconds'],'prediction_rows':sum(x['prediction_rows'] for x in c),'prediction_calls':sum(x['prediction_calls'] for x in c),'aggregate_prediction_rows_per_explanation_second':sum(x['prediction_rows'] for x in c)/sum(elapsed),'peak_rss_bytes':d['peak_rss_bytes'],'weighted_r2_min':min(r2),'weighted_r2_median':statistics.median(r2),'weighted_r2_max':max(r2),'low_r2_0_to_0_5':sum(0<=x<.5 for x in r2),'severe_negative_r2':sum(x<0 for x in r2),'nonfinite':0,'result_file_bytes':(L/model/'results.json').stat().st_size}
print(json.dumps({'lime':la,'shap':sa,'ids':ids,'models':stats,'source_members':len(source),'protocol_sha256':sha(L/'lime_protocol.json'),'manifest_sha256':h(source['source_manifest.json'])},indent=2))
