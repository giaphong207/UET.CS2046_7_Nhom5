import json,pathlib,sys,tempfile,unittest,zipfile,hashlib,csv
from unittest.mock import patch
import numpy as np
P=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(P));sys.path.insert(0,str(P.parent))
from benchmark_runner import sample_ids,features_only
from benchmark_metrics import ranking,rmse,summary
from benchmark_transport import approval_check,filehash,require_protocol_digest
import benchmark_verify as verify
from explanation_interfaces import PredictionAdapter

class Estimator:
 classes_=np.array([0,1]);feature_names_in_=np.array(['a','c'])
 def predict_proba(self,x):
  assert list(x.columns)==['a','c'];p=np.asarray(x['a'])*0+.4;return np.column_stack([1-p,p])
class Selector:
 def get_support(self):return np.array([True,False,True])
class Pipeline:
 named_steps={'selection':Selector(),'model':Estimator()}
 def predict_proba(self,x):return self.named_steps['model'].predict_proba(x[['a','c']])

class TestBenchmark(unittest.TestCase):
 def test_sample_boundaries(self):
  train=np.arange(0,150);val=np.arange(150,190);test=np.arange(190,230)
  a,b=sample_ids(train,val,test);a2,b2=sample_ids(train[::-1],val[::-1],test)
  np.testing.assert_array_equal(a,a2);np.testing.assert_array_equal(b,b2)
  self.assertTrue(set(a)<=set(val) and set(b)<=set(train) and not set(a)&set(test))
  with self.assertRaises(ValueError):sample_ids(train,val,np.r_[test,10])
 def test_target_and_only_wanted_rows(self):
  with tempfile.TemporaryDirectory() as d:
   f=pathlib.Path(d)/'data.csv';f.write_text('a,b,Diabetes_binary\n1,2,0\n3,4,1\n5,6,0\n')
   x=features_only(f,['b','a'],np.array([2,0]));self.assertEqual(x.index.tolist(),[2,0]);self.assertEqual(x.columns.tolist(),['b','a']);self.assertEqual(x.a.tolist(),[5,1])
   with self.assertRaises(PermissionError):features_only(f,['Diabetes_binary'],np.array([0]))
 def test_reduced_adapter(self):
  import pandas as pd
  model=Pipeline();adapter=PredictionAdapter(model,['a','b','c'],['a','c'],reduced=True)
  x=pd.DataFrame({'a':[1.,2.],'b':[3.,4.],'c':[5.,6.]});p=model.predict_proba(x)[:,1]
  self.assertEqual(adapter.verify_pipeline(x,p),0);np.testing.assert_allclose(adapter.lime(x[['a','c']])[:,1],p)
  with self.assertRaises(ValueError):adapter.positive(x[['c','a']])
  with self.assertRaises(ValueError):PredictionAdapter(model,['a','b','c'],['a','b'],reduced=True)
 def test_rank_rmse_semantics(self):
  self.assertEqual(ranking([1,2,2],['x','y','z']),['y','z','x']);self.assertAlmostEqual(rmse([1,2],[2,4]),np.sqrt(2.5))
  for n in (1,5,21):
   for b in (1,4,16):self.assertEqual((b*(2*n+1))//(2*n+1),b)
 def test_approval_rejection(self):
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'p.json';p.write_bytes((P/'benchmark_protocol.json').read_bytes());a=pathlib.Path(d)/'a.json';template=json.loads((P/'BENCHMARK_APPROVAL_TEMPLATE.json').read_text());a.write_text(json.dumps(template))
   with self.assertRaises(PermissionError):approval_check(p,a,models=['B3'])
   template.update(status='APPROVED',protocol_sha256=filehash(p),selection_rule_approved=True,reviewer='SYNTHETIC FIXTURE',approved_at_utc='2026-01-01T00:00:00Z',reference='FIXTURE',output_custody='fixture',access_restrictions='fixture');a.write_text(json.dumps(template))
   with self.assertRaises(PermissionError):approval_check(p,a,models=['B3'])
   template.update(fixture=True,reviewer='SYNTHETIC',reference='fixture',output_custody='fixture',access_restrictions='fixture');a.write_text(json.dumps(template))
   with self.assertRaises(PermissionError):approval_check(p,a,models=['B3'])
   with self.assertRaises(PermissionError):approval_check(p,a,models=['B3','A3-10'])
   expected=filehash(p);p.write_text(p.read_text()+' ')
   with self.assertRaises(PermissionError):require_protocol_digest(p,expected)
 def test_independent_verification_inventory(self):
  # Fabricated synthetic output is checked only in a local temporary directory; no benchmark worker is run.
  with tempfile.TemporaryDirectory() as d:
   root=pathlib.Path(d);p=root/'benchmark_protocol.json';p.write_bytes((P/'benchmark_protocol.json').read_bytes());proto=json.loads(p.read_text());a=root/'benchmark_approval.json';approval=json.loads((P/'BENCHMARK_APPROVAL_TEMPLATE.json').read_text());approval.update(fixture=True,status='APPROVED',protocol_sha256=filehash(p),selection_rule_approved=True,reviewer='SYNTHETIC',approved_at_utc='2026-01-01T00:00:00Z',reference='fixture',output_custody='fixture',access_restrictions='fixture');a.write_text(json.dumps(approval))
   np.savez(root/'canonical_split.npz',train=np.arange(0,150),validation=np.arange(150,190),test=np.arange(190,230));ev,bg=sample_ids(np.arange(0,150),np.arange(150,190),np.arange(190,230))
   source_files={'fixture.py':hashlib.sha256(b'# synthetic fixture').hexdigest()}
   with zipfile.ZipFile(root/'benchmark_source.zip','w') as z:z.writestr('fixture.py',b'# synthetic fixture');z.writestr('qa_manifest.json',json.dumps({'files':source_files}))
   for name in ('benchmark_run.log','runtime_config.json','evidence/setup.json','evidence/environment_replay.json','evidence/dependency_import_diagnostic.json'):
    f=root/name;f.parent.mkdir(parents=True,exist_ok=True);f.write_text('synthetic fixture')
   models=['B3','A3-10'];(root/'run_identity.json').write_text(json.dumps({'models':models,'protocol_sha256':filehash(p),'approval_sha256':filehash(a),'source_files':source_files}));summaries={}
   for model_name,nfeatures in [('B3',21),('A3-10',10)]:
    model=root/model_name;model.mkdir();features=['f'+str(i) for i in range(nfeatures)];arrays={}
    for budget in proto['budgets']:
     for seed in proto['seeds']:
      cfg=model/('%02d_%02d'%(budget,seed));cfg.mkdir();rng=np.random.default_rng(seed+budget);v=rng.normal(0,.001,(20,nfeatures));arrays[budget,seed]=v;base=np.full(20,.5);pred=base+v.sum(axis=1)
      np.savez_compressed(cfg/'arrays.npz',values=v,base_values=base,predictions=pred,residuals=np.zeros(20),evaluation_ids=ev,background_ids=bg,features=features,varying_features=np.full(20,nfeatures),max_evals=np.full(20,budget*(2*nfeatures+1)),effective_permutations=np.full(20,budget))
      m={'model':model_name,'budget':budget,'seed':seed,'identity':{'archive_sha256':'a336e8c2760ab46b4beeae38b3a3beeb326190fa8aa42f02035b0e6202bc596d','registry_sha256':'d6a3bcb5fad6b67cb57414aa37f4a290018fd3084359721bc044d1ba61bbe2eb'},'shap_version':'0.54.1','measured_seconds':1.,'warmup_seconds':.1,'peak_rss_bytes':100,'prediction_rows':200};(cfg/'metadata.json').write_text(json.dumps(m))
    stats=summary(arrays,features);stats['selection_decision']='HUMAN_REVIEW_REQUIRED';stats['capacity_estimates']={str(b):{'seconds_for_500_plus_local_cases':{str(k):(500+k)/20 for k in proto['local_case_scenarios']},'rows_per_second_min':20.,'prediction_rows_per_second_min':200.,'peak_worker_rss_bytes':100} for b in proto['budgets']};(model/'summary.json').write_text(json.dumps(stats));summaries[model_name]=stats
    with (model/'feature_rankings.csv').open('w',newline='') as f:
     w=csv.DictWriter(f,fieldnames=['budget','seed','rank','feature','mean_abs_shap']);w.writeheader()
     for v in stats['per_run']:
      for i,feature in enumerate(v['ranking'],1):w.writerow({'budget':v['budget'],'seed':v['seed'],'rank':i,'feature':feature,'mean_abs_shap':v['importance'][features.index(feature)]})
   decision={'models':models,'strict_stability_pass_both':all(q['top5_set_equal_4_vs_16'] and q['ordered_top10_equal_4_vs_16'] for q in summaries.values()),'per_model':{m:{k:q[k] for k in ('top5_set_equal_4_vs_16','ordered_top10_equal_4_vs_16')} for m,q in summaries.items()},'capacity_decision':'CAPACITY_DECISION_PENDING','selection_decision':'HUMAN_REVIEW_REQUIRED','reserve_fraction':.2,'lime_perturbations_up_to_total':80000,'lime_runtime':'UNMEASURED','shap_seconds_500_plus_8_two_models':{str(b):50.8 for b in proto['budgets']}}
   (root/'benchmark_decision.json').write_text(json.dumps(decision))
   from benchmark_resources import capture_resources
   capture_resources(root,{})
   with patch.object(verify,'approval_check',return_value=(proto,approval)),patch.object(verify,'EXPECTED_SPLIT_SHA',filehash(root/'canonical_split.npz')):
    source_sha=filehash(root/'benchmark_source.zip');self.assertEqual(verify.verify_content(root,source_sha)['configurations'],18)
    bad=root/'A3-10'/'16_47'/'arrays.npz';saved=bad.read_bytes()
    with np.load(bad,allow_pickle=False) as a:changed={k:a[k] for k in a.files}
    changed['evaluation_ids']=changed['evaluation_ids'].copy();changed['evaluation_ids'][0]+=1;np.savez_compressed(bad,**changed)
    with self.assertRaises(ValueError):verify.verify_content(root,source_sha)
    bad.write_bytes(saved);bad.unlink()
    with self.assertRaises((FileNotFoundError,ValueError)):verify.verify_content(root,source_sha)
    bad.write_bytes(saved);verify.finalize(root,source_sha);self.assertEqual(verify.verify(root,source_sha)['configurations'],18)
    (root/'B3'/'01_11'/'metadata.json').write_text('{}')
    with self.assertRaises(ValueError):verify.verify(root,source_sha)
 def test_resource_reserve_unknown_and_known(self):
  from benchmark_resources import capture_resources
  with tempfile.TemporaryDirectory() as d:
   r=capture_resources(d,{},1);self.assertEqual(r['observed_benchmark_reserve_checks']['time'],'UNKNOWN')
   r=capture_resources(d,{'session_time_limit_seconds':10},9);self.assertEqual(r['observed_benchmark_reserve_checks']['time'],'OBSERVED_BENCHMARK_OVER_80_PERCENT')
 def test_incomplete_rejected(self):
  with tempfile.TemporaryDirectory() as d:
   with self.assertRaises((FileNotFoundError,ValueError)):verify.verify(d,'0'*64)
if __name__=='__main__':unittest.main()
