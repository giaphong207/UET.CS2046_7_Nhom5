import importlib.util,json,pathlib,sys,tempfile,unittest
import numpy as np,pandas as pd
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from explanation_interfaces import PredictionAdapter,choose_samples,choose_cases,require_explanation_policy,policy_digest
from explanation_runner import validate_shap,feature_metadata,run_shap,run_lime
import final_consumer
POLICY=json.loads((ROOT/'A5_V4_XAI_POLICY_PROPOSAL.json').read_text())
HAS_SHAP=importlib.util.find_spec('shap') is not None and importlib.util.find_spec('matplotlib') is not None
HAS_LIME=importlib.util.find_spec('lime') is not None and importlib.util.find_spec('matplotlib') is not None
FULL=['HighBP','HighChol','CholCheck','BMI','Smoker','Stroke','HeartDiseaseorAttack','PhysActivity','Fruits','Veggies','HvyAlcoholConsump','AnyHealthcare','NoDocbcCost','GenHlth','MentHlth','PhysHlth','DiffWalk','Sex','Age','Education','Income']
REDUCED=['HighBP','HighChol','CholCheck','BMI','HeartDiseaseorAttack','HvyAlcoholConsump','GenHlth','DiffWalk','Sex','Age']
class Estimator:
 classes_=np.array([0,1])
 def __init__(self,names):self.feature_names_in_=np.array(names)
 def fit(self,*args):raise RuntimeError('predictive fitting prohibited')
 def predict_proba(self,X):
  a=np.asarray(X,dtype=float);p=1/(1+np.exp(-(.01*a.sum(axis=1)-.5)));return np.column_stack((1-p,p))
class Selector:
 def get_support(self):return np.isin(FULL,REDUCED)
class Pipeline:
 classes_=np.array([0,1])
 feature_names_in_=np.array(FULL)
 def __init__(self):self.named_steps={'selection':Selector(),'model':Estimator(REDUCED)}
 def predict_proba(self,X):return self.named_steps['model'].predict_proba(X.loc[:,REDUCED])
def frame(n,start=0):
 rng=np.random.default_rng(7);data={c:rng.integers(0,2,n) for c in FULL};data['BMI']=rng.uniform(15,40,n);data['MentHlth']=rng.integers(0,31,n);data['PhysHlth']=rng.integers(0,31,n)
 for c,k in [('Age',13),('GenHlth',5),('Education',6),('Income',8)]:data[c]=rng.integers(1,k+1,n)
 return pd.DataFrame(data,index=np.arange(start,start+n))[FULL]
class TestXAI(unittest.TestCase):
 def test_final_adapter(self):
  x=frame(4);a=PredictionAdapter(Estimator(FULL),FULL,FULL,reduced=False);p=a.positive(x);self.assertEqual(p.shape,(4,));self.assertTrue(np.allclose(a.lime(x)[:,1],p))
 def test_reduced_adapter_and_pipeline(self):
  x=frame(4);pipe=Pipeline();a=PredictionAdapter(pipe,FULL,REDUCED,reduced=True);self.assertEqual(a.verify_pipeline(x,pipe.predict_proba(x)[:,1]),0)
  with self.assertRaises(ValueError):PredictionAdapter(pipe,FULL,REDUCED[::-1],reduced=True)
  with self.assertRaises(ValueError):a.positive(x[REDUCED[::-1]])
 def test_class_and_probability(self):
  est=Estimator(FULL);est.classes_=[1,0]
  with self.assertRaises(ValueError):PredictionAdapter(est,FULL,FULL,reduced=False)
  est.classes_=[0,1];est.predict_proba=lambda x:np.ones((len(x),2))*2
  with self.assertRaises(ValueError):PredictionAdapter(est,FULL,FULL,reduced=False).positive(frame(2))
 def test_samples(self):
  a,b=choose_samples(np.arange(50),np.arange(100,140),n_eval=5,n_background=4);c,d=choose_samples(np.arange(50)[::-1],np.arange(100,140)[::-1],n_eval=5,n_background=4)
  self.assertTrue(np.array_equal(a,c) and np.array_equal(b,d));self.assertFalse(set(a)&set(b))
  with self.assertRaises(ValueError):choose_samples([1,2],[2,3],n_eval=1,n_background=1)
  with self.assertRaises(ValueError):choose_samples([1,1],[2,3],n_eval=1,n_background=1)
 def test_cases_and_empty(self):
  ids=[4,3,2,1];y=[1,0,0,1];p=[.8,.1,.8,.1];cases=choose_cases(ids,y,p,.5)
  self.assertEqual([cases[k]['row_id'] for k in ('TP','TN','FP','FN')],[4,3,2,1]);self.assertEqual(cases,choose_cases(ids,y,p,.5))
  missing=choose_cases([1,2],[1,1],[.6,.7],.5);self.assertEqual(missing['TN']['status'],'NOT_AVAILABLE')
  with self.assertRaises(ValueError):choose_cases([1,1],[0,1],[.1,.9],.5)
  with self.assertRaises(ValueError):choose_cases([1,2],[0],[.1,.9],.5)
 def test_shap_shapes_additivity(self):
  self.assertTrue(np.allclose(validate_shap([[.1,.2]],[.3],[.6],1,2),0))
  with self.assertRaises(ValueError):validate_shap([[.1]],[.3],[.6],1,2)
  with self.assertRaises(ValueError):validate_shap([[.1,.2]],[.2],[.6],1,2)
  with self.assertRaises(ValueError):validate_shap([[.1,.2]],[.2,.3],[.6],1,2)
 def test_feature_types(self):
  meta=feature_metadata(REDUCED,POLICY);self.assertIn('GenHlth',meta['ordinal_as_categorical']);self.assertIn('BMI',meta['continuous_or_day_counts_discretized']);self.assertIn('HighBP',meta['binary'])
  with self.assertRaises(ValueError):feature_metadata(['unknown'],POLICY)
 def test_policy_gate_and_loader_block(self):
  with self.assertRaises(PermissionError):require_explanation_policy({},policy_digest())
  with self.assertRaises(PermissionError):require_explanation_policy({'xai_policy':True,'xai_policy_sha256':'wrong'},policy_digest())
  self.assertEqual(require_explanation_policy({'xai_policy':True,'xai_policy_sha256':policy_digest()},policy_digest())['status'],'PROPOSED_NOT_APPROVED')
  called=[]
  with self.assertRaises(PermissionError):final_consumer.evaluate_authorized(None,{'xai_policy_sha256':policy_digest()},lambda:called.append(True),'/tmp/unused_a5')
  self.assertEqual(called,[])
 def test_xai_failure_no_complete_manifest(self):
  import test_final_m1_m3 as base
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d);subject={'scope':'UNIFIED_A5_V4_FINAL','xai_policy_sha256':policy_digest()};auth=p/'auth.json'
   auth.write_text(json.dumps(dict(status='APPROVED',scope='UNIFIED_A5_V4_FINAL',subject=subject,approver='synthetic',approved_at='test',reference='test',decisions_approved=True)))
   payload=base.sample()
   def fail(out):raise RuntimeError('synthetic XAI failure')
   payload['xai_callback']=fail
   with self.assertRaisesRegex(RuntimeError,'synthetic XAI failure'):final_consumer.evaluate_authorized(auth,subject,lambda:payload,p/'out',attempts=2)
   self.assertFalse((p/'out/final_manifest.json').exists())
 @unittest.skipUnless(HAS_SHAP,'SHAP/matplotlib unavailable locally; run audited Kaggle QA')
 def test_shap_real_synthetic_plots(self):
  x=frame(25);bg=x.iloc[:15];held=x.iloc[15:].copy();a=PredictionAdapter(Estimator(FULL),FULL,FULL,reduced=False)
  with tempfile.TemporaryDirectory() as d:
   cases=choose_cases(held.index,np.array([0,1]*5),np.array([.1,.9]*5),.5)
   run_shap(a,bg,held,held.index[:4].to_numpy(),bg.index[:4].to_numpy(),cases,pathlib.Path(d)/'shap',chunk_size=2,batch_size=2)
   z=np.load(pathlib.Path(d)/'shap/shap_values.npz');self.assertEqual(z['values'].shape[1],21);self.assertTrue((pathlib.Path(d)/'shap/shap_beeswarm.pdf').is_file())
 @unittest.skipUnless(HAS_LIME,'LIME/matplotlib unavailable locally; run audited Kaggle QA')
 def test_lime_real_synthetic_reproducibility_and_plots(self):
  train=frame(30);held=frame(8,100);a=PredictionAdapter(Estimator(FULL),FULL,FULL,reduced=False);p=pd.Series(a.positive(held),index=held.index);y=pd.Series([0,1]*4,index=held.index);cases=choose_cases(held.index,y,p,.5)
  with tempfile.TemporaryDirectory() as d:
   outputs=[]
   for suffix in ('a','b'):
    out=pathlib.Path(d)/suffix;details=run_lime(a,train,held,y,p,.5,cases,out,POLICY,num_samples=100);outputs.append((details,(out/'lime_contributions.csv').read_text()));self.assertTrue(any(out.glob('*.pdf')))
   self.assertEqual(outputs[0],outputs[1]);self.assertTrue(any('weighted_r2' in v for v in outputs[0][0].values()));self.assertTrue(all(np.isfinite(v['weighted_r2']) for v in outputs[0][0].values() if 'weighted_r2' in v))
if __name__=='__main__':unittest.main()
