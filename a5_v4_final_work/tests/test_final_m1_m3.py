import json,pathlib,sys,tempfile,unittest,shutil
from unittest.mock import Mock
import numpy as np
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
import final_consumer as f
from a5_core import paired_bootstrap,metrics
from close_m0 import evidence_inventory
class ToyModel:
 def __init__(self,p):self.p=np.asarray(p);self.classes_=np.array([0,1])
 def fit(self,*args):raise AssertionError('fit called')
 def predict_proba(self,X):return np.column_stack((1-self.p,self.p))
def sample():
 y=np.array([0,1,0,1,0,1,0,1]);ids=np.arange(100,108);p=np.array([.1,.7,.4,.9,.2,.6,.3,.8]);models={k:ToyModel(p if k not in ('B1','B2') else p[::-1]) for k in f.EXPECTED_MODELS};models['A2']=models['A1']
 prob=f.predict_models(models,np.zeros((8,2)),(ToyModel,))
 th={k:.4 for k in prob};th.update(A1=.5,FINAL=.4,REDUCED=.4)
 return dict(ids=ids,frame_ids=ids.copy(),y=y,probabilities=prob,thresholds=th,feature_order=['a','b'],expected_feature_order=['a','b'],registry_reference={'aliases':{'FINAL':'B3','REDUCED':'A3-10'}})
class Tests(unittest.TestCase):
 def setUp(self):
  self.temp=tempfile.TemporaryDirectory();self.root=pathlib.Path(self.temp.name);self.subject={'schema':'SYNTHETIC_ONLY','scope':'UNIFIED_A5_V4_FINAL','contract':'fixture'};self.auth=self.root/'auth.json';self.write_auth()
 def tearDown(self):self.temp.cleanup()
 def write_auth(self,**kw):
  a=dict(status='APPROVED',scope='UNIFIED_A5_V4_FINAL',subject=self.subject,approver='synthetic',approved_at='synthetic',reference='synthetic',decisions_approved=True);a.update(kw);self.auth.write_text(json.dumps(a))
 def test_missing_authorization_no_loader(self):
  loader=Mock();self.auth.unlink()
  with self.assertRaises(PermissionError):f.evaluate_authorized(self.auth,self.subject,loader,self.root/'out')
  loader.assert_not_called()
 def test_scope(self):
  self.write_auth(scope='DEV')
  with self.assertRaises(PermissionError):f.require_final_approval(self.auth,self.subject)
 def test_subject_tamper(self):
  self.write_auth(subject={'bad':True})
  with self.assertRaises(PermissionError):f.require_final_approval(self.auth,self.subject)
 def test_evidence_tamper(self):
  source=pathlib.Path(__file__).resolve().parents[1]/'m0_registry_evidence_20261202';copy=self.root/'evidence';shutil.copytree(source,copy);(copy/'registry_verification_report.json').write_text('{}')
  with self.assertRaisesRegex(ValueError,'M0 evidence mismatch'):evidence_inventory(copy)
 def test_feature_order(self):
  p=sample();p['feature_order']=['b','a']
  with self.assertRaisesRegex(ValueError,'feature order'):f.evaluate_authorized(self.auth,self.subject,lambda:p,self.root/'out',attempts=3)
 def test_row_identity(self):
  with self.assertRaisesRegex(ValueError,'row identity'):f.validate_rows([2,3],[3,2],[0,1])
  with self.assertRaisesRegex(ValueError,'row identity'):f.validate_rows([2,2],[2,2],[0,1])
 def test_alias_and_threshold(self):
  p=sample();p['probabilities']['FINAL']=np.zeros(8)
  with self.assertRaisesRegex(ValueError,'alias'):f.export_evaluation(self.root/'o1',p['ids'],p['y'],p['probabilities'],p['thresholds'],{}, {},attempts=3)
  p=sample();p['thresholds']['A1']=.4
  with self.assertRaisesRegex(ValueError,'threshold'):f.export_evaluation(self.root/'o2',p['ids'],p['y'],p['probabilities'],p['thresholds'],{}, {},attempts=3)
 def test_wrong_class_order(self):
  p=sample();model=ToyModel([.1,.2]);model.classes_=np.array([1,0]);models={k:model for k in f.EXPECTED_MODELS}
  with self.assertRaisesRegex(ValueError,'class order'):f.predict_models(models,np.zeros((2,1)),(ToyModel,))
 def test_model_fitting_forbidden(self):
  sys.path.insert(0,str(pathlib.Path(f.ROOT/'kaggle_registry_revised/src')))
  from registry_contract import ForbidFit
  with ForbidFit((ToyModel,)):
   with self.assertRaisesRegex(RuntimeError,'fit forbidden'):ToyModel([.5]).fit(None)
 def test_bootstrap_deterministic(self):
  p=sample();a,idx,valid=paired_bootstrap(p['y'],p['probabilities'],p['ids'],attempts=25);b,j,v=paired_bootstrap(p['y'],p['probabilities'],p['ids'],attempts=25)
  self.assertEqual(a,b);self.assertTrue(np.array_equal(idx,j) and np.array_equal(valid,v));self.assertEqual((a[-1]['point'],a[-1]['ci_low'],a[-1]['ci_high']),(0,0,0))
 def test_metrics_confusion(self):
  m=metrics([0,0,1,1],[.1,.8,.2,.9],range(4),.5);self.assertEqual((m['tn'],m['fp'],m['fn'],m['tp']),(1,1,1,1));self.assertEqual(m['f2'],.5)
 def test_synthetic_authorized_end_to_end_and_export(self):
  r=f.evaluate_authorized(self.auth,self.subject,sample,self.root/'out');out=pathlib.Path(r['directory']);self.assertTrue(f.verify_output(out))
  with np.load(out/'bootstrap_draws.npz') as data:self.assertEqual(data['indices'].shape,(1000,8));self.assertEqual(data['seed'],42)
  self.assertTrue((out/'test_metrics.csv').is_file());self.assertTrue((out/'test_predictions.npz').is_file());(out/'test_metrics.csv').write_text('tampered')
  with self.assertRaisesRegex(ValueError,'integrity mismatch'):f.verify_output(out)
 def test_selection_lock_mismatch(self):
  sys.path.insert(0,str(pathlib.Path(f.ROOT/'kaggle_registry_revised/tests')));from test_m0 import fixture
  sys.path.insert(0,str(pathlib.Path(f.ROOT/'kaggle_registry_revised/src')));from registry_contract import check_registry
  args=fixture();args[3]['selection']={'bad':'lock'}
  with self.assertRaisesRegex(ValueError,'selection binding'):check_registry(*args)
if __name__=='__main__':unittest.main()
