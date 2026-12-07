import json,pathlib,sys,tempfile,unittest
from unittest.mock import patch
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tests'))
import final_consumer as f
from test_final_m1_m3 import sample
from independent_export_verify import verify
class ReleaseFailureTests(unittest.TestCase):
 def test_mandatory_stages_fail_before_manifest(self):
  payload=sample()
  for stage in ('metrics','paired_bootstrap','xai','verify_output'):
   with self.subTest(stage=stage),tempfile.TemporaryDirectory() as d:
    out=pathlib.Path(d)/'output'
    def fail(*args,**kwargs):raise RuntimeError('mandatory stage failure')
    callback=fail if stage=='xai' else None
    if stage=='xai':
     with self.assertRaisesRegex(RuntimeError,'mandatory stage failure'):f.export_evaluation(out,payload['ids'],payload['y'],payload['probabilities'],payload['thresholds'],{}, {},attempts=3,xai_callback=callback)
    else:
     with patch.object(f,stage,fail),self.assertRaisesRegex(RuntimeError,'mandatory stage failure'):f.export_evaluation(out,payload['ids'],payload['y'],payload['probabilities'],payload['thresholds'],{}, {},attempts=3)
    self.assertFalse((out/'final_manifest.json').exists());self.assertFalse((out/'SHA256SUMS').exists())
 def test_real_loader_rejects_missing_release_subject_before_data_access(self):
  with patch.object(f,'subject',return_value={'fixture':True}):
   with self.assertRaisesRegex(PermissionError,'validated release subject required'):
    f.real_loader('unused','unused','unused','unused',dev_auth='unused',evidence='unused',team='unused',authorization='unused')
 def test_release_gate_rejects_missing_full_qa(self):
  import release_runner
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d);(p/'SHA256SUMS').write_text('')
   with patch.object(release_runner.consumer,'subject',return_value={}):
    with self.assertRaisesRegex(ValueError,'full QA evidence missing'):
     release_runner.build_subject({'dev':None,'dev_auth':None,'source':None,'data':None,'split':None,'m0_evidence':None,'team':None,'release_qa':str(p)})
 def test_independent_verifier_rejects_incomplete_inventory(self):
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d);(p/'SHA256SUMS').write_text('')
   with self.assertRaises((ValueError,FileNotFoundError)):verify(p)
if __name__=='__main__':unittest.main()
