import pathlib,sys,tempfile,unittest
R=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'src'))
from attempt_register import transition
class AttemptRegister(unittest.TestCase):
 def test_success_prevents_repeat(self):
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'events';base={'subject_sha256':'abc','attempt_id':'one'};transition(p,dict(base,type='test_started'));transition(p,dict(base,type='test_completed',output_inventory_sha256='out',verifier_sha256='verified'));before=p.read_bytes()
   with self.assertRaises(PermissionError):transition(p,dict(base,attempt_id='two',type='test_started'))
   self.assertEqual(before,p.read_bytes())
 def test_retry_requires_failure_evidence_and_authorization(self):
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'events';base={'subject_sha256':'abc','attempt_id':'one'};transition(p,dict(base,type='test_started'));transition(p,dict(base,type='infrastructure_failure',metric_generated_or_viewed=False,evidence_ref='incident'))
   with self.assertRaises(PermissionError):transition(p,dict(base,attempt_id='two',type='test_started'))
   transition(p,dict(base,attempt_id='two',type='test_started',independent_retry_authorization_ref='synthetic-only-ref'))
   transition(p,dict(base,attempt_id='two',type='infrastructure_failure',metric_generated_or_viewed=True,evidence_ref='incident2'))
   with self.assertRaises(PermissionError):transition(p,dict(base,attempt_id='three',type='test_started',independent_retry_authorization_ref='synthetic-only-ref'))
 def test_corrupt_log_is_preserved_and_blocks(self):
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'events';p.write_text('{broken');old=p.read_bytes()
   with self.assertRaises(ValueError):transition(p,{'subject_sha256':'abc','attempt_id':'one','type':'test_started'})
   self.assertEqual(old,p.read_bytes())
if __name__=='__main__':unittest.main()
