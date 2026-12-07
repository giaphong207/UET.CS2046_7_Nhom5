import unittest,sys,pathlib,tempfile,json
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from a5_core import validate,metrics,paired_bootstrap,PAIRS
from final_consumer import require_final_approval
class SyntheticTests(unittest.TestCase):
 def test_metrics(self):
  m=metrics([0,0,1,1],[.1,.8,.2,.9],range(4),.5)
  self.assertEqual((m['tn'],m['fp'],m['fn'],m['tp']),(1,1,1,1));self.assertEqual(m['f2'],.5)
 def test_zero(self):
  m=metrics([1,1],[.1,.2],[1,2],.5);self.assertEqual(m['f2'],0);self.assertTrue(np.isnan(m['specificity']) and np.isnan(m['roc_auc']))
 def test_invalid(self):
  for y,p,ids in [([0,1],[.1],[1,2]),([0,1],[.1,.2],[1,1]),([0,2],[.1,.2],[1,2]),([0,1],[.1,float('nan')],[1,2]),([0,1],[.1,1.1],[1,2])]:
   with self.subTest(y=y,p=p,ids=ids),self.assertRaises(ValueError):validate(y,p,ids)
 def test_bootstrap(self):
  y=np.array([0,1]*10);p=np.linspace(.01,.99,20);q=p[::-1];probs=dict(B1=p,B2=q,B3=p,A1=q,A2=p,REDUCED=q,FINAL=p)
  r,d,v=paired_bootstrap(y,probs,np.arange(20),attempts=30);r2,d2,v2=paired_bootstrap(y,probs,np.arange(20),attempts=30)
  self.assertEqual(r,r2);self.assertTrue(np.array_equal(d,d2) and np.array_equal(v,v2));self.assertEqual([x['comparison'] for x in r],[x[0] for x in PAIRS]);self.assertEqual((r[-1]['point'],r[-1]['ci_low'],r[-1]['ci_high']),(0,0,0))
 def test_missing_approval(self):
  with self.assertRaises(PermissionError):require_final_approval(None,{})
 def test_invalid_approval(self):
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'a';p.write_text('{}')
   with self.assertRaises(PermissionError):require_final_approval(p,{})
 def test_barrier(self):
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'a';p.write_text(json.dumps(dict(status='APPROVED',scope='UNIFIED_A5_V4_FINAL',approver='a',approved_at='b',reference='c',subject={'x':1})))
   with self.assertRaises(PermissionError):require_final_approval(p,{})
if __name__=='__main__':unittest.main()
