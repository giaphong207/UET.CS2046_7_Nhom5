import pathlib,sys,unittest
import numpy as np
R=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'src'))
from verify_production import independent_metrics
from a5_core import metrics
class IndependentMetrics(unittest.TestCase):
 def test_synthetic_confusion_and_metrics(self):
  y=np.array([0,0,1,1]);p=np.array([.1,.7,.2,.9]);m=independent_metrics(y,p,.5);self.assertEqual((m['tn'],m['fp'],m['fn'],m['tp']),(1,1,1,1));self.assertAlmostEqual(m['f2'],.5)
  expected=metrics(y,p,np.arange(4),.5)
  for k in expected:self.assertTrue(np.isclose(m[k],expected[k],equal_nan=True))
if __name__=='__main__':unittest.main()
