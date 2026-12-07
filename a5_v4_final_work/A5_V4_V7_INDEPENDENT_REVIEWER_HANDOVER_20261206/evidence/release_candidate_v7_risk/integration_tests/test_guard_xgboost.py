"""Synthetic-only audited XGBoost guard regression; import is mandatory."""
import pathlib,sys,unittest
import numpy as np
from xgboost import XGBClassifier
from lime.lime_tabular import LimeTabularExplainer
from sklearn.preprocessing import StandardScaler
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'src'))
from scoped_fit_guard import ScopedFitGuard
class XGBoostGuard(unittest.TestCase):
 def test_fit_blocked(self):
  x=np.arange(40,dtype=float).reshape(20,2)
  with ScopedFitGuard((XGBClassifier,),StandardScaler,LimeTabularExplainer,x):
   with self.assertRaisesRegex(RuntimeError,'fit forbidden'):XGBClassifier().fit(x,np.arange(20)%2)
if __name__=='__main__':unittest.main()

class A4SelectorGuard(unittest.TestCase):
 def test_actual_a4_selector_and_wrapper_are_blocked(self):
  sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent/'a4_source'))
  from diabetes_research.modeling import ExactTopKSelectFromModel, FoldAwareXGB
  import pandas as pd
  x=pd.DataFrame(np.random.default_rng(42).normal(size=(60,4)),columns=list('abcd'))
  y=np.arange(len(x))%2
  selector=ExactTopKSelectFromModel(FoldAwareXGB(n_estimators=2,n_jobs=1),k=2).fit(x,y)
  support=selector.get_support().copy()
  with ScopedFitGuard((ExactTopKSelectFromModel,FoldAwareXGB,XGBClassifier),StandardScaler,LimeTabularExplainer,x.to_numpy()):
   with self.assertRaisesRegex(RuntimeError,'fit forbidden'):selector.fit(x,y)
   with self.assertRaisesRegex(RuntimeError,'fit forbidden'):FoldAwareXGB().fit(x,y)
  np.testing.assert_array_equal(selector.get_support(),support)
