import pathlib,sys,unittest
import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
R=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'src'))
from explanation_candidate import lime_cases
from explanation_interfaces import PredictionAdapter
class RealLime(unittest.TestCase):
 def test_real_lime_and_guard(self):
  x=np.random.default_rng(42).normal(size=(80,3));y=(x[:,0]>0).astype(int);f=pd.DataFrame(x,columns=['x','y','z']);model=LogisticRegression().fit(f,y);coef=model.coef_.copy();adapter=PredictionAdapter(model,list(f.columns),list(f.columns),reduced=False)
  results=lime_cases(adapter,x,x[:2],categorical_indices=[],fit_classes=(Pipeline,LogisticRegression))
  self.assertEqual(len(results),2);self.assertTrue(all(a['prediction_rows']==5000 for a in results));np.testing.assert_array_equal(model.coef_,coef)
if __name__=='__main__':unittest.main()
