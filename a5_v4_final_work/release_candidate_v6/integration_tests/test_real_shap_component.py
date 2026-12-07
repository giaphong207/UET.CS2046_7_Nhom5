"""Real audited SHAP dependency; deterministic synthetic classifier/data only."""
import pathlib,sys,unittest
import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
R=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'src'))
from explanation_interfaces import PredictionAdapter
from explanation_candidate import shap_four
class RealShap(unittest.TestCase):
 def test_four_permutations_and_additivity(self):
  rng=np.random.default_rng(42);f=pd.DataFrame(rng.normal(size=(120,3)),columns=['a','b','c']);y=(f['a']>0).astype(int);model=LogisticRegression().fit(f,y);adapter=PredictionAdapter(model,list(f.columns),list(f.columns),reduced=False)
  result=shap_four(adapter,f.iloc[:100].to_numpy(),f.iloc[100:102].to_numpy());self.assertEqual(result['effective_permutations'],[4,4]);self.assertTrue(all(abs(x)<1e-5 for x in result['residuals']));self.assertEqual(model.coef_.shape,(1,3))
if __name__=='__main__':unittest.main()
