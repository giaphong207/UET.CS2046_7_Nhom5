"""Wiring test: SHAP mocked explicitly; actual LIME and synthetic data only."""
import pathlib,sys,unittest
from unittest.mock import patch
import numpy as np,pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import SelectFromModel
from sklearn.pipeline import Pipeline
R=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'src'))
from explanation_interfaces import PredictionAdapter
from integrated_candidate import APPLIED,explain_candidate
class OrchestrationWiring(unittest.TestCase):
 def test_synthetic_full_reduced_cases_and_guard_with_mock_shap(self):
  rng=np.random.default_rng(42);names=['a','b','c'];data=pd.DataFrame(rng.normal(size=(630,3)),columns=names);y=(data.a+data.b>0).to_numpy(dtype=int);train=data.iloc[:110];held=data.iloc[110:];labels=y[110:]
  m=LogisticRegression().fit(train,y[:110]);selector=SelectFromModel(LogisticRegression(),threshold=-np.inf,max_features=2).fit(train,y[:110]);selected=list(np.asarray(names)[selector.get_support()]);rm=LogisticRegression().fit(train[selected],y[:110]);pipe=Pipeline([('selection',selector),('model',rm)]);adapters={'FINAL':PredictionAdapter(m,names,names,reduced=False),'REDUCED':PredictionAdapter(pipe,names,selected,reduced=True)}
  probs={'FINAL':m.predict_proba(held)[:,1],'REDUCED':rm.predict_proba(held[selected])[:,1]}
  def fake_shap(adapter,reference,rows):return {'values':np.zeros((len(rows),len(adapter.features))),'mocked':True}
  with patch('integrated_candidate.shap_four',side_effect=fake_shap):
   result=explain_candidate(train,held,labels,probs,APPLIED,adapters,(Pipeline,LogisticRegression,SelectFromModel),{'FINAL':[],'REDUCED':[]})
  self.assertEqual(len(result['global_row_ids']),500);self.assertEqual(len(result['background_row_ids']),100)
  for alias in ('FINAL','REDUCED'):
   part=result['models'][alias];self.assertTrue(part['shap']['mocked']);self.assertEqual(len(part['lime']),len(part['lime_row_ids']));self.assertLessEqual(len(part['lime']),8);self.assertTrue(all(x['prediction_rows']==5000 for x in part['lime']))
if __name__=='__main__':unittest.main()
