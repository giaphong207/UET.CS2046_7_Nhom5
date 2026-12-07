"""Synthetic data only; requires the real audited LIME and sklearn packages."""
import copy, pathlib, sys, unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from lime.lime_tabular import LimeTabularExplainer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectFromModel
D=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(D/'src'))
from registry_contract import ForbidFit
from scoped_fit_guard import ScopedFitGuard
from explanation_interfaces import PredictionAdapter

class RealLimeGuard(unittest.TestCase):
 def setUp(self):
  rng=np.random.default_rng(42);self.ref=rng.normal(size=(160,4));y=(self.ref[:,0]+self.ref[:,2]>0).astype(int)
  self.names=['f0','f1','f2','f3'];self.frame=pd.DataFrame(self.ref,columns=self.names)
  self.scaler=StandardScaler().fit(self.ref);self.selector=SelectFromModel(LogisticRegression(),max_features=2,threshold=-np.inf).fit(self.frame,y)
  self.selected=list(np.asarray(self.names)[self.selector.get_support()]);self.full=LogisticRegression().fit(self.frame,y);self.model=LogisticRegression().fit(self.frame[self.selected],y)
  self.pipe=Pipeline([('selection',self.selector),('model',self.model)])
 def guard(self):return ScopedFitGuard((Pipeline,LogisticRegression,SelectFromModel),StandardScaler,LimeTabularExplainer,self.ref)
 def explainer(self):return LimeTabularExplainer(self.ref,feature_names=self.names,mode='classification',discretize_continuous=True,discretizer='quartile',random_state=42)
 def test_v1_conflict_is_reproduced(self):
  with ForbidFit((StandardScaler,)):
   with self.assertRaisesRegex(RuntimeError,'fit forbidden'):self.explainer()
 def test_real_explanation_and_predictive_state(self):
  old=(self.scaler.mean_.copy(),self.selector.get_support().copy(),self.full.coef_.copy(),self.model.coef_.copy())
  adapters=[PredictionAdapter(self.full,self.names,self.names,reduced=False),PredictionAdapter(self.pipe,self.names,self.selected,reduced=True)]
  for adapter in adapters:
   ref=self.frame[adapter.features].to_numpy();ridge_calls=[];original=Ridge.fit
   def observed(obj,*args,**kw):ridge_calls.append(1);return original(obj,*args,**kw)
   with patch.object(Ridge,'fit',observed), ScopedFitGuard((Pipeline,LogisticRegression,SelectFromModel),StandardScaler,LimeTabularExplainer,ref):
    ex=LimeTabularExplainer(ref,feature_names=adapter.features,mode='classification',discretize_continuous=True,discretizer='quartile',random_state=42)
    result=ex.explain_instance(ref[0],adapter.lime,labels=(1,),num_features=min(10,len(adapter.features)),num_samples=5000,distance_metric='euclidean')
    self.assertTrue(result.as_map()[1]);self.assertTrue(ridge_calls)
    for op in [lambda:self.scaler.fit(self.ref),lambda:self.scaler.partial_fit(self.ref),lambda:StandardScaler().fit(self.ref),lambda:ex.scaler.fit(ref),lambda:self.selector.fit(self.frame,np.ones(len(ref))),lambda:self.pipe.fit(self.frame,np.ones(len(ref))),lambda:self.full.fit(self.frame,np.ones(len(ref)))]:
     with self.assertRaisesRegex(RuntimeError,'fit forbidden'):op()
  for before,after in zip(old,(self.scaler.mean_,self.selector.get_support(),self.full.coef_,self.model.coef_)):np.testing.assert_array_equal(before,after)
 def test_exception_restores_all_methods(self):
  original=StandardScaler.fit;partial=StandardScaler.partial_fit;pipe=Pipeline.fit
  with self.assertRaisesRegex(ValueError,'injected'):
   with self.guard():raise ValueError('injected')
  self.assertIs(StandardScaler.fit,original);self.assertIs(StandardScaler.partial_fit,partial);self.assertIs(Pipeline.fit,pipe)
  StandardScaler().fit(self.ref)
 def test_wrong_reference_rejected(self):
  with self.guard():
   with self.assertRaisesRegex(RuntimeError,'fit forbidden'):LimeTabularExplainer(self.ref.copy(),random_state=42)
if __name__=='__main__':unittest.main()
