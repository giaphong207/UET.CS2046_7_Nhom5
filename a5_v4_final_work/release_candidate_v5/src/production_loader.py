"""Byte-only subject preparation and separately gated original-model recovery."""
import hashlib,json,pathlib,sys,zipfile
from verify_inputs import verify,filehash
from m0_transport import recover_m0

MODEL_KEYS={'B0','B1','B2','B3','A1','A2','A3-5','A3-10','A3-15','A3-21'}

def input_path(value,root='/kaggle/input'):
 root=pathlib.Path(root).resolve();p=pathlib.Path(value).resolve()
 if root not in p.parents or not p.is_file():raise ValueError('input path must be a file under input root')
 return p

def subject_only(config,working_root,*,input_root='/kaggle/input'):
 """Hash and inspect bytes; never parse held-out observations or unpickle registry."""
 m0=input_path(config['m0_input'],input_root);data=input_path(config['data'],input_root);candidate=input_path(config['candidate_source'],input_root);notebook=input_path(config['release_notebook'],input_root);reviewer_key=input_path(config['reviewer_public_key'],input_root)
 from scope_and_subject import extract_source
 raw=candidate.read_bytes()
 if candidate.name.endswith('.base64.txt'):
  import base64
  raw=base64.b64decode(raw,validate=True)
 extraction=pathlib.Path(working_root)/'candidate_source';manifest=extract_source(raw,extraction,config['candidate_source_sha256'])
 recovered=recover_m0(m0,pathlib.Path(working_root)/'m0_recovered');source=recovered/'a4';dev=recovered/'original_dev.zip';auth=recovered/'A4_DEV_AUTHORIZATION.json';split=source/'shared_splits/shared_split_indices.npz'
 identity=verify(dev,auth,source,data,split)
 sys.path.insert(0,str(source/'src'))
 from diabetes_research.dev_v4 import environment
 env=environment()
 with zipfile.ZipFile(dev) as z:
  selection=json.loads(z.read('selection.json'));lock=json.loads(z.read('selection_lock.json'));m=json.loads(z.read('manifest.json'));features=json.loads(z.read('feature_sets.json'))
  if selection!=lock['selection'] or selection['thresholds']!=m['thresholds'] or selection['final_model']!='B3' or selection['reduced_model']!='A3-10':raise ValueError('selection mismatch')
  if features['B3']!=list(dict.fromkeys(features['B3'])) or len(features['B3'])!=21 or len(features['A3-10'])!=10 or [x for x in features['B3'] if x in features['A3-10']]!=features['A3-10']:raise ValueError('feature order mismatch')
 subject={'schema':'A5_V4_PRODUCTION_SUBJECT_5','scope':'UNIFIED_A5_V4_FINAL','inputs':identity,'selection_sha256':hashlib.sha256(json.dumps(selection,sort_keys=True,separators=(',',':')).encode()).hexdigest(),'candidate_source_sha256':config['candidate_source_sha256'],'source_manifest_sha256':manifest,'protocol_sha256':filehash(extraction/'protocol_candidate.json'),'notebook_sha256':filehash(notebook),'environment_lock_sha256':filehash(extraction/'environment_kaggle.lock'),'environment':env,'attempt_register_descriptor':config['attempt_register_descriptor'],'reviewer_public_key_sha256':filehash(reviewer_key),'run_contract':'1000_attempts_5_AP_3_F2_SHAP4_LIME5000'}
 if filehash(extraction/'environment_kaggle.lock')!='6864913e08a80c69a6c8aae333bc7cfeb24e8e3264628d56f6346b827eb4b19d':raise ValueError('environment lock mismatch')
 return subject,{'source':source,'dev':dev,'auth':auth,'data':data,'split':split,'features':features,'selection':selection,'manifest':m}

def authorized_load(context,subject,authorization,reservation,*,public_key,register):
 """Only after authorization + remote durable reservation; must not be called in QA."""
 if not isinstance(authorization,dict) or authorization.get('status')!='APPROVED' or authorization.get('subject')!=subject or not all(authorization.get(k) for k in ('reviewer','approved_at_utc','reference','custody','access_restrictions')):raise PermissionError('exact subject authorization required')
 if not isinstance(reservation,dict) or reservation.get('status')!='TEST_STARTED_DURABLY_RESERVED' or reservation.get('subject_sha256')!=hashlib.sha256(json.dumps(subject,sort_keys=True,separators=(',',':')).encode()).hexdigest():raise PermissionError('durable test_started reservation required')
 from approval_crypto import verify_approval
 verify_approval(subject,authorization,public_key)
 register.assert_started(subject,reservation['attempt_id'])
 # Trusted reviewer key ownership and shared-backend access controls require independent review.
 import io,joblib,numpy as np,pandas as pd
 source=pathlib.Path(context['source']);sys.path.insert(0,str(source/'src'))
 from registry_contract import check_registry
 from diabetes_research.modeling import model_configuration,FoldAwareXGB,ExactTopKSelectFromModel
 from sklearn.pipeline import Pipeline
 from sklearn.dummy import DummyClassifier
 from sklearn.ensemble import RandomForestClassifier
 from sklearn.linear_model import LogisticRegression
 from sklearn.preprocessing import StandardScaler
 from xgboost import XGBClassifier
 from lime.lime_tabular import LimeTabularExplainer
 from scoped_fit_guard import ScopedFitGuard
 with zipfile.ZipFile(context['dev']) as z:
  features=json.loads(z.read('feature_sets.json'));selection=json.loads(z.read('selection.json'));lock=json.loads(z.read('selection_lock.json'));manifest=json.loads(z.read('manifest.json'))
  reg=joblib.load(io.BytesIO(z.read('fitted_models.joblib')));ts=check_registry(reg,features,selection,lock,manifest);models=reg['models'];config=model_configuration(models)
  for n in ('A1','B3'):config[n+'_native_xgboost']=models[n].named_steps['model'].core_.get_xgb_params()
  if config!=manifest['model_configurations']:raise ValueError('model configuration mismatch')
  with np.load(context['split'],allow_pickle=False) as sp:train=sp['train'].copy();test=sp['test'].copy()
  if len(np.unique(test))!=len(test) or np.intersect1d(train,test).size:raise ValueError('invalid split')
  cols=features['B3'];wanted=set(map(int,test));df=pd.read_csv(context['data'],usecols=cols+['Diabetes_binary'],skiprows=lambda i:i>0 and i-1 not in wanted);df.index=np.sort(test);df=df.loc[test];X=df.loc[:,cols];labels=df['Diabetes_binary'].to_numpy()
  trainset=set(map(int,train));T=pd.read_csv(context['data'],usecols=cols,skiprows=lambda i:i>0 and i-1 not in trainset);T.index=np.sort(train);T=T.loc[train,cols]
  classes=(Pipeline,DummyClassifier,RandomForestClassifier,LogisticRegression,StandardScaler,FoldAwareXGB,ExactTopKSelectFromModel,XGBClassifier)
  probs={}
  with ScopedFitGuard(classes,StandardScaler,LimeTabularExplainer,T.to_numpy(dtype=float)):
   for n in sorted(MODEL_KEYS-{'A2'}):
    model=models[n]
    if not np.array_equal(getattr(model,'classes_',None),[0,1]):raise ValueError('class order mismatch: '+n)
    probs[n]=model.predict_proba(X)[:,1]
  probs['A2']=probs['A1'];probs['FINAL']=probs['B3'];probs['REDUCED']=probs['A3-10'];thresholds=ts['applied'];thresholds['FINAL']=thresholds['B3'];thresholds['REDUCED']=thresholds['A3-10']
  return {'ids':test,'labels':labels,'features':features,'train':T,'held':X,'models':models,'probabilities':probs,'thresholds':thresholds,'fit_classes':classes}
