"""Synthetic-only integration and prespecified SHAP stability experiment."""
import json, os, pathlib, sys, time, resource
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
ROOT=pathlib.Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT),str(ROOT/'tests')]
from test_xai import FULL, REDUCED, Estimator, Pipeline, frame
from explanation_interfaces import policy_digest
from explanation_runner import run_explanations, validate_shap
import final_consumer as f

BUDGETS=(1,4,16)
SEEDS=(11,23,47)

def benchmark(out):
    # Fixed synthetic nonlinear prediction function: interactions make permutation order matter.
    rng=np.random.default_rng(741)
    background=pd.DataFrame(rng.normal(size=(32,10)),columns=[f'f{i}' for i in range(10)])
    sample=pd.DataFrame(rng.normal(size=(24,10)),columns=background.columns)
    def predict(x):
        x=np.asarray(x); z=.4*x[:,0]+.7*x[:,1]*x[:,2]-.5*x[:,3]*x[:,4]+.3*np.sin(x[:,5]*x[:,6])+.2*x[:,7]
        return 1/(1+np.exp(-z))
    values={}; records=[]
    # Untimed warmup mitigates first-call compilation bias; timings include explainer creation.
    shap.Explainer(predict,shap.maskers.Independent(background),algorithm='permutation',seed=101)(sample.iloc[:1],max_evals=21,batch_size=20)
    for budget in BUDGETS:
        for seed in SEEDS:
            np.random.seed(seed); start=time.perf_counter()
            e=shap.Explainer(predict,shap.maskers.Independent(background),algorithm='permutation',seed=seed)
            result=e(sample,max_evals=budget*21,batch_size=20)
            seconds=time.perf_counter()-start
            v=np.asarray(result.values); values[(budget,seed)]=v
            residual=validate_shap(v,np.asarray(result.base_values),predict(sample),len(sample),10)
            records.append({'permutations':budget,'seed':seed,'max_evals':budget*21,'seconds':seconds,'process_max_rss_platform_units':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'max_abs_additivity_residual':float(np.max(np.abs(residual)))})
    reference=np.mean([values[(16,s)] for s in SEEDS],axis=0)
    summaries=[]
    for budget in BUDGETS:
        vs=[values[(budget,s)] for s in SEEDS]; ranks=[np.abs(v).mean(axis=0) for v in vs]
        correlations=[float(spearmanr(ranks[i],ranks[j]).statistic) for i in range(3) for j in range(i+1,3)]
        summaries.append({'permutations':budget,'mean_seconds':float(np.mean([r['seconds'] for r in records if r['permutations']==budget])), 'mean_attribution_rmse_vs_16_seed_mean':float(np.mean([np.sqrt(np.mean((v-reference)**2)) for v in vs])), 'mean_pairwise_global_importance_spearman':float(np.mean(correlations)), 'mean_pairwise_attribution_rmse':float(np.mean([np.sqrt(np.mean((vs[i]-vs[j])**2)) for i in range(3) for j in range(i+1,3)]))})
    out.mkdir(); np.savez_compressed(out/'attributions.npz',background=background.to_numpy(),sample=sample.to_numpy(),**{f'p{k}_seed{s}':v for (k,s),v in values.items()})
    (out/'benchmark.json').write_text(json.dumps({'schema':'synthetic_shap_stability_v1','budgets':BUDGETS,'seeds':SEEDS,'features':10,'background_rows':32,'sample_rows':24,'reference':'mean of three 16-permutation runs; not ground truth','records':records,'summaries':summaries,'limits':'Synthetic nonlinear function only; timings exclude warmup, do not predict real-model runtime or establish clinical stability.'},indent=2,allow_nan=False)+'\n')

class SyntheticSelector:
    def get_support(self): return np.isin(FULL, REDUCED)
class SyntheticPipeline:
    def __init__(self, estimator):
        self.named_steps={'selection':SyntheticSelector(),'model':estimator};self.classes_=np.array([0,1]);self.feature_names_in_=np.array(FULL)
    def predict_proba(self,x):return self.named_steps['model'].predict_proba(x.loc[:,REDUCED])
    def fit(self,*args):raise AssertionError('fit forbidden during evaluation')

def integration(out):
    import joblib
    from sklearn.linear_model import LogisticRegression
    from independent_export_verify import verify
    train=frame(80,0); held=frame(16,1000); y=pd.Series([0,1]*8,index=held.index)
    # Training is synthetic fixture construction only, before the no-fit inference gate.
    labels=np.arange(len(train))%2
    full=LogisticRegression(max_iter=1000).fit(train[FULL],labels)
    reduced=SyntheticPipeline(LogisticRegression(max_iter=1000).fit(train[REDUCED],labels))
    model_path=out.parent/'SYNTHETIC_MODELS.joblib';joblib.dump({'full':full,'reduced':reduced},model_path)
    keys=f.EXPECTED_MODELS|{'FINAL','REDUCED'}
    thresholds={k:.5 for k in keys}
    subject={'schema':'SYNTHETIC_ONLY_TEST_FIXTURE','scope':'UNIFIED_A5_V4_FINAL','xai_policy_sha256':policy_digest()}
    auth=out.parent/'SYNTHETIC_TEST_AUTHORIZATION.json';auth.write_text(json.dumps(dict(status='APPROVED',scope=subject['scope'],subject=subject,approver='SYNTHETIC TEST ONLY',approved_at='fixture',reference='fixture',decisions_approved=True)))
    team={'xai_policy':True,'xai_policy_sha256':policy_digest()}
    def loader():
        loaded=joblib.load(model_path);full=loaded['full'];reduced=loaded['reduced']
        models={k:full for k in f.EXPECTED_MODELS};models['A3-10']=reduced
        probs=f.predict_models(models,held,(LogisticRegression,SyntheticPipeline))
        context={'train':train,'held':held,'y':y,'probabilities':probs,'models':{'B3':full,'A3-10':reduced},'features':{'B3':FULL,'A3-10':REDUCED},'thresholds':thresholds}
        return dict(ids=held.index.to_numpy(),frame_ids=held.index.to_numpy(),y=y.to_numpy(),probabilities=probs,thresholds=thresholds,feature_order=FULL,expected_feature_order=FULL,registry_reference={'synthetic':True},xai_callback=lambda path:run_explanations(context,path,team,policy_digest(),n_eval=8,n_background=8,lime_samples=100))
    # Verify unauthorized invocation never reaches the loader.
    invoked=[]
    try:f.evaluate_authorized(None,subject,lambda:invoked.append(True),out.parent/'forbidden')
    except PermissionError:pass
    else:raise AssertionError('missing authorization accepted')
    assert not invoked
    result=f.evaluate_authorized(auth,subject,loader,out,attempts=1000)
    assert f.verify_output(result['directory']);verify(out)
    with np.load(out/'bootstrap_draws.npz',allow_pickle=False) as draws:assert draws['indices'].shape==(1000,len(held))
    print('Synthetic integration output:',result['directory'])

if __name__=='__main__':
    target=pathlib.Path(sys.argv[1]);target.mkdir(parents=True,exist_ok=False)
    integration(target/'integration');benchmark(target/'benchmark')
