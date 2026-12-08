import sys,pathlib
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np,pytest
from a5_core import validate,metrics,paired_bootstrap,PAIRS
from final_consumer import require_final_approval

def test_metrics_confusion():
 m=metrics([0,0,1,1],[.1,.8,.2,.9],range(4),.5)
 assert (m['tn'],m['fp'],m['fn'],m['tp'])==(1,1,1,1)
 assert m['f1']==m['f2']==m['specificity']==m['balanced_accuracy']==.5

def test_zero_denominators():
 m=metrics([1,1],[.1,.2],[1,2],.5)
 assert m['precision']==m['recall']==m['f1']==m['f2']==0 and np.isnan(m['specificity']) and np.isnan(m['roc_auc'])

@pytest.mark.parametrize('y,p,ids',[([0,1],[.1],[1,2]),([0,1],[.1,.2],[1,1]),([0,2],[.1,.2],[1,2]),([0,1],[.1,float('nan')],[1,2]),([0,1],[.1,1.1],[1,2])])
def test_invalid_rows(y,p,ids):
 with pytest.raises(ValueError): validate(y,p,ids)

def test_bootstrap_determinism_and_alias():
 y=np.array([0,1]*10);p=np.linspace(.01,.99,20); q=p[::-1]; probs=dict(B1=p,B2=q,B3=p,A1=q,A2=p,REDUCED=q,FINAL=p)
 r,d,v=paired_bootstrap(y,probs,np.arange(20),attempts=30);r2,d2,v2=paired_bootstrap(y,probs,np.arange(20),attempts=30)
 assert r==r2 and np.array_equal(d,d2) and np.array_equal(v,v2)
 assert [x['comparison'] for x in r]==[x[0] for x in PAIRS]
 assert (r[-1]['point'],r[-1]['ci_low'],r[-1]['ci_high'])==(0,0,0)

def test_release_missing():
 with pytest.raises(PermissionError):require_final_approval(None,{})

def test_release_invalid(tmp_path):
 p=tmp_path/'auth.json';p.write_text('{}')
 with pytest.raises(PermissionError):require_final_approval(p,{})

def test_release_missing_decision_approval_is_rejected(tmp_path):
 p=tmp_path/'auth.json';p.write_text('{"status":"APPROVED","scope":"UNIFIED_A5_V4_FINAL","approver":"a","approved_at":"b","reference":"c","subject":{"x":1}}')
 with pytest.raises(PermissionError):require_final_approval(p,{})
