import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from diabetes_research import dev_v4
from diabetes_research.v4_policy import configurations


def test_auth_subject_and_tamper(tmp_path):
    subject=dev_v4.subject()
    auth={'status':'APPROVED','subject':json.loads(json.dumps(subject)),'approver':'QA','approved_at':'2026-11-28T12:00:00+07:00','reference':'synthetic-only','decisions_approved':True}
    p=tmp_path/'approval.json'; p.write_text(json.dumps(auth))
    assert dev_v4.require_authorization(p,subject)['reference']=='synthetic-only'
    auth['subject']['dataset_sha256']='0'*64; p.write_text(json.dumps(auth))
    with pytest.raises(PermissionError): dev_v4.require_authorization(p,subject)
    with pytest.raises(PermissionError): dev_v4.require_authorization(None,subject)


def test_synthetic_training_validation_and_tampering(tmp_path,monkeypatch):
    rng=np.random.default_rng(42); X=pd.DataFrame(rng.normal(size=(150,21)),columns=[f'f{i}' for i in range(21)],index=np.arange(1000,1150))
    y=pd.Series(np.tile([0,1],75),index=X.index); Xt=X.iloc[:120]; yt=y.iloc[:120]; Xv=X.iloc[120:]; yv=y.iloc[120:]
    config=json.loads((dev_v4.SUPPORT/'protocol_v4.json').read_text())
    grids={'B1':[{'C':1.0}], 'B2':[{'n_estimators':2,'max_depth':2}], 'B3':[{'n_estimators':2,'learning_rate':0.1,'max_depth':2}]}
    monkeypatch.setattr(dev_v4,'configurations',lambda family,order:grids[family])
    selection,_=dev_v4._train_validate(Xt,yt,Xv,yv,tmp_path,config)
    assert set(selection['candidate_order'])==set(dev_v4.FINAL_CANDIDATES)
    assert selection['reduced_model'] in ('A2','A3-15','A3-10','A3-5')
    with np.load(tmp_path/'validation_predictions.npz') as p:
        assert np.array_equal(p['A1'],p['A2'])
        assert np.array_equal(p['row_index'],Xv.index)
    assert not list(tmp_path.glob('*test*'))
    import joblib
    reg=joblib.load(tmp_path/'fitted_models.joblib'); assert reg['models']['A1'] is reg['models']['A2']
    assert len(pd.read_csv(tmp_path/'feature_selection_cv.csv'))==12
    lock={'artifacts':{'selection.json':dev_v4.sha256_file(tmp_path/'selection.json')}}
    dev_v4.dump(tmp_path/'selection_lock.json',lock)
    inv={p.name:dev_v4.sha256_file(p) for p in tmp_path.iterdir() if p.is_file()}
    dev_v4.dump(tmp_path/'artifact_inventory.json',inv)
    dev_v4.dump(tmp_path/'manifest.json',{'scope':dev_v4.SCOPE,'held_out_prediction_performed':False,'artifact_sha256':inv,'selection_lock_sha256':dev_v4.sha256_file(tmp_path/'selection_lock.json'),'artifact_inventory_sha256':dev_v4.sha256_file(tmp_path/'artifact_inventory.json')})
    dev_v4.verify_artifacts(tmp_path)
    (tmp_path/'selection.json').write_text('{}')
    with pytest.raises(ValueError): dev_v4.verify_artifacts(tmp_path)


def test_exact_grid_order():
    c=json.loads((dev_v4.SUPPORT/'protocol_v4.json').read_text())
    assert [len(configurations(k,v)) for k,v in c['grid_parameter_order'].items()]==[10,10,12]
    x=configurations('B3',c['grid_parameter_order']['B3'])
    assert x[:3]==[{'n_estimators':150,'learning_rate':.05,'max_depth':4},{'n_estimators':150,'learning_rate':.05,'max_depth':6},{'n_estimators':150,'learning_rate':.1,'max_depth':4}]


def test_no_authorization_fails_before_data_access(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        raise AssertionError('data or environment access before approval')
    monkeypatch.setattr(dev_v4, 'environment', forbidden)
    monkeypatch.setattr(dev_v4, 'verify_shared_split', forbidden)
    with pytest.raises(PermissionError):
        dev_v4.run(tmp_path/'missing.csv',tmp_path/'missing.npz',tmp_path/'missing.json',tmp_path/'out',None)
    assert not (tmp_path/'out').exists()


def test_missing_canonical_split_fails_closed(tmp_path):
    with pytest.raises(FileNotFoundError):
        dev_v4.verify_shared_split(tmp_path/'missing.csv',tmp_path/'missing.npz',tmp_path/'missing.json')


def test_all_32_configurations_are_evaluated_in_order():
    from sklearn.base import BaseEstimator, ClassifierMixin
    from sklearn.pipeline import Pipeline
    from sklearn.model_selection import StratifiedKFold
    class Counter(ClassifierMixin,BaseEstimator):
        calls=0
        def __init__(self,C=1.0,n_estimators=1,max_depth=None,learning_rate=.1):
            self.C=C; self.n_estimators=n_estimators; self.max_depth=max_depth; self.learning_rate=learning_rate
        def fit(self,X,y):
            type(self).calls+=1; self.classes_=np.array([0,1]); return self
        def predict_proba(self,X):
            return np.tile([.5,.5],(len(X),1))
    X=pd.DataFrame({'x':np.arange(30)}); y=pd.Series([0,1]*15)
    folds=list(StratifiedKFold(n_splits=3,shuffle=True,random_state=42).split(X,y))
    config=json.loads((dev_v4.SUPPORT/'protocol_v4.json').read_text())
    for family in ('B1','B2','B3'):
        grid=configurations(family,config['grid_parameter_order'][family]); before=Counter.calls
        _,rows,winner=dev_v4.tune(Pipeline([('model',Counter())]),grid,X,y,folds,family)
        assert len(rows)==len(grid) and Counter.calls-before==len(grid)*3+1
        assert winner['configuration_id']==family+'-00'
        assert [json.loads(row['parameters']) for row in rows]==grid


def test_synthetic_end_to_end_manifest(monkeypatch,tmp_path):
    rng=np.random.default_rng(17)
    X=pd.DataFrame(rng.normal(size=(180,21)),columns=[f'f{i}' for i in range(21)])
    y=pd.Series(np.tile([0,1],90),name='Diabetes_binary')
    data=tmp_path/'synthetic.csv'; data.write_text('synthetic test fixture')
    archive=tmp_path/'synthetic.npz'; archive.write_bytes(b'synthetic split fixture')
    manifest=tmp_path/'synthetic.json'; manifest.write_text('{}')
    splits={'train':np.arange(120),'validation':np.arange(120,150),'test':np.arange(150,180)}
    monkeypatch.setattr(dev_v4,'CANONICAL_DATASET_SHA256',dev_v4.sha256_file(data))
    monkeypatch.setattr(dev_v4,'CANONICAL_ARCHIVE_SHA256',dev_v4.sha256_file(archive))
    monkeypatch.setattr(dev_v4,'verify_shared_split',lambda *args:(splits,{}))
    monkeypatch.setattr(dev_v4,'load_dataset',lambda *args:(X,y))
    monkeypatch.setattr(dev_v4,'environment',lambda:{'python':'synthetic','packages':{'test':'1'}})
    grids={'B1':[{'C':1.0}], 'B2':[{'n_estimators':2,'max_depth':2}], 'B3':[{'n_estimators':2,'learning_rate':0.1,'max_depth':2}]}
    monkeypatch.setattr(dev_v4,'configurations',lambda family, order:grids[family])
    subject=dev_v4.subject(); auth=tmp_path/'authorization.json'
    auth.write_text(json.dumps({'status':'APPROVED','subject':subject,'approver':'synthetic','approved_at':'2026-11-28T00:00:00+00:00','reference':'synthetic test','decisions_approved':True}))
    out=tmp_path/'result'
    dev_v4.run(data,archive,manifest,out,auth)
    result=dev_v4.verify_artifacts(out)
    assert result['scope']==dev_v4.SCOPE and result['held_out_prediction_performed'] is False
    assert result['official_a4_a5_test_complete'] is False
    assert set(result['artifact_sha256']) >= {'validation_predictions.npz','fitted_models.joblib','selection_lock.json'}
    with np.load(out/'validation_predictions.npz') as pred:
        assert np.array_equal(pred['row_index'],splits['validation'])
        assert not np.intersect1d(pred['row_index'],splits['test']).size
    registry=dev_v4.load_locked_models(out,expected_manifest_sha256=dev_v4.sha256_file(out/'manifest.json'))
    assert registry['aliases']['A2']=='A1'
    with pytest.raises(ValueError): dev_v4.load_locked_models(out,expected_manifest_sha256='0'*64)
    with pytest.raises(FileExistsError): dev_v4.run(data,archive,manifest,out,auth)


def test_protocol_grids_exact_and_reject_changes():
    import copy
    config=json.loads((dev_v4.SUPPORT/'protocol_v4.json').read_text())
    dev_v4.validate_config(config)
    for mutate in ('value','order','final'):
        bad=copy.deepcopy(config)
        if mutate=='value': bad['grid_values']['B1']['C'][0]=2
        if mutate=='order': bad['grid_parameter_order']['B3'].reverse()
        if mutate=='final': bad['final_tie'].reverse()
        with pytest.raises(ValueError): dev_v4.validate_config(bad)
    exported=json.loads((dev_v4.SUPPORT/'ordered_tuning_grids.json').read_text())
    assert exported == [{'id':f'{family}-{i:02d}','parameters':params} for family in ('B1','B2','B3') for i,params in enumerate(configurations(family,config['grid_parameter_order'][family]))]


def test_threshold_convention_ties_and_zero_denominators():
    from diabetes_research.core import F2_GRID, f2_threshold_curve, optimal_f2_threshold, metrics_at_threshold
    assert np.array_equal(F2_GRID,np.linspace(.01,.99,199))
    y=np.array([0,1]); p=np.array([.2,.8])
    assert optimal_f2_threshold(y,p)==F2_GRID[np.argmax(f2_threshold_curve(y,p))]
    assert optimal_f2_threshold(y,p)==F2_GRID[39]  # first grid point strictly above .2
    metrics=metrics_at_threshold(y,np.array([.5,.4]),.5)
    assert (metrics['tp'],metrics['tn'],metrics['fp'],metrics['fn'])==(0,0,1,1)
    metrics=metrics_at_threshold(y,np.array([0.,0.]),.5)
    assert metrics['precision']==metrics['recall']==metrics['f1']==metrics['f2']==0
    with pytest.raises(ValueError): f2_threshold_curve([1,1],[.2,.8])
