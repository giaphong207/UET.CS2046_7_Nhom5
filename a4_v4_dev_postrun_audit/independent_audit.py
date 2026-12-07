from pathlib import Path
import io, json, hashlib, zipfile, itertools, sys
import numpy as np, pandas as pd
from sklearn.metrics import average_precision_score,roc_auc_score,accuracy_score,precision_score,recall_score,f1_score,fbeta_score,matthews_corrcoef,balanced_accuracy_score,confusion_matrix
from sklearn.model_selection import StratifiedKFold
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parents[1]; out=Path(__file__).resolve().parent; src=root/'a4_v4_dev_work'; download=Path.home()/'Downloads'; archive=download/'m5_20261130T155758823237Z_abf1b46c8851_A4_V4_DEV.zip'; data=root/'research/lead_modeling/a4_a5/data/diabetes_binary_health_indicators_BRFSS2015.csv'
h=lambda b:hashlib.sha256(b).hexdigest(); ah=lambda a:h(np.asarray(a,dtype='<i8').tobytes())
def js(b):return json.loads(b)
def npz(b):return np.load(io.BytesIO(b),allow_pickle=False)
def csv(b):return pd.read_csv(io.BytesIO(b),float_precision='round_trip')
def save(name,obj):(out/name).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
assert h(archive.read_bytes())=='a336e8c2760ab46b4beeae38b3a3beeb326190fa8aa42f02035b0e6202bc596d'
with zipfile.ZipFile(archive) as z:
 names=z.namelist(); assert len(names)==23==len(set(names)) and all('/' not in n and '\\' not in n for n in names); assert z.testzip() is None
 blobs={n:z.read(n) for n in names}
assert h(blobs['manifest.json'])=='9d38e3564886013479bc2ba6cf5578a564b95af3485ec5325f91ccaf72ab19c4'
m=js(blobs['manifest.json']); inv=js(blobs['artifact_inventory.json']); lock=js(blobs['selection_lock.json']); selection=js(blobs['selection.json']); auth_bytes=(download/'A4_DEV_AUTHORIZATION.json').read_bytes(); auth=js(auth_bytes)
assert set(inv)==set(names)-{'manifest.json','artifact_inventory.json'} and inv==m['artifact_sha256']
assert all(h(blobs[k])==v for k,v in inv.items()) and h(blobs['artifact_inventory.json'])==m['artifact_inventory_sha256'] and h(blobs['selection_lock.json'])==m['selection_lock_sha256']
assert all(inv[k]==v for k,v in lock['artifacts'].items()) and lock['selection']==selection
subject=js((src/'final_review_package/authorization_subject.json').read_bytes())
assert auth['subject']==subject==lock['subject'] and auth['status']=='APPROVED' and auth['decisions_approved'] is True
assert all(auth[k]==m['approval'][k] for k in ('approver','approved_at','reference')) and h(auth_bytes)==m['approval']['authorization_sha256']
assert subject['source']==m['source_identity'] and all(h((src/k).read_bytes())==v for k,v in subject['source']['files'].items())
assert h(json.dumps(subject['source']['files'],sort_keys=True,separators=(',',':')).encode())==subject['source']['sha256']
assert h((src/'v4_support/protocol_v4.json').read_bytes())==subject['protocol_sha256'] and js(blobs['runtime_config.json'])==js((src/'v4_support/protocol_v4.json').read_bytes())
assert h(blobs['requirements-lock.txt'])==subject['environment_lock_sha256']==m['environment']['lock_sha256']; env=js(blobs['environment.json']); assert env==m['environment']
freeze=dict(x.split('==',1) for x in (src/'v4_support/audited-freeze.txt').read_text().splitlines() if '==' in x and not x.startswith(('#','-'))); assert len(freeze)==48 and env['packages']==freeze and env['python']=='3.13.18'
assert h(data.read_bytes())==subject['dataset_sha256']==m['dataset_sha256']; assert h(blobs['split_indices.npz'])==subject['split_sha256'];
split=npz(blobs['split_indices.npz']); canonical=np.load(src/'shared_splits/shared_split_indices.npz',allow_pickle=False); assert all(np.array_equal(split[k],canonical[k]) for k in ('train','validation','test'))
tr,va,te=(split[k] for k in ('train','validation','test')); assert len(np.unique(np.concatenate([tr,va,te])))==253680 and all(len(np.intersect1d(x,y))==0 for x,y in [(tr,va),(tr,te),(va,te)])
labels=pd.read_csv(data,usecols=['Diabetes_binary'])['Diabetes_binary'].to_numpy(dtype=int); yt=labels[tr]; y=labels[va]; del labels
pred=npz(blobs['validation_predictions.npz']); assert set(pred.files)=={'row_index','y_true','B0','B1','B2','B3','A1','A2','A3-21','A3-15','A3-10','A3-5'} and np.array_equal(pred['row_index'],va) and np.array_equal(pred['y_true'],y); assert np.array_equal(pred['A1'],pred['A2'])
folds=npz(blobs['cv_fold_indices.npz']); generated=list(StratifiedKFold(n_splits=3,shuffle=True,random_state=42).split(np.zeros(len(tr)),yt)); fold_summary=[]
for i,(t,v) in enumerate(generated):
 a,b=folds[f'fold_{i}_train'],folds[f'fold_{i}_validation']; assert np.array_equal(a,tr[t]) and np.array_equal(b,tr[v]); assert not np.intersect1d(a,b).size and len(a)+len(b)==len(tr); assert ah(a)==m['cv_fold_indices_sha256'][f'fold_{i}_train'] and ah(b)==m['cv_fold_indices_sha256'][f'fold_{i}_validation']; fold_summary.append({'fold':i,'train_count':len(a),'validation_count':len(b),'train_sha256':ah(a),'validation_sha256':ah(b)})
assert np.array_equal(np.sort(np.concatenate([folds[f'fold_{i}_validation'] for i in range(3)])),np.sort(tr))
config=js(blobs['runtime_config.json']); table=csv(blobs['cv_results.csv']); expected=[]
for fam in ('B1','B2','B3'):
 keys=config['grid_parameter_order'][fam]
 for i,vals in enumerate(itertools.product(*(config['grid_values'][fam][k] for k in keys))):expected.append((fam,f'{fam}-{i:02d}',dict(zip(keys,vals))))
assert len(table)==len(expected)==32
for row,(fam,cid,params) in zip(table.to_dict('records'),expected):
 assert row['model']==fam and row['configuration_id']==cid and js(row['parameters'])==params and abs(row['mean_cv_ap']-np.mean([row[f'fold_{i}_ap'] for i in range(3)]))<2e-16 and all(row[f'fold_{i}_fit_seconds']>0 for i in range(3))
for fam in ('B1','B2','B3'):
 t=table[table.model==fam]; winner=t.iloc[np.argmax(t.mean_cv_ap.to_numpy())]; assert winner.configuration_id==selection['selected_configs'][fam]['configuration_id'] and js(winner.parameters)==selection['selected_configs'][fam]['params']
rank=js(blobs['feature_rankings.json']); frecs=js(blobs['feature_selection_folds.json'])['records']; fsets=js(blobs['feature_sets.json']); columns=js(blobs['dataset_audit.json'])['columns']; feature_out=[]
def check_record(key,rec,fit_hash,fold=None):
 k=int(key.split('-')[1]); names=rec['input_feature_names']; scores=np.array(rec['ranking_scores']); order=np.argsort(-scores,kind='stable'); support=np.zeros(len(names),bool);support[order[:k]]=True; selected=[n for n,b in zip(names,support) if b]; ranked=[names[i] for i in order]; assert names==columns and np.isfinite(scores).all() and (scores>=0).all() and rec['ranked_feature_names']==ranked and rec['support']==support.tolist() and rec['selected_feature_names']==selected and rec['actual_feature_count']==k and rec['requested_k']==k and rec['fit_source_indices_sha256']==fit_hash
 feature_out.append({'model':key,'fold':fold,'fit_source_indices_sha256':fit_hash,'ranked_feature_names':ranked,'selected_feature_names_in_original_column_order':selected,'ranking_scores':scores.tolist()})
for k,rec in rank.items():check_record(k,rec,ah(tr)); assert rec['selected_feature_names']==fsets[k]
assert len(frecs)==12 and len({(r['model'],r['fold']) for r in frecs})==12
for rec in frecs:
 i=rec['fold']; check_record(rec['model'],rec,ah(folds[f'fold_{i}_train']),i); assert rec['validation_source_indices_sha256']==ah(folds[f'fold_{i}_validation'])
 ratio=(len(yt[generated[i][0]])-sum(yt[generated[i][0]]))/sum(yt[generated[i][0]]); assert abs(rec['ranker_weight_ratio']-ratio)<1e-12 and abs(rec['downstream_weight_ratio']-ratio)<1e-12
metrics=csv(blobs['validation_metrics.csv']).set_index('model'); refs=csv(blobs['validation_reference_metrics.csv']).set_index('model'); curves=js(blobs['threshold_search.json']); grid=np.linspace(.01,.99,199); results=[]; threshold_out={}
for name in metrics.index:
 p=pred[name]; assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all(); curve=[]
 for threshold in grid:
  positive=p>=threshold; tp=int(np.sum(positive & (y==1))); fp=int(np.sum(positive & (y==0))); fn=int(np.sum(~positive & (y==1))); curve.append(5*tp/(5*tp+4*fn+fp) if 5*tp+4*fn+fp else 0.)
 curve=np.array(curve); stored=curves[name]; assert np.array_equal(np.array(stored['grid']),grid) and np.allclose(curve,stored['f2_values'],rtol=0,atol=2e-15); best=int(np.argmax(curve)); assert stored['winner_grid_index']==best and stored['threshold']==grid[best] and selection['thresholds'][name]==grid[best]
 threshold_out[name]={'winner_grid_index':best,'searched_threshold':float(grid[best]),'maximum_f2':float(curve[best]),'exact_tie_indices':np.flatnonzero(curve==curve[best]).tolist(),'grid':grid.tolist(),'independent_f2':curve.tolist()}
 for mode,df,threshold in [('applied',metrics,.5 if name=='A1' else float(grid[best])),('reference',refs,.5)]:
  pp=(p>=threshold).astype(int); tn,fp,fn,tp=confusion_matrix(y,pp,labels=[0,1]).ravel(); vals=dict(average_precision=average_precision_score(y,p),roc_auc=roc_auc_score(y,p),accuracy=accuracy_score(y,pp),precision=precision_score(y,pp,zero_division=0),recall=recall_score(y,pp,zero_division=0),specificity=tn/(tn+fp),f1=f1_score(y,pp,zero_division=0),f2=fbeta_score(y,pp,beta=2,zero_division=0),f1_macro=f1_score(y,pp,average='macro',zero_division=0),mcc=matthews_corrcoef(y,pp),balanced_accuracy=balanced_accuracy_score(y,pp),threshold=threshold,tn=tn,fp=fp,fn=fn,tp=tp)
  for key,val in vals.items():assert np.isclose(float(df.loc[name,key]),float(val),rtol=0,atol=2e-15),(name,mode,key,df.loc[name,key],val)
  assert np.isclose(selection['validation_ap'][name],vals['average_precision'],rtol=0,atol=2e-15)
  results.append({'model':name,'mode':mode,**vals})
aps={n:float(average_precision_score(y,pred[n])) for n in metrics.index}; order=selection['candidate_order']; final=min(order,key=lambda n:(-aps[n],selection['feature_counts'][n],order.index(n))); eligible=[k for k in (5,10,15) if aps['A2']-aps[f'A3-{k}']<=.01+1e-12]; reduced=f'A3-{min(eligible)}' if eligible else 'A2'; assert final==selection['final_model']==m['final_model'] and reduced==selection['reduced_model']==m['reduced_model'] and selection['final_threshold']==selection['thresholds'][final]
assert all(m[k] is False for k in ('held_out_prediction_performed','held_out_evaluation_performed','test_derived_selection_performed','official_a4_a5_test_complete'))
res=pd.DataFrame(results);res.to_csv(out/'independent_metrics.csv',index=False,float_format='%.17g');save('threshold_verification.json',threshold_out); save('feature_selection_verification.json',{'folds':fold_summary,'records':feature_out,'note':'Recorded fit row hashes, rank scores and supports checked; records are evidence, not independent observation of in-memory fitting.'})
save('artifact_provenance_verification.json',{'status':'PASS for byte-level and recorded-contract checks','archive_sha256':h(archive.read_bytes()),'manifest_sha256':h(blobs['manifest.json']),'members':{n:h(blobs[n]) for n in names},'source_sha256':subject['source']['sha256'],'authorization_sha256':h(auth_bytes),'authorization_subject_exact_match':True,'environment_lock_sha256':subject['environment_lock_sha256'],'python':env['python'],'xgboost':env['packages']['xgboost'],'train_count':len(tr),'validation_count':len(va),'train_index_sha256':ah(tr),'validation_index_sha256':ah(va),'cv_folds':fold_summary,'configuration_count':len(table),'selected':{'FINAL':final,'REDUCED':reduced},'held_out_check':'No saved held-out predictions or metrics observed; this does not independently prove absence outside archive. Test split indices only retained.', 'unavailable':'Execution-mode and same-run provider identity/quota records not present in result archive; no compatible isolated model deserialization performed.'})
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':140,'savefig.dpi':300})
fig,ax=plt.subplots(figsize=(8,5)); labels_order=['B0','B1','B2','B3','A2','A3-21','A3-15','A3-10','A3-5']; ax.barh(labels_order,[aps[n] for n in labels_order],color=['#b7c3ce' if n not in ('B3','A3-10') else ('#116466' if n=='B3' else '#d08c35') for n in labels_order]);ax.invert_yaxis();ax.set_xlabel('Validation average precision');ax.set_xlim(0,.5); ax.set_title('Validation discrimination across A4 DEV candidates',loc='left',weight='bold');
for i,n in enumerate(labels_order):ax.text(aps[n]+.004,i,f'{aps[n]:.4f}',va='center',fontsize=9)
fig.text(.125,.01,'B3 = selected FINAL candidate; A3-10 = selected REDUCED candidate. No uncertainty intervals.',fontsize=8);fig.tight_layout(rect=(0,.04,1,1));fig.savefig(out/'validation_average_precision.png');fig.savefig(out/'validation_average_precision.pdf');plt.close(fig)
fig,ax=plt.subplots(figsize=(8,5));
for n in ('B3','A2','A3-10','A3-5'):ax.plot(grid,threshold_out[n]['independent_f2'],label=n,lw=1.8)
ax.set(xlabel='Validation probability threshold',ylabel='Positive-class F2',title='Validation threshold search');ax.legend(frameon=False);ax.set_ylim(0,.68);fig.text(.125,.01,'Each model uses a different probability scale; curves describe validation, not test performance.',fontsize=8);fig.tight_layout(rect=(0,.04,1,1));fig.savefig(out/'validation_threshold_curves.png');fig.savefig(out/'validation_threshold_curves.pdf');plt.close(fig)
print('PASS archive, 21 inventory entries plus inventory/manifest, authorization subject, source, split, CV, 32 configurations, 16 feature records, 10 x 199 threshold values and 20 metric rows')
print('RESULT',final,reduced,'validation n',len(y),'positive',int(sum(y)))
