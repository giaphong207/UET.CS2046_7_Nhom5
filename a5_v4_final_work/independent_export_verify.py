"""Independent, read-only verification of a completed A5 export directory."""
import argparse,hashlib,json,pathlib

def verify(root):
 root=pathlib.Path(root);inventory=root/'SHA256SUMS';items={}
 for line in inventory.read_text().splitlines():
  digest,name=line.split('  ',1);p=pathlib.PurePosixPath(name)
  if name in items or p.is_absolute() or '..' in p.parts or len(digest)!=64:raise ValueError('invalid inventory entry')
  target=root/name
  if target.is_symlink() or not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest()!=digest:raise ValueError('integrity mismatch: '+name)
  items[name]=digest
 actual={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and p!=inventory}
 if set(items)!=actual:raise ValueError('inventory membership mismatch')
 required={'test_predictions.npz','test_metrics.csv','test_reference_metrics.csv','bootstrap_comparisons.csv','bootstrap_draws.npz','final_model_registry_reference.json','final_manifest.json','xai/sampling.json'}
 for target in ('FINAL','REDUCED'):
  prefix='xai/'+target+'/'
  required.update(prefix+n for n in ('cases.json','adapter_verification.json','shap/shap_values.npz','shap/shap_global_importance.csv','shap/shap_metadata.json','shap/shap_beeswarm.png','shap/shap_beeswarm.pdf','shap/shap_bar.png','shap/shap_bar.pdf','lime/lime_contributions.csv','lime/lime_metadata.json'))
  cases=json.loads((root/prefix/'cases.json').read_text())
  if set(cases)!={'TP','TN','FP','FN'}:raise ValueError('case categories mismatch')
  for category,case in cases.items():
   if case['row_id'] is not None:
    required.update(prefix+n+ext for n in ('shap/shap_waterfall_'+category,'lime/lime_'+category) for ext in ('.png','.pdf'))
 if not required.issubset(items):raise ValueError('missing mandatory artifacts: '+str(sorted(required-set(items))))
 manifest=json.loads((root/'final_manifest.json').read_text())
 if manifest.get('status')!='COMPLETE' or manifest.get('xai',{}).get('status')!='COMPLETED':raise ValueError('XAI manifest incomplete')
 return {'status':'INTEGRITY_AND_COMPLETENESS_PASS','inventory_sha256':hashlib.sha256(inventory.read_bytes()).hexdigest(),'files':len(items),'note':'Integrity and required paths only; independent scientific/authorization review still required.'}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('directory');args=p.parse_args();print(json.dumps(verify(args.directory),indent=2))
