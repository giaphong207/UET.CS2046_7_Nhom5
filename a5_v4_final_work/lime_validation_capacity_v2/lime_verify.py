"""Independent output verification, no model deserialization or labels."""
import argparse,hashlib,json,pathlib,zipfile
import numpy as np
from lime_gate import approval_check,filehash
SPLIT='26f95eee418ae5510ce7e2f27369f02cf3385104dadb0b327715ef924c11bae3'
def check(cond,msg):
 if not cond:raise ValueError(msg)
def verify_content(root):
 root=pathlib.Path(root);p,a=approval_check(root/'lime_protocol.json',root/'lime_approval.json',['B3','A3-10'])
 check(filehash(root/'canonical_split.npz')==SPLIT,'split mismatch')
 with np.load(root/'canonical_split.npz',allow_pickle=False) as z:
  train=z['train'];val=z['validation'];test=z['test'];check(not np.intersect1d(train,val).size and not np.intersect1d(train,test).size and not np.intersect1d(val,test).size,'overlapping splits');ids=np.sort(np.random.default_rng(42).choice(np.sort(val),8,replace=False)).tolist()
 for model in p['models']:
  m=json.loads((root/model/'results.json').read_text());check(m['model']==model and m['row_ids']==ids and m['training_count']==len(train) and len(m['cases'])==8,'model/sample mismatch')
  check(m['identity']['archive_sha256']=='a336e8c2760ab46b4beeae38b3a3beeb326190fa8aa42f02035b0e6202bc596d' and m['identity']['registry_sha256']=='d6a3bcb5fad6b67cb57414aa37f4a290018fd3084359721bc044d1ba61bbe2eb','registry mismatch')
  check(len(m['feature_names'])==(21 if model=='B3' else 10) and m['num_samples']==5000 and m['peak_rss_bytes']>0,'settings mismatch')
  check([c['row_id'] for c in m['cases']]==ids,'case IDs mismatch')
  for c in m['cases']:
   check(c['initialization_seconds']>=0 and c['explanation_seconds']>0 and c['prediction_rows']==5000 and c['prediction_calls']>0 and np.isclose(c['prediction_rows_per_second'],c['prediction_rows']/c['explanation_seconds']),'timing/prediction count')
   check((c['weighted_r2'] is None and c['fidelity_status']=='NONFINITE') or (c['fidelity_status']=='FINITE' and np.isfinite(c['weighted_r2'])),'fidelity')
 check((root/'environment').is_dir() and (root/'evidence').is_dir() and (root/'source.zip').is_file(),'missing execution evidence')
 return {'status':'CONTENT_VERIFIED','models':p['models'],'cases_per_model':8}
def inventory(root):
 root=pathlib.Path(root);paths=list(root.rglob('*'));check(not any(p.is_symlink() for p in paths),'symlink forbidden')
 return {p.relative_to(root).as_posix():filehash(p) for p in sorted(paths) if p.is_file() and p.relative_to(root).as_posix() not in ('SHA256SUMS','COMPLETE.json')}
def main():
 a=argparse.ArgumentParser();a.add_argument('output');a.add_argument('--finalize',action='store_true');a.add_argument('--source-sha256',required=True);a=a.parse_args();root=pathlib.Path(a.output)
 check(filehash(root/'source.zip')==a.source_sha256,'untrusted source')
 with zipfile.ZipFile(root/'source.zip') as z:
  names=z.namelist();check(len(names)==len(set(names)),'duplicate source files')
  raw=z.read('source_manifest.json');m=json.loads(raw);approval=json.loads((root/'lime_approval.json').read_text())
  check(hashlib.sha256(raw).hexdigest()==approval.get('implementation_manifest_sha256'),'approval/source mismatch')
  check(set(names)==set(m['files'])|{'source_manifest.json'} and all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in m['files'].items()),'source contents mismatch')
 result=verify_content(root)
 if a.finalize:
  for n in ['SHA256SUMS','COMPLETE.json']:check(not (root/n).exists(),'completion exists')
  inv=inventory(root);(root/'SHA256SUMS').write_text(''.join(h+'  '+n+'\n' for n,h in inv.items()));(root/'COMPLETE.json').write_text(json.dumps({'status':'COMPLETE','inventory_sha256':filehash(root/'SHA256SUMS'),'verification':result},indent=2)+'\n')
 c=json.loads((root/'COMPLETE.json').read_text());check(c['status']=='COMPLETE' and c['inventory_sha256']==filehash(root/'SHA256SUMS'),'completion mismatch')
 entries={}
 for line in (root/'SHA256SUMS').read_text().splitlines():
  h,n=line.split('  ',1);check(n not in entries,'duplicate inventory');entries[n]=h
 check(entries==inventory(root),'inventory mismatch');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
