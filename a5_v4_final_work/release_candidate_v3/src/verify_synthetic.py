"""Independent inspection of synthetic rehearsal output; no model or input access."""
import csv,hashlib,json,math,pathlib
import numpy as np

def verify(root):
 root=pathlib.Path(root);paths=list(root.rglob('*'))
 if any(p.is_symlink() for p in paths):raise ValueError('symlink')
 entries={}
 for line in (root/'SHA256SUMS').read_text().splitlines():
  h,n=line.split('  ',1)
  if n in entries or pathlib.PurePosixPath(n).is_absolute() or '..' in pathlib.PurePosixPath(n).parts:raise ValueError('invalid inventory')
  entries[n]=h
 actual={p.relative_to(root).as_posix() for p in paths if p.is_file() and p.name!='SHA256SUMS'}
 if set(entries)!=actual or any(hashlib.sha256((root/n).read_bytes()).hexdigest()!=h for n,h in entries.items()):raise ValueError('incomplete or altered output')
 required={'FINAL_shap.npz','REDUCED_shap.npz','synthetic_plot.png','synthetic_contrasts.csv','synthetic_draws.npz','synthetic_results.json','synthetic_resources.json'}
 if set(entries)!=required:raise ValueError('missing or unexpected output')
 report=json.loads((root/'synthetic_results.json').read_text())
 if report.get('scope')!='SYNTHETIC_ONLY':raise ValueError('not synthetic')
 with (root/'synthetic_contrasts.csv').open() as f:rows=list(csv.DictReader(f))
 if len(rows)!=8 or [x['metric'] for x in rows]!=['AP']*5+['F2']*3:raise ValueError('contrast coverage')
 with np.load(root/'synthetic_draws.npz',allow_pickle=False) as z:
  if z['indices'].shape[0]!=1000 or z['valid'].shape!=(1000,):raise ValueError('draw count')
 for alias in ('FINAL','REDUCED'):
  with np.load(root/(alias+'_shap.npz'),allow_pickle=False) as z:
   if not np.all(z['effective_permutations']==4) or not np.all(np.isfinite(z['residuals'])) or np.max(np.abs(z['residuals']),initial=0)>1e-5 or len(z['background_ids'])!=100:raise ValueError('SHAP output mismatch')
  cases=report['results'][alias]['lime']
  if len(cases)>8 or any(c['prediction_rows']!=5000 for c in cases):raise ValueError('LIME output mismatch')
 return {'status':'SYNTHETIC_CONTENT_VERIFIED','inventory_sha256':hashlib.sha256((root/'SHA256SUMS').read_bytes()).hexdigest()}
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('output');args=p.parse_args();print(json.dumps(verify(args.output),indent=2))
