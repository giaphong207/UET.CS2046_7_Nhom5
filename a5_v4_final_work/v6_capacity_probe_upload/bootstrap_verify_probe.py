#!/usr/bin/env python3
"""Synthetic-only v6 bootstrap + independent recomputation resource probe.
Never reads datasets, splits, models or real labels. Not an upper bound.
Run from frozen source/environment; defaults to 38,052 synthetic rows/1,000 draws.
"""
import argparse, hashlib, json, os, pathlib, resource, sys, tempfile, time

p=argparse.ArgumentParser()
p.add_argument('--source-dir',required=True,help='verified extracted v6 src directory')
p.add_argument('--report',required=True,help='new JSON output path on working filesystem')
p.add_argument('--self-test',action='store_true',help='tiny wiring check, not capacity evidence')
a=p.parse_args(); source=pathlib.Path(a.source_dir).resolve(); report=pathlib.Path(a.report)
expected={'bootstrap_candidate.py':'','verify_production.py':''}
manifest_bytes=(source.parent/'source_manifest.json').read_bytes()
if hashlib.sha256(manifest_bytes).hexdigest()!='98492f9dadb2312e1f0b4fa382c2e4a1270e526463548843cac24b37e140a9c1':raise ValueError('source manifest hash mismatch')
manifest=json.loads(manifest_bytes)
for name in expected:
 expected[name]=manifest['files']['src/'+name]
 if hashlib.sha256((source/name).read_bytes()).hexdigest()!=expected[name]:raise ValueError('source hash mismatch '+name)
if report.exists():raise FileExistsError(report)
sys.path.insert(0,str(source))
import numpy as np
from bootstrap_candidate import paired_bootstrap
from verify_production import AP,F2,f2
from sklearn.metrics import average_precision_score
rows,attempts=(200,3) if a.self_test else (38052,1000)
rng=np.random.default_rng(2031); ids=np.arange(rows);y=(rng.random(rows)<.14).astype(int)
if len(np.unique(y))!=2:raise ValueError('synthetic labels single class')
probs={k:rng.random(rows) for k in ('B1','B2','B3','A1','REDUCED')};probs['A2']=probs['A1'];probs['FINAL']=probs['B3']
t={'A1':.5,'A2':.45545454545454545,'B3':.11393939393939392,'FINAL':.11393939393939392,'REDUCED':.4307070707070707}
def snap():
 def read(n):
  try:return pathlib.Path(n).read_text().strip()
  except OSError:return None
 st=os.statvfs(str(report.parent));return {'ru_maxrss_platform_units':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'cgroup_current_bytes':read('/sys/fs/cgroup/memory.current'),'cgroup_peak_bytes':read('/sys/fs/cgroup/memory.peak'),'cgroup_max_bytes':read('/sys/fs/cgroup/memory.max'),'filesystem_free_bytes':st.f_bavail*st.f_frsize}
start=time.perf_counter();before=snap();t0=time.perf_counter();results,draws,valid=paired_bootstrap(y,probs,ids,t,attempts=attempts,seed=42);bootstrap=time.perf_counter()-t0;post_bootstrap=snap()
with tempfile.TemporaryDirectory(dir=report.parent,prefix='v6_capacity_synthetic_') as temp:
 file=pathlib.Path(temp)/'synthetic_draws.npz';t0=time.perf_counter();np.savez_compressed(file,row_index=ids,indices=draws,valid=valid);write_seconds=time.perf_counter()-t0;draws_bytes=file.stat().st_size
 t0=time.perf_counter()
 with np.load(file,allow_pickle=False) as z:
  read_draws=z['indices'].copy();read_valid=z['valid'].copy();assert np.array_equal(z['row_index'],ids)
 expected_draws=np.random.default_rng(42).integers(0,rows,size=(attempts,rows),dtype=np.int64)
 assert np.array_equal(read_draws,expected_draws)
 mask=np.array([len(np.unique(y[d]))==2 for d in read_draws]);assert np.array_equal(read_valid,mask)
 for result,spec in zip(results,AP+F2):
  name,left,right=spec[:3]; ta,tb=spec[3:] if len(spec)==5 else (None,None)
  def delta(ix):
   yy=y[ix]
   if ta is None:return float(average_precision_score(yy,probs[left][ix])-average_precision_score(yy,probs[right][ix]))
   return f2(yy,probs[left][ix],ta)-f2(yy,probs[right][ix],tb)
  point=delta(np.arange(rows));lo,hi=np.percentile([delta(ix) for ix in read_draws[mask]],[2.5,97.5],method='linear')
  assert result['comparison']==name and all(np.isclose(result[k],v,atol=1e-12,rtol=0) for k,v in [('point',point),('ci_low',lo),('ci_high',hi)])
 verify_seconds=time.perf_counter()-t0;during_verification=snap()
result={'scope':'SYNTHETIC_ONLY','kind':'WIRING_SELF_TEST' if a.self_test else 'FULL_SIZE_COMPONENT_MEASUREMENT','rows':rows,'attempts':attempts,'synthetic_generation_seed':2031,'bootstrap_seed':42,'bootstrap_seconds':bootstrap,'draws_npz_write_seconds':write_seconds,'draws_npz_compressed_bytes':draws_bytes,'verification_recomputation_and_npz_read_seconds':verify_seconds,'raw_draw_matrix_bytes':draws.nbytes,'elapsed_seconds':time.perf_counter()-start,'before':before,'after_bootstrap':post_bootstrap,'during_verification':during_verification,'source_member_hashes':expected,'limitations':'One synthetic observation; no model, model loading, inference, SHAP, LIME, complete output verification, plotting, or custody export. No full-workflow bound, provider limit or acceptance.'}
report.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
