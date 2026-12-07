"""Independently verify M0 evidence and frozen A4 bindings without unpickling."""
import hashlib,json,pathlib,zipfile
from verify_inputs import verify,filehash
ROOT=pathlib.Path(__file__).resolve().parent
INVENTORY_SHA='986ca9c4268fe2ffad4630ab72f62cbed31491ba5f770909207240cd04170557'
def evidence_inventory(root):
 root=pathlib.Path(root); inv=root/'SHA256SUMS'
 if filehash(inv)!=INVENTORY_SHA:raise ValueError('M0 inventory identity mismatch')
 entries={}
 for line in inv.read_text().splitlines():
  h,n=line.split('  ',1);p=pathlib.PurePosixPath(n)
  if p.is_absolute() or '..' in p.parts or n in entries or len(h)!=64:raise ValueError('invalid inventory')
  q=root/n
  if q.is_symlink() or not q.is_file() or filehash(q)!=h:raise ValueError('M0 evidence mismatch: '+n)
  entries[n]=h
 if set(entries)!={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and p.name!='SHA256SUMS'}:raise ValueError('M0 evidence membership mismatch')
 return entries
def close(evidence,zip_path,dev,auth,source,data,split):
 evidence=pathlib.Path(evidence);items=evidence_inventory(evidence); identity=verify(dev,auth,source,data,split)
 with zipfile.ZipFile(zip_path) as z:
  names=z.namelist()
  if len(names)!=len(set(names)) or set(names)!=set(items)|{'SHA256SUMS'}:raise ValueError('M0 archive membership mismatch')
  for n in names:
   if hashlib.sha256(z.read(n)).hexdigest()!=filehash(evidence/n):raise ValueError('archive/evidence mismatch: '+n)
 with zipfile.ZipFile(dev) as z:
  m=json.loads(z.read('manifest.json'));features=json.loads(z.read('feature_sets.json'));lock=json.loads(z.read('selection_lock.json'))
 report=json.loads((evidence/'registry_verification_report.json').read_text());setup=json.loads((evidence/'evidence/setup.json').read_text());replay=json.loads((evidence/'evidence/environment_replay.json').read_text())
 expected={k:identity[k] for k in ('archive_sha256','manifest_sha256','authorization_sha256','dataset_sha256','split_sha256','source_sha256','registry_sha256','selection_lock_sha256')}
 if any(report.get(k)!=v for k,v in expected.items()):raise ValueError('M0 report input binding mismatch')
 if report['status']!='REGISTRY_VERIFICATION_PASSED' or report['registry_deserialized'] is not True or report['held_out_accessed'] is not False or report['fit_calls_allowed'] is not False or report['validation_rows']!=38052:raise ValueError('M0 scope or status mismatch')
 if report['environment']!=m['environment'] or replay['status']!='PASS' or len(report['environment']['packages'])!=48:raise ValueError('M0 environment mismatch')
 if report['features']!=features or report['thresholds']['searched']!=m['thresholds'] or lock['selection']['thresholds']!=m['thresholds']:raise ValueError('M0 feature/threshold mismatch')
 applied=dict(m['thresholds']);applied['A1']=.5
 if report['thresholds']['applied']!=applied or report['thresholds']['reference']!=.5 or m['final_model']!='B3' or m['reduced_model']!='A3-10':raise ValueError('M0 selection mismatch')
 comparison=report['probability_comparisons'];expected_models=set(features)
 if set(comparison)!=expected_models or report['numerical_policy']['atol']!=1e-7 or report['numerical_policy']['rtol']!=0:raise ValueError('M0 comparison contract mismatch')
 for n,c in comparison.items():
  expected_err=2.220446049250313e-16 if n=='B2' else 0.0
  if c!={'exact_equal':n!='B2','max_absolute_error':expected_err,'within_tolerance':True}:raise ValueError('M0 probability mismatch: '+n)
 if setup['run_id']!='m5_20261202T075204646692Z_c354520d92f7':raise ValueError('M0 run mismatch')
 return dict(schema='A5_V4_M0_EVIDENCE_BINDING_1',status='TECHNICAL_VERIFIED_HUMAN_ACCEPTANCE_PENDING',run_id=setup['run_id'],m0_download_zip_sha256=filehash(zip_path),m0_inventory_sha256=INVENTORY_SHA,m0_report_sha256=items['registry_verification_report.json'],m0_inventory_entries=len(items),**expected,numerical_policy_team_acceptance='PENDING',interactive_dev_provenance_acceptance='PENDING',held_out_accessed=False)
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();[p.add_argument('--'+x,required=True) for x in ('evidence','zip','dev','auth','source','data','split')];a=p.parse_args();print(json.dumps(close(a.evidence,a.zip,a.dev,a.auth,a.source,a.data,a.split),indent=2,sort_keys=True))
