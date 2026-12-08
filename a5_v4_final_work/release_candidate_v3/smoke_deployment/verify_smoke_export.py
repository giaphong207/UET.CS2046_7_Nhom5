"""Read-only verifier for the runbook's synthetic smoke evidence export."""
import argparse,base64,hashlib,json,pathlib,stat,zipfile

def sha(x):return hashlib.sha256(x).hexdigest()
def main():
 p=argparse.ArgumentParser();p.add_argument('archive');p.add_argument('--sidecar');a=p.parse_args();archive=pathlib.Path(a.archive);raw=archive.read_bytes();side=pathlib.Path(a.sidecar or (str(archive)+'.sha256'))
 if sha(raw)!=side.read_text().split()[0]:raise ValueError('archive sidecar mismatch')
 with zipfile.ZipFile(archive) as z:
  infos=z.infolist();names=[i.filename for i in infos]
  if z.testzip() is not None or len(names)!=len(set(names)):raise ValueError('corrupt or duplicate ZIP')
  for i in infos:
   n=i.filename;q=pathlib.PurePosixPath(n)
   if i.is_dir() or q.is_absolute() or '..' in q.parts or '\\' in n or stat.S_IFMT(i.external_attr>>16) not in (0,stat.S_IFREG):raise ValueError('unsafe ZIP')
  inventory={}
  for line in z.read('SHA256SUMS').decode().splitlines():
   h,n=line.split('  ',1)
   if n in inventory:raise ValueError('duplicate inventory')
   inventory[n]=h
  if set(names)!=set(inventory)|{'SHA256SUMS'} or any(sha(z.read(n))!=v for n,v in inventory.items()):raise ValueError('inventory mismatch')
  meta=json.loads(z.read('export_metadata.json'))
  if meta['scope']!='SYNTHETIC_ONLY' or meta['test_returncode']!=0:raise ValueError('smoke not passed')
  log=z.read('synthetic_lime_v2_smoke.log').decode()
  tests=['test_v1_conflict_is_reproduced','test_real_explanation_and_predictive_state','test_exception_restores_all_methods','test_wrong_reference_rejected','test_fit_blocked','test_actual_a4_selector_and_wrapper_are_blocked']
  if any(t not in log for t in tests) or 'Ran 6 tests' not in log or '\nOK\n' not in log or 'skipped=' in log or 'ERROR' in log or 'FAILED' in log:raise ValueError('missing, skipped or failed test')
  source=base64.b64decode(z.read('input/A5_V4_LIME_Capacity_v2_Source.zip.base64.txt'),validate=True)
  if sha(source)!='099fcfc4d3300bebe083a3021572d070a7525eaeca4982564566f81ac1964cb2':raise ValueError('source identity')
  if sha(z.read('synthetic_lime_v2/source_manifest.json'))!='1246a5e9bfee6223b8af49523b2db568422efec4787bea84e7b349f676fb58bd':raise ValueError('manifest identity')
  freeze=z.read('environment/pip-freeze-frozen.txt').decode().lower()
  if any(x not in freeze for x in ('lime==0.2.0.1','scikit-learn==1.9.1','xgboost==3.2.0')):raise ValueError('frozen versions missing')
  if 'evidence/environment_replay.json' not in names:raise ValueError('missing M5 replay evidence')
 print(json.dumps({'status':'SMOKE_EXPORT_STRUCTURALLY_VERIFIED','archive_sha256':sha(raw),'run_id':meta['run_id'],'caveat':'This checks exported files and reported tests; independent provider execution and evidence authenticity remain human review.'},indent=2))
if __name__=='__main__':main()
