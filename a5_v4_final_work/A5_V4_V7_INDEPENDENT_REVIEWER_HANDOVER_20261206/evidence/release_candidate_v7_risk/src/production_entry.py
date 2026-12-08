"""FINAL CLI: subject-only or signed, remotely reserved authorized execution.

No mode is invoked by import. Deployment must authenticate reviewer public-key
ownership and secure DynamoDB with a separately reviewed AWS policy.
"""
import argparse,datetime,hashlib,json,pathlib,resource,shutil,time,uuid,zipfile
from production_loader import subject_only,authorized_load,input_path
from manual_governance import validate
from production_output import output
from verify_production import verify
from output_contract import sha,write_json

def run(config_path,mode,work,approval_path=None):
 started=time.perf_counter();work=pathlib.Path(work);work.mkdir(parents=True,exist_ok=False);cfg=json.loads(pathlib.Path(config_path).read_text())
 subject,ctx=subject_only(cfg,work)
 write_json(work/'subject.json',subject)
 if mode=='SUBJECT_ONLY':return {'status':'SUBJECT_ONLY','subject':subject}
 if mode!='AUTHORIZED_FINAL':raise ValueError('invalid mode')
 # Records must have been reviewed and reserved in the external register.
 approval_path=input_path(approval_path);approval=json.loads(approval_path.read_text())
 register_path=input_path(cfg['register_evidence']);reservation=json.loads(register_path.read_text())
 validate(subject,approval,reservation)
 for field in ('qa_evidence','capacity_evidence'):
  if sha(input_path(cfg[field]))!=approval[field+'_sha256']:raise PermissionError('reviewed evidence digest mismatch: '+field)
 write_json(work/'attempt_reservation.json',reservation)
 write_json(work/'capacity_decision.json',{'decision_mode':approval['capacity'].get('decision_mode','RESERVE_GUARANTEED'),'authorization_reference':approval['reference'],'capacity_evidence_sha256':approval['capacity_evidence_sha256']})
 try:
  loaded=time.perf_counter();payload=authorized_load(ctx,subject,approval,reservation);load_seconds=time.perf_counter()-loaded
  out=output(payload,subject,approval,work/'final_output')
  # Expected identities are independently taken from the canonical split and lock.
  import numpy as np
  with np.load(ctx['split'],allow_pickle=False) as z:expected_ids=z['test'].copy();expected_train=z['train'].copy()
  expected_thresholds={**ctx['selection']['thresholds'],'A1':.5};expected_thresholds['FINAL']=expected_thresholds['B3'];expected_thresholds['REDUCED']=expected_thresholds['A3-10']
  verify_started=time.perf_counter();result=verify(out,subject,approval,expected_ids,expected_train,expected_thresholds);verification_seconds=time.perf_counter()-verify_started;write_json(work/'independent_verification.json',result)
  completion={'status':'COMPLETE','inventory_sha256':sha(out/'SHA256SUMS'),'verification_sha256':sha(work/'independent_verification.json')}
  export_started=time.perf_counter();export=work/'final_custody_export.zip'
  with zipfile.ZipFile(export,'x',zipfile.ZIP_DEFLATED) as z:
   for p in sorted(out.rglob('*')):
    if p.is_symlink():raise ValueError('symlink forbidden')
    if p.is_file():z.write(p,p.relative_to(out).as_posix())
   z.writestr('COMPLETE.json',json.dumps(completion,indent=2,sort_keys=True)+'\n')
  with zipfile.ZipFile(export) as z:
   if z.testzip() is not None or len(z.namelist())!=len(set(z.namelist())):raise ValueError('invalid custody export')
  export_digest=sha(export);(work/'final_custody_export.zip.sha256').write_text(export_digest+'  '+export.name+'\n')
  def read_resource(path):
   try:return pathlib.Path(path).read_text().strip()
   except OSError:return None
  disk=shutil.disk_usage(work);write_json(work/'resource_observations.json',{'total_seconds_before_register_completion':time.perf_counter()-started,'model_load_inference_seconds':load_seconds,'load_timings':payload['load_timings'],'verification_seconds':verification_seconds,'export_seconds':time.perf_counter()-export_started,'peak_rss_platform_units':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'cgroup_memory_current':read_resource('/sys/fs/cgroup/memory.current'),'cgroup_memory_peak':read_resource('/sys/fs/cgroup/memory.peak'),'cgroup_memory_max':read_resource('/sys/fs/cgroup/memory.max'),'storage_free_bytes':disk.free,'output_bytes':sum(p.stat().st_size for p in out.rglob('*') if p.is_file()),'export_bytes':export.stat().st_size,'environment_preparation':'measured by notebook separately','provider_limits':'UNKNOWN'})
  write_json(work/'external_register_update_required.json',{'status':'TEST_COMPLETED_LOCAL_EVIDENCE_ONLY','attempt_id':reservation['attempt_id'],'inventory_sha256':result['inventory_sha256'],'export_sha256':export_digest,'instruction':'Reviewer must update the external register and confirm custody.'})
  write_json(out/'COMPLETE.json',completion)
  return {'status':'COMPLETE','export_sha256':export_digest,'subject':subject}
 except BaseException as e:
  # Local evidence is not an external register update or retry authorization.
  write_json(work/'external_register_update_required.json',{'status':'FAILURE_REVIEW_REQUIRED','attempt_id':reservation['attempt_id'],'failure_classification':'UNDETERMINED','instruction':'Independent reviewer must classify and record before any additional attempt.'})
  (work/'failure.txt').write_text(type(e).__name__+': '+str(e)+'\n')
  raise
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=('SUBJECT_ONLY','AUTHORIZED_FINAL'));p.add_argument('--config',required=True);p.add_argument('--work',required=True);p.add_argument('--approval');a=p.parse_args();print(json.dumps(run(a.config,a.mode,a.work,a.approval),indent=2))
