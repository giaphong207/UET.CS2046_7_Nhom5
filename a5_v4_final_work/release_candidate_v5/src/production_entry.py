"""FINAL CLI: subject-only or signed, remotely reserved authorized execution.

No mode is invoked by import. Deployment must authenticate reviewer public-key
ownership and secure DynamoDB with a separately reviewed AWS policy.
"""
import argparse,datetime,hashlib,json,pathlib,resource,shutil,time,uuid,zipfile
from production_loader import subject_only,authorized_load,input_path
from approval_crypto import verify_approval
from durable_register import DynamoRegister
from production_output import output
from verify_production import verify
from output_contract import sha,write_json

def run(config_path,mode,work,approval_path=None):
 started=time.perf_counter();work=pathlib.Path(work);work.mkdir(parents=True,exist_ok=False);cfg=json.loads(pathlib.Path(config_path).read_text())
 subject,ctx=subject_only(cfg,work)
 write_json(work/'subject.json',subject)
 if mode=='SUBJECT_ONLY':return {'status':'SUBJECT_ONLY','subject':subject}
 if mode!='AUTHORIZED_FINAL':raise ValueError('invalid mode')
 # Authenticate approval before opening the registry or parsing held-out rows.
 approval_path=input_path(approval_path);approval=json.loads(approval_path.read_text());key=input_path(cfg['reviewer_public_key']);verify_approval(subject,approval,key)
 desc=subject['attempt_register_descriptor']
 if set(desc)!={'table_name','region','account_id','namespace'}:raise ValueError('invalid durable backend descriptor')
 import boto3
 session=boto3.Session(region_name=desc['region']);account=session.client('sts').get_caller_identity()['Account']
 if account!=desc['account_id']:raise PermissionError('AWS account mismatch')
 client=session.client('dynamodb');table=client.describe_table(TableName=desc['table_name'])['Table']
 if table['TableStatus']!='ACTIVE' or table['BillingModeSummary']['BillingMode'] not in ('PAY_PER_REQUEST','PROVISIONED') or table['KeySchema']!=[{'AttributeName':'pk','KeyType':'HASH'}]:raise ValueError('register table not compatible')
 reg=DynamoRegister(client,desc['table_name'],desc['namespace']);attempt=uuid.uuid4().hex;reservation=reg.start(subject,attempt);write_json(work/'attempt_reservation.json',reservation)
 try:
  loaded=time.perf_counter();payload=authorized_load(ctx,subject,approval,reservation,public_key=key,register=reg);load_seconds=time.perf_counter()-loaded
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
  disk=shutil.disk_usage(work);write_json(work/'resource_observations.json',{'total_seconds_before_register_completion':time.perf_counter()-started,'model_load_inference_seconds':load_seconds,'verification_seconds':verification_seconds,'export_seconds':time.perf_counter()-export_started,'peak_rss_platform_units':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'cgroup_memory_current':read_resource('/sys/fs/cgroup/memory.current'),'cgroup_memory_peak':read_resource('/sys/fs/cgroup/memory.peak'),'cgroup_memory_max':read_resource('/sys/fs/cgroup/memory.max'),'storage_free_bytes':disk.free,'output_bytes':sum(p.stat().st_size for p in out.rglob('*') if p.is_file()),'export_bytes':export.stat().st_size,'environment_preparation':'measured by notebook separately','provider_limits':'UNKNOWN'})
  reg.complete(subject,attempt,result['inventory_sha256'],sha(work/'independent_verification.json'))
  write_json(out/'COMPLETE.json',completion)
  return {'status':'COMPLETE','export_sha256':export_digest,'subject':subject}
 except BaseException as e:
  # Conservative: once processing starts, no automatic retry is permitted.
  try:reg.fail(subject,attempt,'local_failure_record_requires_independent_review',True)
  finally:
   (work/'failure.txt').write_text(type(e).__name__+': '+str(e)+'\n')
  raise
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('mode',choices=('SUBJECT_ONLY','AUTHORIZED_FINAL'));p.add_argument('--config',required=True);p.add_argument('--work',required=True);p.add_argument('--approval');a=p.parse_args();print(json.dumps(run(a.config,a.mode,a.work,a.approval),indent=2))
