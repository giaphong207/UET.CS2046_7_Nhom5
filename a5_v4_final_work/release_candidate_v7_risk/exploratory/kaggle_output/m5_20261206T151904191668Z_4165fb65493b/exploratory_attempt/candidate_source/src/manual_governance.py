"""Structural validation of externally controlled manual governance records.

No local file can authenticate identities or provide a distributed lock.
"""
import datetime,hashlib,json,math,re

def digest(v):
 return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()

def validate(subject,approval,register):
 def need(condition,message):
  if not condition:raise PermissionError(message)
 def text(obj,key):
  v=obj.get(key);need(isinstance(v,str) and bool(v.strip()) and not any(x in v.upper() for x in ('REPLACE','PENDING','UNKNOWN','SYNTHETIC','FIXTURE')), 'missing '+key);return v
 def utc(value):
  try:return datetime.datetime.fromisoformat(value.replace('Z','+00:00')).utcoffset()==datetime.timedelta(0)
  except (ValueError,TypeError):return False
 need(approval.get('schema')=='A5_V4_MANUAL_AUTHORIZATION_6' and approval.get('status')=='APPROVED','approval required')
 need(approval.get('subject')==subject and approval.get('subject_sha256')==digest(subject),'exact subject mismatch')
 need(approval.get('governance_amendment_accepted') is True and approval.get('scientific_protocol_accepted') is True and approval.get('qa_accepted') is True and approval.get('capacity_accepted') is True and approval.get('smoke_waiver_accepted') is True and approval.get('provenance_exceptions_accepted') is True,'independent decisions required')
 reviewer=text(approval,'reviewer');operator=text(approval,'operator');need(reviewer!=operator,'independent reviewer required')
 for k in ('reference','custody','access_restrictions','qa_evidence_sha256','capacity_evidence_sha256'):text(approval,k)
 for k in ('qa_evidence_sha256','capacity_evidence_sha256'):need(bool(re.fullmatch('[0-9a-f]{64}',approval[k])),'invalid evidence digest')
 need(utc(text(approval,'approved_at_utc')),'invalid approval UTC')
 cap=approval.get('capacity',{});need(isinstance(cap,dict),'verified capacity evidence required');text(cap,'provider_evidence_reference')
 mode=cap.get('decision_mode','RESERVE_GUARANTEED')
 need(mode in ('RESERVE_GUARANTEED','ACCEPTED_RESIDUAL_RISK'),'invalid capacity decision mode')
 if mode=='ACCEPTED_RESIDUAL_RISK':
  need(cap.get('risk_acceptance_approved') is True,'explicit capacity risk acceptance required')
  for key in ('authenticated_decision_reference','uncertainty_and_assumptions','provider_restrictions','failure_handling','monitoring_and_stop_rules'):
   text(cap,key)
  for key in ('residual_uncertainty_acknowledged','upper_bounds_and_reserve_unproven','provider_restrictions_acknowledged','failure_evidence_preserved','private_execution_required','exclusive_operator_control_required','no_automatic_retry'):
   need(cap.get(key) is True,'capacity acknowledgement required: '+key)
 for key in ('time_seconds','memory_bytes','storage_bytes','output_bytes'):
  entry=cap.get(key,{});need(isinstance(entry,dict),'capacity limit required: '+key);limit=entry.get('verified_limit')
  need(isinstance(limit,(int,float)) and not isinstance(limit,bool) and math.isfinite(limit) and limit>0,'verified capacity limit required: '+key)
  if mode=='RESERVE_GUARANTEED':
   estimate=entry.get('upper_estimate')
   need(isinstance(estimate,(int,float)) and not isinstance(estimate,bool) and math.isfinite(estimate) and estimate>0 and estimate<=.8*limit,'capacity reserve failed: '+key)
  else:
   need(entry.get('upper_estimate') is None,'risk acceptance must not claim an upper estimate: '+key)
 need(register.get('schema')=='A5_V4_MANUAL_REGISTER_ENTRY_6' and register.get('state')=='TEST_STARTED','external TEST_STARTED record required')
 need(register.get('subject_sha256')==digest(subject) and register.get('reviewer')==reviewer and register.get('operator')==operator and register.get('approval_reference')==approval['reference'],'register identity mismatch')
 need(register.get('notebook_version')==subject.get('notebook_version') and register.get('run_identity')==subject.get('run_identity'),'run identity mismatch')
 for k in ('attempt_id','reservation_reference','external_register_reference','output_custody'):text(register,k)
 need(utc(text(register,'reserved_at_utc')) and utc(text(register,'test_started_at_utc')),'invalid reservation UTC')
 need(register.get('single_operator_confirmed') is True and register.get('no_concurrent_attempt_confirmed') is True,'manual control attestation required')
 need(datetime.datetime.fromisoformat(register['reserved_at_utc'].replace('Z','+00:00'))<=datetime.datetime.fromisoformat(register['test_started_at_utc'].replace('Z','+00:00')) and datetime.datetime.fromisoformat(approval['approved_at_utc'].replace('Z','+00:00'))<=datetime.datetime.fromisoformat(register['test_started_at_utc'].replace('Z','+00:00')),'invalid event order')
 need(register.get('test_completed') is False and register.get('failure_classification') is None,'invalid attempt state')
 history=register.get('prior_attempts');need(isinstance(history,list),'attempt history required')
 for prior in history:
  need(prior.get('reviewer_retry_authorized') is True and bool(prior.get('retry_reference')) and prior.get('failure_classification')=='INFRASTRUCTURE_ONLY' and prior.get('attempt_id')!=register['attempt_id'],'prior attempt requires independently authorized infrastructure retry')
 return True
