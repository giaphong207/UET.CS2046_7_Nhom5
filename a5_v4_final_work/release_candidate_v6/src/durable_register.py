"""DynamoDB transaction backend; table and IAM controls must be provisioned independently.

AWS credentials and network must be provided in the execution environment. The table
partition key is `pk` (String). DynamoDB conditional writes prevent concurrent claims.
A restricted operator role may reserve/start/complete; retry authorization must be
written by a separately authorized reviewer service/role. This module does not verify
human identity by string fields and is not a substitute for IAM/security review.
"""
import datetime,hashlib,json,uuid

def canonical(subject):return hashlib.sha256(json.dumps(subject,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def s(v):return {'S':v}
class DynamoRegister:
 def __init__(self,client,table,namespace):
  if not table or not namespace:raise ValueError('durable register configuration missing')
  self.client=client;self.table=table;self.namespace=namespace
 def _key(self,subject):return self.namespace+'#'+canonical(subject)
 def _transact(self,subject,attempt,operation,condition,values,extra):
  if not attempt or not isinstance(attempt,str):raise ValueError('invalid attempt')
  key=self._key(subject);eid=uuid.uuid4().hex;stamp=datetime.datetime.now(datetime.timezone.utc).isoformat();event={'pk':s(key+'#event#'+eid),'subject_sha256':s(canonical(subject)),'attempt_id':s(attempt),'operation':s(operation),'at_utc':s(stamp),'details_json':s(json.dumps(extra,sort_keys=True))}
  expr='SET #state = :next, attempt_id = :attempt, subject_sha256 = :subject, updated_at = :updated'
  vals={':next':s(operation),':attempt':s(attempt),':subject':s(canonical(subject)),':updated':s(stamp),**values}
  self.client.transact_write_items(TransactItems=[{'Update':{'TableName':self.table,'Key':{'pk':s(key)},'UpdateExpression':expr,'ConditionExpression':condition,'ExpressionAttributeNames':{'#state':'state'},'ExpressionAttributeValues':vals}},{'Put':{'TableName':self.table,'Item':event,'ConditionExpression':'attribute_not_exists(pk)'}}])
  return {'status':operation,'subject_sha256':canonical(subject),'attempt_id':attempt,'event_id':eid}
 def start(self,subject,attempt):
  return self._transact(subject,attempt,'TEST_STARTED_DURABLY_RESERVED','attribute_not_exists(pk)',{}, {})
 def assert_started(self,subject,attempt):
  response=self.client.get_item(TableName=self.table,Key={'pk':s(self._key(subject))},ConsistentRead=True)
  item=response.get('Item',{})
  if item.get('state',{}).get('S')!='TEST_STARTED_DURABLY_RESERVED' or item.get('attempt_id',{}).get('S')!=attempt or item.get('subject_sha256',{}).get('S')!=canonical(subject):raise PermissionError('durable reservation not found or mismatch')
  return True
 def complete(self,subject,attempt,inventory_sha256,verifier_sha256):
  if not inventory_sha256 or not verifier_sha256:raise ValueError('missing completion evidence')
  return self._transact(subject,attempt,'TEST_COMPLETED','#state = :started AND attempt_id = :attempt',{':started':s('TEST_STARTED_DURABLY_RESERVED')},{'inventory_sha256':inventory_sha256,'verifier_sha256':verifier_sha256})
 def fail(self,subject,attempt,evidence_ref,metric_generated_or_viewed):
  if not evidence_ref or not isinstance(metric_generated_or_viewed,bool):raise ValueError('missing failure evidence')
  return self._transact(subject,attempt,'FAILURE_METRICS_EXPOSED' if metric_generated_or_viewed else 'INFRA_FAILURE_REVIEW_REQUIRED','#state = :started AND attempt_id = :attempt',{':started':s('TEST_STARTED_DURABLY_RESERVED')},{'evidence_ref':evidence_ref,'metric_generated_or_viewed':metric_generated_or_viewed})
 def authorize_retry(self,subject,failed_attempt,reviewer_record,reviewer_public_key):
  # Must be invoked only through a separately authenticated reviewer principal/service.
  from approval_crypto import verify_retry_approval
  reviewer_decision_sha256=verify_retry_approval(subject,failed_attempt,reviewer_record,reviewer_public_key)
  return self._transact(subject,failed_attempt,'RETRY_AUTHORIZED','#state = :failed AND attempt_id = :attempt',{':failed':s('INFRA_FAILURE_REVIEW_REQUIRED')},{'reviewer_decision_sha256':reviewer_decision_sha256})
 def start_retry(self,subject,new_attempt,failed_attempt):
  if new_attempt==failed_attempt:raise ValueError('new attempt identity required')
  return self._transact(subject,new_attempt,'TEST_STARTED_DURABLY_RESERVED','#state = :authorized AND attempt_id = :previous',{':authorized':s('RETRY_AUTHORIZED'),':previous':s(failed_attempt)},{'failed_attempt':failed_attempt})
