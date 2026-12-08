import copy,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from manual_governance import validate,digest
from production_loader import authorized_load
class ManualGovernanceTests(unittest.TestCase):
 def setUp(self):
  self.subject={'notebook_version':'v1','run_identity':'run-1'}
  capacity={'provider_evidence_reference':'reviewed'}
  for k in ('time_seconds','memory_bytes','storage_bytes','output_bytes'):capacity[k]={'verified_limit':100,'upper_estimate':80}
  self.a=dict(schema='A5_V4_MANUAL_AUTHORIZATION_6',status='APPROVED',subject=self.subject,subject_sha256=digest(self.subject),governance_amendment_accepted=True,scientific_protocol_accepted=True,qa_accepted=True,capacity_accepted=True,smoke_waiver_accepted=True,provenance_exceptions_accepted=True,reviewer='reviewer',operator='operator',reference='ref',custody='private',access_restrictions='restricted',qa_evidence_sha256='a'*64,capacity_evidence_sha256='b'*64,approved_at_utc='2026-01-01T00:00:00Z',capacity=capacity)
  self.r=dict(schema='A5_V4_MANUAL_REGISTER_ENTRY_6',state='TEST_STARTED',subject_sha256=digest(self.subject),reviewer='reviewer',operator='operator',approval_reference='ref',notebook_version='v1',run_identity='run-1',attempt_id='attempt-1',reservation_reference='reservation',external_register_reference='register',output_custody='private',reserved_at_utc='2026-01-01T00:00:00Z',test_started_at_utc='2026-01-01T00:01:00Z',single_operator_confirmed=True,no_concurrent_attempt_confirmed=True,test_completed=False,failure_classification=None,prior_attempts=[])
 def test_valid_record_is_structurally_valid_only(self):self.assertTrue(validate(self.subject,self.a,self.r))
 def test_rejects_bad_decisions_and_capacity(self):
  for key in ('governance_amendment_accepted','qa_accepted','smoke_waiver_accepted','capacity_accepted'):
   a=copy.deepcopy(self.a);a[key]=False
   with self.assertRaises(PermissionError):validate(self.subject,a,self.r)
  a=copy.deepcopy(self.a);a['capacity']['time_seconds']['upper_estimate']=81
  with self.assertRaises(PermissionError):validate(self.subject,a,self.r)
 def test_rejects_unapproved_retry_and_identity_mismatch(self):
  r=copy.deepcopy(self.r);r['prior_attempts']=[{'attempt_id':'old','failure_classification':'INFRASTRUCTURE_ONLY','reviewer_retry_authorized':False}]
  with self.assertRaises(PermissionError):validate(self.subject,self.a,r)
  r=copy.deepcopy(self.r);r['run_identity']='other'
  with self.assertRaises(PermissionError):validate(self.subject,self.a,r)
 def test_denial_precedes_model_access(self):
  with self.assertRaises(PermissionError):authorized_load({'dev':'DO_NOT_OPEN'},self.subject,{'status':'PENDING'},None)
if __name__=='__main__':unittest.main()
