import copy, json, sys, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from manual_governance import validate
from test_manual_governance import ManualGovernanceTests
import production_entry

class RiskAcceptanceTests(ManualGovernanceTests):
 def setUp(self):
  super().setUp()
  c=self.a['capacity']; c.update(decision_mode='ACCEPTED_RESIDUAL_RISK',risk_acceptance_approved=True,authenticated_decision_reference='signed decision',uncertainty_and_assumptions='unbounded variability',provider_restrictions='private offline session',failure_handling='preserve and review',monitoring_and_stop_rules='stop on provider limits')
  for k in ('residual_uncertainty_acknowledged','upper_bounds_and_reserve_unproven','provider_restrictions_acknowledged','failure_evidence_preserved','private_execution_required','exclusive_operator_control_required','no_automatic_retry'):c[k]=True
  for k in ('time_seconds','memory_bytes','storage_bytes','output_bytes'):c[k]['upper_estimate']=None
 def test_risk_gates(self):
  self.assertTrue(validate(self.subject,self.a,self.r))
  for key in ('risk_acceptance_approved','residual_uncertainty_acknowledged','upper_bounds_and_reserve_unproven','provider_restrictions_acknowledged','failure_evidence_preserved','private_execution_required','exclusive_operator_control_required','no_automatic_retry'):
   a=copy.deepcopy(self.a);a['capacity'][key]=False
   with self.assertRaises(PermissionError):validate(self.subject,a,self.r)
  for key in ('status','subject_sha256'):
   a=copy.deepcopy(self.a);a[key]='wrong'
   with self.assertRaises(PermissionError):validate(self.subject,a,self.r)
  r=copy.deepcopy(self.r);r['state']='PENDING'
  with self.assertRaises(PermissionError):validate(self.subject,self.a,r)
 def test_entry_evidence_and_failure(self):
  import hashlib
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);qa=root/'qa';cap=root/'cap';qa.write_text('qa');cap.write_text('cap')
   self.a['qa_evidence_sha256']=hashlib.sha256(qa.read_bytes()).hexdigest();self.a['capacity_evidence_sha256']=hashlib.sha256(cap.read_bytes()).hexdigest()
   auth=root/'authorization';auth.write_text(json.dumps(self.a));reg=root/'register';reg.write_text(json.dumps(self.r));cfg=root/'config';cfg.write_text(json.dumps(dict(register_evidence=str(reg),qa_evidence=str(qa),capacity_evidence=str(cap))))
   with patch.object(production_entry,'subject_only',return_value=(self.subject,{})),patch.object(production_entry,'input_path',side_effect=lambda x:Path(x)),patch.object(production_entry,'authorized_load',side_effect=RuntimeError('failure')) as load:
    cap.write_text('tampered')
    with self.assertRaises(PermissionError):production_entry.run(cfg,'AUTHORIZED_FINAL',root/'bad',auth)
    load.assert_not_called();cap.write_text('cap')
    with self.assertRaisesRegex(RuntimeError,'failure'):production_entry.run(cfg,'AUTHORIZED_FINAL',root/'attempt',auth)
    self.assertEqual(load.call_count,1)
    self.assertEqual(json.loads((root/'attempt/external_register_update_required.json').read_text())['status'],'FAILURE_REVIEW_REQUIRED')
    self.assertTrue((root/'attempt/failure.txt').is_file())
