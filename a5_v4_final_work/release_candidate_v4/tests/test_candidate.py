import hashlib,io,json,pathlib,sys,tempfile,unittest,zipfile
import numpy as np
R=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'src'))
from bootstrap_candidate import paired_bootstrap
from case_selection import select_cases,lime_fidelity_warning
from scope_and_subject import extract_source,require_subject_approval,runtime_config,verify_dataset_identity,require_durable_attempt_authorization
class ScientificTests(unittest.TestCase):
 def test_eight_contrasts_shared_draws_and_identity(self):
  y=np.array([0,1]*8);ids=np.arange(len(y));p=np.linspace(.05,.95,len(y));q=np.clip(p+.03,0,1);v={'B1':p,'B2':q,'B3':p,'FINAL':p,'A1':q,'A2':q,'REDUCED':p};t={'A1':.5,'A2':.45545454545454545,'B3':.11393939393939392,'FINAL':.11393939393939392,'REDUCED':.4307070707070707}
  result,draws,mask=paired_bootstrap(y,v,ids,t,attempts=1000);result2,d2,m2=paired_bootstrap(y,v,ids,t,attempts=1000)
  self.assertEqual(len(result),8);self.assertEqual([x['metric'] for x in result],['AP']*5+['F2']*3);np.testing.assert_array_equal(draws,d2);np.testing.assert_array_equal(mask,m2);self.assertEqual(result,result2);self.assertEqual(result[4]['point'],0.0);self.assertEqual((result[4]['ci_low'],result[4]['ci_high']),(0.0,0.0));self.assertEqual((result[5]['threshold_a'],result[5]['threshold_b']),(.5,.5));self.assertEqual((result[7]['threshold_a'],result[7]['threshold_b']),(t['REDUCED'],t['A2']));self.assertIn('not_causal',result[7]['interpretation'])
  bad=dict(v,FINAL=q)
  with self.assertRaisesRegex(ValueError,'FINAL/B3'):paired_bootstrap(y,bad,ids,t,attempts=2)
  bad=dict(v,A2=p)
  with self.assertRaisesRegex(ValueError,'A1/A2'):paired_bootstrap(y,bad,ids,t,attempts=2)
 def test_deterministic_case_ties_and_fidelity(self):
  ids=np.array([7,2,3,4]);y=np.array([1,1,0,0]);p=np.array([.8,.8,.1,.3]);c=select_cases(ids,y,p,.5);self.assertEqual(c['TP']['cases'][0]['row_id'],2);self.assertEqual(c['TP']['cases'][0]['roles'],['median','highest']);self.assertEqual(c['FP']['status'],'NOT_AVAILABLE')
  self.assertEqual([lime_fidelity_warning(x) for x in [float('nan'),-.01,0,.499,.5]],['NONFINITE_FIDELITY','SEVERE_LOCAL_FIDELITY_WARNING','LOW_LOCAL_FIDELITY_WARNING','LOW_LOCAL_FIDELITY_WARNING','NO_WARNING_UNDER_INTERNAL_CRITERION'])
class TransportTests(unittest.TestCase):
 def z(self,*,bad_file=False,bad_manifest=False,duplicate=False,missing=False):
  b=io.BytesIO();f=b'source';m={'schema':'A5_V4_CANDIDATE_SOURCE_4','files':{'code.py':hashlib.sha256(f).hexdigest()}};raw=json.dumps(m).encode()
  if bad_manifest:raw=b'{}'
  with zipfile.ZipFile(b,'w') as z:
   z.writestr('code.py',b'bad' if bad_file else f)
   if not missing:z.writestr('source_manifest.json',raw)
   if duplicate:z.writestr('code.py',f)
  return b.getvalue()
 def test_extract_verify_and_fail_closed(self):
  with tempfile.TemporaryDirectory() as td:
   for i,kw in enumerate([{},dict(bad_file=True),dict(bad_manifest=True),dict(duplicate=True),dict(missing=True)]):
    raw=self.z(**kw);path=pathlib.Path(td)/str(i)
    if not kw:
     extract_source(raw,path,hashlib.sha256(raw).hexdigest());self.assertTrue((path/'source_manifest.json').is_file())
    else:
     with self.assertRaises((ValueError,KeyError)):extract_source(raw,path,hashlib.sha256(raw).hexdigest())
     self.assertFalse(path.exists())
 def test_approval_and_runtime_fail_closed(self):
  with self.assertRaises(PermissionError):require_subject_approval({'x':1},{'status':'APPROVED','subject':{'x':2}})
  with tempfile.TemporaryDirectory() as td:
   p=pathlib.Path(td);(p/'a5_final_runtime_v4.json').write_text('{}');(p/'data').write_text('x');self.assertTrue(runtime_config({'data':str(p/'data')},p))
   with self.assertRaises(ValueError):runtime_config({'data':'/etc/hosts'},p)
   with self.assertRaisesRegex(ValueError,'dataset identity'):verify_dataset_identity(p/'data','0'*64)
   with self.assertRaises(PermissionError):require_durable_attempt_authorization()
   (p/'nested').mkdir();(p/'nested/a5_final_runtime_v4.json').write_text('{}')
   with self.assertRaises(ValueError):runtime_config({'data':str(p/'data')},p)
if __name__=='__main__':unittest.main()
