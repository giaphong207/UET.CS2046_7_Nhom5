import sys,pathlib,unittest,tempfile,zipfile,json,hashlib,base64
from unittest.mock import patch
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import verify_inputs as vi
from registry_contract import check_registry,guard_validation,compare,ForbidFit,check_environment,EXPECTED,COUNTS
from transport import verify_bundle,verify_inventory,decode_dev
class Model:
 def __init__(self,cols,k=21):self.feature_names_in_=np.array(cols);self.named_steps={'selection':self};self.k=k
 def get_support(self):return np.arange(21)<self.k
 def fit(self,*a):return self
 def predict_proba(self,x):return np.tile([.4,.6],(len(x),1))
def fixture():
 cols=[f'f{i}' for i in range(21)];features={n:cols[:COUNTS[n]] for n in EXPECTED}; models={n:Model(cols,COUNTS[n]) for n in EXPECTED};models['A2']=models['A1'];thresholds={n:.2 for n in EXPECTED};s={'final_model':'B3','reduced_model':'A3-10','thresholds':thresholds,'final_threshold':.2};return {'models':models,'aliases':{'FINAL':'B3','REDUCED':'A3-10','A2':'A1'},'feature_sets':features,'selection':s},features,s,{'selection':s},{'thresholds':thresholds}
class TestM0(unittest.TestCase):
 def test_archive_hash(self):
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'fake';p.write_bytes(b'fake')
   with self.assertRaisesRegex(ValueError,'archive mismatch'):vi.verify(p,p,p,p,p)
 def test_authorization_binding(self):
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d)/'fake';p.write_bytes(b'fake')
   with patch.object(vi,'A',vi.filehash(p)):
    with self.assertRaisesRegex(ValueError,'authorization mismatch'):vi.verify(p,p,p,p,p)
 def test_changed_authorization_subject(self):
  approval={'status':'APPROVED','decisions_approved':True,'approver':'H','approved_at':'time','reference':'R','subject':{'scope':'DEV_TRAIN_VALIDATION_ONLY','source':{'sha256':vi.S}}}
  manifest={'approval':{'authorization_sha256':vi.D},'source_identity':{'sha256':vi.S}}
  vi.check_authorization(approval,manifest)
  approval['subject']['source']={'sha256':'incorrect'}
  with self.assertRaisesRegex(ValueError,'source subject mismatch'):vi.check_authorization(approval,manifest)
 def test_synthetic_fitted_estimator(self):
  from sklearn.dummy import DummyClassifier
  x=np.array([[0],[1],[2],[3]]); y=np.array([0,1,0,1]);model=DummyClassifier().fit(x,y)
  with ForbidFit((DummyClassifier,)):
   self.assertEqual(len(model.predict_proba(x)),4)
   with self.assertRaises(RuntimeError):model.fit(x,y)
 def test_environment(self):
  expected={str(i):'1' for i in range(48)};check_environment('3.13.18',expected,expected)
  with self.assertRaises(ValueError):check_environment('3.13.17',expected,expected)
  with self.assertRaises(ValueError):check_environment('3.13.18',{},expected)
 def test_registry_valid_and_wrong_entries(self):
  args=fixture();self.assertEqual(check_registry(*args)['applied']['A1'],.5)
  del args[0]['models']['B0']
  with self.assertRaisesRegex(ValueError,'entries'):check_registry(*args)
 def test_bad_alias(self):
  args=fixture();args[0]['aliases']['FINAL']='A1'
  with self.assertRaisesRegex(ValueError,'alias'):check_registry(*args)
 def test_feature_order(self):
  args=fixture();args[1]['A3-10'][0:2]=reversed(args[1]['A3-10'][0:2])
  with self.assertRaisesRegex(ValueError,'feature'):check_registry(*args)
 def test_prediction(self):
  self.assertFalse(compare([.5+5e-8],[.5])['exact_equal'])
  with self.assertRaisesRegex(ValueError,'probability mismatch'):compare([.51],[.5])
 def test_forbidden_fit(self):
  m=Model(['x']*21)
  with ForbidFit((Model,)):
   with self.assertRaisesRegex(RuntimeError,'fit forbidden'):m.fit([])
   self.assertEqual(m.predict_proba([1]).shape,(1,2))
  self.assertIs(m.fit(),m)
 def test_held_out_access(self):
  guard_validation([3,5],[3,5])
  with self.assertRaises(PermissionError):guard_validation([3,9],[3,5])
 def test_transport_and_inventory(self):
  with tempfile.TemporaryDirectory() as d:
   root=pathlib.Path(d);data=b'abc';manifest=json.dumps({'files':{'a':hashlib.sha256(data).hexdigest()}},sort_keys=True).encode();h=hashlib.sha256(manifest).hexdigest();unpacked=root/'dir';unpacked.mkdir();(unpacked/'manifest.json').write_bytes(manifest);(unpacked/'a').write_bytes(data)
   zp=root/'b.zip'
   with zipfile.ZipFile(zp,'w') as z:z.writestr('manifest.json',manifest);z.writestr('a',data)
   self.assertEqual(verify_bundle(unpacked,h),verify_bundle(zp,h))
   verify_inventory(unpacked,{'a':hashlib.sha256(data).hexdigest()})
   (unpacked/'a').write_bytes(b'bad')
   with self.assertRaises(ValueError):verify_bundle(unpacked,h)
   with self.assertRaises(ValueError):verify_inventory(unpacked,{'a':hashlib.sha256(data).hexdigest()})
 def test_encoded_exact_bytes(self):
  raw=b'zip bytes';encoded=base64.b64encode(raw);h=lambda b:hashlib.sha256(b).hexdigest()
  self.assertEqual(decode_dev(encoded,h(encoded),h(raw)),raw)
  with self.assertRaises(ValueError):decode_dev(encoded,h(b'bad'),h(raw))
if __name__=='__main__':unittest.main()
