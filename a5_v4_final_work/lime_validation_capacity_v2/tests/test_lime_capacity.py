import hashlib,json,pathlib,sys,tempfile,unittest,zipfile,base64
from unittest.mock import patch
import numpy as np
D=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(D))
from lime_runner import sample_ids,feature_rows,feature_types
from lime_gate import approval_check,filehash
import lime_verify
class TestCapacity(unittest.TestCase):
 def test_samples_and_boundary(self):
  a=np.arange(120);b=np.arange(120,160);c=np.arange(160,180)
  x=sample_ids(a,b,c);np.testing.assert_array_equal(x,sample_ids(a[::-1],b[::-1],c))
  self.assertEqual(len(x),8);self.assertTrue(set(x)<=set(b))
  with self.assertRaises(ValueError):sample_ids(a,b,np.array([2]))
 def test_no_target_and_feature_types(self):
  with tempfile.TemporaryDirectory() as d:
   f=pathlib.Path(d)/'x.csv';f.write_text('BMI,Age,Diabetes_binary\n1,2,0\n3,4,1\n');x=feature_rows(f,['Age','BMI'],np.array([1]));self.assertEqual(x.columns.tolist(),['Age','BMI'])
   with self.assertRaises(PermissionError):feature_rows(f,['Diabetes_binary'],np.array([1]))
  self.assertEqual(feature_types(['BMI','Age','HighBP']),[1,2])
  with self.assertRaises(ValueError):feature_types(['unknown'])
 def test_pending_and_fixture_rejected(self):
  p=D/'lime_protocol.json';a=D/'LIME_CAPACITY_APPROVAL_PENDING.json'
  with self.assertRaises(PermissionError):approval_check(p,a,['B3','A3-10'])
  with tempfile.TemporaryDirectory() as d:
   record=json.loads(a.read_text());record.update(status='APPROVED',fixture=True,reviewer='SYNTHETIC');q=pathlib.Path(d)/'a.json';q.write_text(json.dumps(record))
   with self.assertRaises(PermissionError):approval_check(p,q,['B3','A3-10'])
 def test_transport_and_notebook(self):
  p=D/'A5_V4_LIME_Capacity_v2_Source.zip';raw=p.read_bytes();self.assertEqual(base64.b64decode((D/(p.name+'.base64.txt')).read_bytes(),validate=True),raw)
  with zipfile.ZipFile(p) as z:
   names=z.namelist();m=json.loads(z.read('source_manifest.json'));self.assertEqual(len(names),len(set(names)));self.assertEqual(set(names),set(m['files'])|{'source_manifest.json'})
   for n,h in m['files'].items():self.assertEqual(hashlib.sha256(z.read(n)).hexdigest(),h)
  nb=json.loads((D/'A5_V4_LIME_Capacity_v2_Kaggle.ipynb').read_text());joined=''
  for c in nb['cells']:
   if c['cell_type']=='code':src=''.join(c['source']);compile(src,'lime notebook','exec');joined+=src
  self.assertIn(hashlib.sha256(raw).hexdigest(),joined)
 def test_inventory_tracks_tampering(self):
  with tempfile.TemporaryDirectory() as d:
   f=pathlib.Path(d)/'result.json';f.write_text('before');before=lime_verify.inventory(d);f.write_text('after');self.assertNotEqual(before,lime_verify.inventory(d))
 def test_independent_output_contract(self):
  with tempfile.TemporaryDirectory() as d:
   r=pathlib.Path(d);train=np.arange(120);val=np.arange(120,160);test=np.arange(160,180);np.savez(r/'canonical_split.npz',train=train,validation=val,test=test);ids=sample_ids(train,val,test).tolist()
   (r/'lime_protocol.json').write_bytes((D/'lime_protocol.json').read_bytes());(r/'lime_approval.json').write_bytes((D/'LIME_CAPACITY_APPROVAL_PENDING.json').read_bytes());(r/'source.zip').write_bytes(b'fixture');(r/'evidence').mkdir();(r/'environment').mkdir()
   for model,n in [('B3',21),('A3-10',10)]:
    (r/model).mkdir();cases=[{'row_id':i,'initialization_seconds':1.,'explanation_seconds':2.,'prediction_rows':5000,'prediction_rows_per_second':2500.,'prediction_calls':1,'weighted_r2':.5,'fidelity_status':'FINITE'} for i in ids]
    v={'model':model,'row_ids':ids,'training_count':len(train),'cases':cases,'feature_names':['x'+str(i) for i in range(n)],'num_samples':5000,'peak_rss_bytes':100,'identity':{'archive_sha256':'a336e8c2760ab46b4beeae38b3a3beeb326190fa8aa42f02035b0e6202bc596d','registry_sha256':'d6a3bcb5fad6b67cb57414aa37f4a290018fd3084359721bc044d1ba61bbe2eb'}};(r/model/'results.json').write_text(json.dumps(v))
   with patch.object(lime_verify,'SPLIT',filehash(r/'canonical_split.npz')),patch.object(lime_verify,'approval_check',return_value=({'models':['B3','A3-10']},{})):
    self.assertEqual(lime_verify.verify_content(r)['cases_per_model'],8);(r/'B3'/'results.json').unlink()
    with self.assertRaises(FileNotFoundError):lime_verify.verify_content(r)
if __name__=='__main__':unittest.main()
