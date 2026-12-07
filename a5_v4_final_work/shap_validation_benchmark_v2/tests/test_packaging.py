import base64,hashlib,json,pathlib,unittest,zipfile
D=pathlib.Path(__file__).resolve().parents[1]
class PackagingTest(unittest.TestCase):
 def test_notebook_and_transport(self):
  zippath=D/'A5_V4_SHAP_Validation_Benchmark_v2_Source.zip';raw=zippath.read_bytes();digest=hashlib.sha256(raw).hexdigest()
  self.assertEqual(base64.b64decode((D/(zippath.name+'.base64.txt')).read_bytes(),validate=True),raw)
  with zipfile.ZipFile(zippath) as z:
   names=z.namelist();m=json.loads(z.read('qa_manifest.json'));self.assertEqual(len(names),len(set(names)));self.assertEqual(set(names),set(m['files'])|{'qa_manifest.json'})
   self.assertEqual(json.loads((D/'qa_manifest.json').read_text()),m)
   for n,h in m['files'].items():self.assertEqual(hashlib.sha256(z.read(n)).hexdigest(),h)
  nb=json.loads((D/'A5_V4_SHAP_Validation_Benchmark_v2_Kaggle.ipynb').read_text());code=''
  for c in nb['cells']:
   if c['cell_type']=='code':
    source=''.join(c['source']);compile(source,'notebook','exec');code+=source
  self.assertIn(digest,code);self.assertIn('approval_check',code);self.assertIn('recover_m0',code)
if __name__=='__main__':unittest.main()
