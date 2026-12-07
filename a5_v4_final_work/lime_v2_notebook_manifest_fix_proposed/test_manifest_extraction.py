"""Exercise the actual original and proposed extraction cells without model/data access."""
import base64,hashlib,io,json,pathlib,tempfile,unittest,zipfile,subprocess,sys
D=pathlib.Path(__file__).resolve().parent; ROOT=D.parent
SOURCE=ROOT/'lime_validation_capacity_v2/A5_V4_LIME_Capacity_v2_Source.zip.base64.txt'
def cell(path):
 nb=json.loads(path.read_text());return next(''.join(c['source']) for c in nb['cells'] if 'path.write_bytes(z.read(n))' in ''.join(c['source']))
def extract(notebook,root):
 env=dict(base64=base64,hashlib=hashlib,io=io,json=json,zipfile=zipfile,Path=pathlib.Path,source_input=SOURCE,RUN_ROOT=root)
 exec(compile(cell(notebook),str(notebook),'exec'),env);return env['CODE']
class ManifestExtraction(unittest.TestCase):
 def test_original_fails_and_proposed_succeeds(self):
  for name,present in [('lime_validation_capacity_v2/A5_V4_LIME_Capacity_v2_Kaggle.ipynb',False),('lime_v2_notebook_manifest_fix_proposed/A5_V4_LIME_Capacity_v2_ManifestFix_PROPOSED.ipynb',True)]:
   with self.subTest(notebook=name),tempfile.TemporaryDirectory() as d:
    code=extract(ROOT/name,pathlib.Path(d));m=code/'source_manifest.json';self.assertEqual(m.exists(),present)
    script="from lime_gate import implementation_hash; print(implementation_hash())"
    run=subprocess.run([sys.executable,'-B','-c',script],cwd=code,capture_output=True,text=True)
    if present:
     self.assertEqual(run.returncode,0,run.stderr);self.assertEqual(run.stdout.strip(),'1246a5e9bfee6223b8af49523b2db568422efec4787bea84e7b349f676fb58bd')
    else:self.assertNotEqual(run.returncode,0);self.assertIn('source_manifest.json',run.stderr)
if __name__=='__main__':unittest.main()
