"""Exercise the real smoke notebook extraction cell without running its suite."""
import base64,contextlib,hashlib,io,json,pathlib,subprocess,tempfile,types,unittest
from unittest.mock import patch
R=pathlib.Path(__file__).resolve().parents[1];P=R/'lime_validation_capacity_v2'
class SmokeReadiness(unittest.TestCase):
 def test_extraction_includes_manifest_and_preserves_source(self):
  nb=json.loads((P/'A5_V4_LIME_Capacity_v2_Synthetic_Smoke_Kaggle.ipynb').read_text());src=''.join(nb['cells'][-1]['source'])
  with tempfile.TemporaryDirectory() as d:
   root=pathlib.Path(d);inp=root/'inputs';inp.mkdir();(inp/'A5_V4_LIME_Capacity_v2_Source.zip.base64.txt').write_bytes((P/'A5_V4_LIME_Capacity_v2_Source.zip.base64.txt').read_bytes())
   run=root/'run';run.mkdir();m5=types.SimpleNamespace(env={},python='synthetic-python')
   context={'INPUT_ROOT':inp,'RUN_ROOT':run,'Path':pathlib.Path,'hashlib':hashlib,'json':json,'zipfile':__import__('zipfile'),'m5':m5}
   with patch('subprocess.run',return_value=types.SimpleNamespace(returncode=0,stdout='MOCKED subprocess: no tests executed')) as mocked:
    with contextlib.redirect_stdout(io.StringIO()):exec(compile(src,'smoke cell','exec'),context)
   mocked.assert_called_once();manifest=run/'synthetic_lime_v2/source_manifest.json'
   self.assertEqual(hashlib.sha256(manifest.read_bytes()).hexdigest(),'1246a5e9bfee6223b8af49523b2db568422efec4787bea84e7b349f676fb58bd')
   doc=json.loads(manifest.read_text());self.assertTrue(all(hashlib.sha256((manifest.parent/n).read_bytes()).hexdigest()==h for n,h in doc['files'].items()))
   args=mocked.call_args.args[0];self.assertEqual(args[1:5],['-B','-m','unittest','discover'])
 def test_all_notebook_cells_compile(self):
  nb=json.loads((P/'A5_V4_LIME_Capacity_v2_Synthetic_Smoke_Kaggle.ipynb').read_text())
  for c in nb['cells']:
   if c['cell_type']=='code':compile(''.join(c['source']),'smoke','exec')
if __name__=='__main__':unittest.main()
