"""Full synthetic producer/verifier wiring with mocked SHAP and figure rendering.

Real LIME runs against synthetic models. Mocked components are not dependency evidence.
"""
import pathlib,sys,tempfile,types,unittest
from unittest.mock import patch
import numpy as np
R=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'src'))
class FakeAxes:
 def barh(self,*a,**k):pass
 def set_title(self,*a,**k):pass
class FakeFigure:
 def tight_layout(self):pass
 def savefig(self,path):pathlib.Path(path).write_bytes(b'SYNTHETIC MOCK FIGURE')
class MockedEndToEnd(unittest.TestCase):
 def test_production_format_synthetic_and_corruption(self):
  from synthetic_rehearsal import rehearsal
  from verify_synthetic import verify_synthetic
  import integrated_candidate
  def mocked_shap(adapter,background,rows):
   p=adapter.positive(rows);n=len(rows);d=len(adapter.features)
   return {'values':np.zeros((n,d)),'base_values':p.copy(),'predictions':p.copy(),'residuals':np.zeros(n),'varying_features':[d]*n,'max_evals':[4*(2*d+1)]*n,'effective_permutations':[4]*n}
  plt=types.ModuleType('matplotlib.pyplot');plt.subplots=lambda:(FakeFigure(),FakeAxes());plt.close=lambda *a:None
  mpl=types.ModuleType('matplotlib');mpl.use=lambda *a,**k:None;mpl.pyplot=plt
  with tempfile.TemporaryDirectory() as d,patch.object(integrated_candidate,'shap_four',mocked_shap),patch.dict(sys.modules,{'matplotlib':mpl,'matplotlib.pyplot':plt}):
   root=pathlib.Path(d)/'synthetic';rehearsal(root);self.assertEqual(verify_synthetic(root)['status'],'CONTENT_VERIFIED')
   (root/'output'/'metrics.csv').write_text('corrupted')
   with self.assertRaisesRegex(ValueError,'inventory mismatch'):verify_synthetic(root)
if __name__=='__main__':unittest.main()
