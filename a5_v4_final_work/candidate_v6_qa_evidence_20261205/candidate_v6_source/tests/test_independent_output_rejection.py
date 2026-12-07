"""Negative-only tests; no real data and no claim of complete-output verification."""
import hashlib,pathlib,sys,tempfile,unittest
R=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'src'))
from verify_production import verify
class OutputRejection(unittest.TestCase):
 def test_tampered_inventoried_file_rejected(self):
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d);(p/'part').write_text('before');h=hashlib.sha256(b'before').hexdigest();(p/'SHA256SUMS').write_text(h+'  part\n');(p/'part').write_text('after')
   with self.assertRaisesRegex(ValueError,'inventory mismatch'):verify(p,{}, {},[],[],{})
 def test_duplicate_and_unsafe_inventory_rejected(self):
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d);(p/'SHA256SUMS').write_text('0'*64+'  ../escape\n')
   with self.assertRaisesRegex(ValueError,'bad inventory'):verify(p,{}, {},[],[],{})
if __name__=='__main__':unittest.main()
