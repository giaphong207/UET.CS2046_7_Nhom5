import pathlib,sys,tempfile,unittest
R=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'src'))
from verify_synthetic import verify_synthetic
class FailurePreservation(unittest.TestCase):
 def test_partial_output_rejected_and_retained(self):
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d);(p/'partial.log').write_text('failure')
   with self.assertRaises((ValueError,FileNotFoundError)):verify_synthetic(p)
   self.assertEqual((p/'partial.log').read_text(),'failure');self.assertFalse((p/'COMPLETE.json').exists())
if __name__=='__main__':unittest.main()
