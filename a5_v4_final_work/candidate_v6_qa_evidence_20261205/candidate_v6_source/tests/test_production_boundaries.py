import pathlib,sys,tempfile,unittest
R=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'src'))
from production_loader import authorized_load,input_path
from verify_production import verify
from durable_register import DynamoRegister
class ProductionBoundary(unittest.TestCase):
 def test_loader_denies_before_registry_access(self):
  with self.assertRaises(PermissionError):authorized_load({'dev':'DO_NOT_OPEN'}, {'x':1},{'status':'PENDING'},None,public_key=None,register=None)
 def test_invalid_kaggle_input(self):
  with tempfile.TemporaryDirectory() as d:
   with self.assertRaises(ValueError):input_path('/etc/hosts',d)
 def test_partial_output_is_not_complete(self):
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d);(p/'SHA256SUMS').write_text('');(p/'partial.log').write_text('failed')
   with self.assertRaises(ValueError):verify(p,{}, {},[],[],{})
   self.assertTrue((p/'partial.log').is_file());self.assertFalse((p/'COMPLETE.json').exists())
 def test_dynamo_transaction_expresses_conditional_claim(self):
  class Fake:
   def transact_write_items(self,**k):self.args=k
  f=Fake();r=DynamoRegister(f,'table','synthetic');got=r.start({'scope':'SYNTHETIC'},'attempt')
  self.assertEqual(got['status'],'TEST_STARTED_DURABLY_RESERVED');self.assertEqual(len(f.args['TransactItems']),2);self.assertEqual(f.args['TransactItems'][0]['Update']['ConditionExpression'],'attribute_not_exists(pk)')
if __name__=='__main__':unittest.main()
