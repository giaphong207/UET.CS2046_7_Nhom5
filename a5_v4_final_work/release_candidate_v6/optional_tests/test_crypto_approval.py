import base64,hashlib,json,pathlib,subprocess,sys,tempfile,unittest
R=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'src'))
from approval_crypto import verify_approval,verify_retry_approval
class ApprovalCrypto(unittest.TestCase):
 def test_signed_synthetic_subject_and_tampering(self):
  with tempfile.TemporaryDirectory() as d:
   p=pathlib.Path(d);key=p/'private.pem';public=p/'public.pem';subprocess.run(['openssl','genpkey','-algorithm','ED25519','-out',str(key)],check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE);subprocess.run(['openssl','pkey','-in',str(key),'-pubout','-out',str(public)],check=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
   subject={'reviewer_public_key_sha256':hashlib.sha256(public.read_bytes()).hexdigest(),'scope':'SYNTHETIC_ONLY'};r={'schema':'A5_V4_SIGNED_FINAL_APPROVAL_5','status':'APPROVED','subject':subject,'reviewer':'synthetic','approved_at_utc':'2026-01-01T00:00:00+00:00','reference':'fixture','custody':'fixture','access_restrictions':'fixture'}
   msg=json.dumps(r,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode();(p/'message').write_bytes(msg);subprocess.run(['openssl','pkeyutl','-sign','-inkey',str(key),'-rawin','-in',str(p/'message'),'-out',str(p/'sig')],check=True);r['signature_base64']=base64.b64encode((p/'sig').read_bytes()).decode();self.assertEqual(verify_approval(subject,r,public),r)
   with self.assertRaises(PermissionError):verify_retry_approval(subject,'failed',{'schema':'wrong'},public)
   r['custody']='changed'
   with self.assertRaises(PermissionError):verify_approval(subject,r,public)
if __name__=='__main__':unittest.main()
