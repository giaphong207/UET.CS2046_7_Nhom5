"""Re-run independent production verifier against known synthetic fixture identities."""
import argparse,json,pathlib
import numpy as np
from verify_production import verify

def verify_synthetic(root):
 root=pathlib.Path(root);subject={'schema':'SYNTHETIC_ONLY','scope':'SYNTHETIC_ONLY'};approval={'status':'SYNTHETIC_FIXTURE','subject':subject,'reference':'SYNTHETIC_ONLY'}
 keys=('B0','B1','B2','B3','A1','A2','A3-5','A3-10','A3-15','A3-21','FINAL','REDUCED');thresholds={k:.5 for k in keys};thresholds.update({'A2':.45545454545454545,'B3':.11393939393939392,'FINAL':.11393939393939392,'A3-10':.4307070707070707,'REDUCED':.4307070707070707})
 result=verify(root/'output',subject,approval,np.arange(120,650),np.arange(120),thresholds)
 if json.loads((root/'verification.json').read_text())!=result:raise ValueError('verification record mismatch')
 if json.loads((root/'resources.json').read_text())['scope']!='SYNTHETIC_ONLY':raise ValueError('synthetic resource scope missing')
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('output');a=p.parse_args();print(json.dumps(verify_synthetic(a.output),indent=2))
