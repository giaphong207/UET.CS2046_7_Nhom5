"""Read-only deploy verification; approval identity requires independent review."""
import base64, hashlib, json, pathlib, sys
p=pathlib.Path(__file__).resolve().parent
h=lambda b:hashlib.sha256(b).hexdigest()
expected={'lime_protocol.json':'9291707d082acf3060052f074a2e61f250da4855f982073653540666821a029f','A5_V4_LIME_Capacity_v1_Kaggle.ipynb':'2c22763a2893ddae6492ede249c143494e99b3ed70f481773942c7735cd6a885','source_manifest.json':'17a1229b1e29a529d1a620e662d4e2feab33a3f10bff38dce6a9f7e20b664352'}
for n,d in expected.items():
 if h((p/n).read_bytes())!=d:raise SystemExit('Mismatch: '+n)
if h(base64.b64decode((p/'A5_V4_LIME_Capacity_v1_Source.zip.base64.txt').read_bytes(),validate=True))!='687afbcf4d49bcca2a23c3db03a5abf7480333e780b43a40d3ef75680254dc3f':raise SystemExit('Source transport mismatch')
for line in (p/'SHA256SUMS').read_text().splitlines():
 d,n=line.split('  ',1)
 if h((p/n).read_bytes())!=d:raise SystemExit('Inventory mismatch: '+n)
a=json.loads((p/'LIME_CAPACITY_APPROVAL_PENDING.json').read_text())
print('Reviewed bytes and inventory verified; included approval status:',a['status'])
print('Identity, communication, custody and approval authenticity require independent confirmation.')
