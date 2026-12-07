import base64,hashlib,json,pathlib,zipfile
D=pathlib.Path(__file__).resolve().parent
files=['lime_protocol.json','LIME_CAPACITY_APPROVAL_PENDING.json','lime_gate.py','lime_runner.py','lime_verify.py','m0_transport.py','verify_inputs.py','registry_contract.py','explanation_interfaces.py']
content={n:(D/n).read_bytes() for n in files};manifest={'schema':'A5_V4_LIME_CAPACITY_SOURCE_1','files':{n:hashlib.sha256(b).hexdigest() for n,b in sorted(content.items())}}
raw=(json.dumps(manifest,indent=2,sort_keys=True)+'\n').encode();(D/'source_manifest.json').write_bytes(raw)
with zipfile.ZipFile(D/'A5_V4_LIME_Capacity_v1_Source.zip','w',zipfile.ZIP_DEFLATED) as z:
 for n,b in sorted({**content,'source_manifest.json':raw}.items()):
  i=zipfile.ZipInfo(n,(2020,1,1,0,0,0));i.compress_type=zipfile.ZIP_DEFLATED;i.external_attr=0o100644<<16;z.writestr(i,b)
(D/'A5_V4_LIME_Capacity_v1_Source.zip.base64.txt').write_bytes(base64.b64encode((D/'A5_V4_LIME_Capacity_v1_Source.zip').read_bytes()))
