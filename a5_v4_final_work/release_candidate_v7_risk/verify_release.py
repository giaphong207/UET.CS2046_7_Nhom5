import base64,hashlib,json,zipfile
from pathlib import Path
p=Path(__file__).resolve().parent
b=(p/'A5_V4_Candidate_v7_Source.zip').read_bytes()
assert base64.b64decode((p/'A5_V4_Candidate_v7_Source.zip.base64.txt').read_bytes(),validate=True)==b
with zipfile.ZipFile(p/'A5_V4_Candidate_v7_Source.zip') as z:
 names=z.namelist();m=json.loads(z.read('source_manifest.json'))
 assert len(names)==len(set(names)) and set(names)==set(m['files'])|{'source_manifest.json'} and z.testzip() is None
 assert all(hashlib.sha256(z.read(n)).hexdigest()==h for n,h in m['files'].items())
 assert z.read('source_manifest.json')==(p/'source_manifest.json').read_bytes()
assert (p/'deploy/source/A5_V4_Candidate_v7_Source.zip.base64.txt').read_bytes()==(p/'A5_V4_Candidate_v7_Source.zip.base64.txt').read_bytes()
assert (p/'deploy/source/A5_V4_Official_FINAL_Kaggle.ipynb').read_bytes()==(p/'deploy/notebook/A5_V4_Official_FINAL_Kaggle.ipynb').read_bytes()==(p/'A5_V4_Official_FINAL_Kaggle.ipynb').read_bytes()
assert json.loads((p/'runtime_template.json').read_text())['candidate_source_sha256']==hashlib.sha256(b).hexdigest()
print('source transport, manifest, notebook copies and configured source digest verified')
