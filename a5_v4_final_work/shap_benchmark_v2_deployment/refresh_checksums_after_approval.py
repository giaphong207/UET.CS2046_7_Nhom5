"""After independent approval is saved, validate its syntax and refresh staging hashes.
This cannot establish the reviewer's identity or authority.
"""
import base64,hashlib,importlib.util,io,pathlib,tempfile,zipfile
D=pathlib.Path(__file__).resolve().parent
raw=base64.b64decode((D/'source_dataset/A5_V4_SHAP_Validation_Benchmark_v2_Source.zip.base64.txt').read_bytes(),validate=True)
if hashlib.sha256(raw).hexdigest()!='18255c24c331eee36e789a5dc80e96a3c3d2885b716f5917df9cf541030aa981':raise ValueError('source mismatch')
with zipfile.ZipFile(io.BytesIO(raw)) as z:module=z.read('benchmark_transport.py');protocol=z.read('benchmark_protocol.json')
with tempfile.TemporaryDirectory() as td:
 root=pathlib.Path(td);(root/'benchmark_transport.py').write_bytes(module);(root/'benchmark_protocol.json').write_bytes(protocol)
 spec=importlib.util.spec_from_file_location('approval_validator',root/'benchmark_transport.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 m.approval_check(root/'benchmark_protocol.json',D/'runtime_dataset/benchmark_approval.json',models=['B3','A3-10'])
files=sorted(p for p in D.rglob('*') if p.is_file() and p.name!='SHA256SUMS' and '__pycache__' not in p.parts)
(D/'SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.relative_to(D).as_posix()+'\n' for p in files))
print('Checksums refreshed. Approval syntax passed; independent human authentication is still required.')
