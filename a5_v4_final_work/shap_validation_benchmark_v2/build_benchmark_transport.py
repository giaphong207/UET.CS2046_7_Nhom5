"""Build a deterministic source ZIP and external source manifest."""
import base64,hashlib,json,pathlib,zipfile
D=pathlib.Path(__file__).resolve().parent;R=D.parent
files=['benchmark_protocol.json','benchmark_runner.py','benchmark_metrics.py','benchmark_resources.py','benchmark_verify.py','benchmark_transport.py','BENCHMARK_APPROVAL_TEMPLATE.json']
extra={'verify_inputs.py':R/'verify_inputs.py','explanation_interfaces.py':R/'explanation_interfaces.py','registry_contract.py':R/'kaggle_registry_revised/src/registry_contract.py'}
content={n:(D/n).read_bytes() for n in files};content.update({n:p.read_bytes() for n,p in extra.items()})
manifest={'schema':'A5_V4_SHAP_BENCHMARK_SOURCE_2','files':{n:hashlib.sha256(b).hexdigest() for n,b in sorted(content.items())}}
raw=(json.dumps(manifest,indent=2,sort_keys=True)+'\n').encode();(D/'qa_manifest.json').write_bytes(raw)
with zipfile.ZipFile(D/'A5_V4_SHAP_Validation_Benchmark_v2_Source.zip','w',compression=zipfile.ZIP_DEFLATED) as z:
 for n,b in sorted({**content,'qa_manifest.json':raw}.items()):
  info=zipfile.ZipInfo(n,(2020,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=0o100644<<16;z.writestr(info,b)

(D/'A5_V4_SHAP_Validation_Benchmark_v2_Source.zip.base64.txt').write_bytes(base64.b64encode((D/'A5_V4_SHAP_Validation_Benchmark_v2_Source.zip').read_bytes()))
