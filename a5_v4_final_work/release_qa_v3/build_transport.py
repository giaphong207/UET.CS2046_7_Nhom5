"""Build independent release QA v3; leaves original transport untouched."""
import hashlib,json,pathlib,zipfile
ROOT=pathlib.Path(__file__).resolve().parents[1]; HERE=pathlib.Path(__file__).resolve().parent
files=['a5_core.py','final_consumer.py','verify_inputs.py','close_m0.py','explanation_interfaces.py','explanation_runner.py','A5_V4_XAI_POLICY_PROPOSAL.json','tests/test_core.py','tests/test_xai.py','tests/test_final_m1_m3.py','tests/test_unittest.py','tests/test_release_qa.py','kaggle_registry_revised/src/registry_contract.py','kaggle_registry_revised/src/transport.py','kaggle_registry_revised/src/verify_inputs.py','kaggle_registry_revised/tests/test_m0.py','independent_export_verify.py','release_runner.py','validation_xai_registry_check.py']
assets={n:(ROOT/n).read_bytes() for n in files}
assets['synthetic_release_run.py']=(HERE/'synthetic_release_run.py').read_bytes()
for p in (ROOT/'m0_registry_evidence_20261202').rglob('*'):
 if p.is_file():assets[p.relative_to(ROOT).as_posix()]=p.read_bytes()
manifest=json.dumps({'schema':'A5_SYNTHETIC_RELEASE_QA_V3','files':{n:hashlib.sha256(b).hexdigest() for n,b in sorted(assets.items())}},indent=2,sort_keys=True).encode()+b'\n'
manifest_hash=hashlib.sha256(manifest).hexdigest()
zip_path=HERE/'A5_V4_Release_Synthetic_QA_v3_Source.zip'
with zipfile.ZipFile(zip_path,'w',compression=zipfile.ZIP_DEFLATED) as z:
 for n,b in [('qa_manifest.json',manifest),*sorted(assets.items())]:
  info=zipfile.ZipInfo(n,(2020,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=0o100644<<16;z.writestr(info,b)
nb=json.loads((ROOT/'kaggle_xai_synthetic_qa/A5_V4_XAI_Synthetic_QA_Kaggle.ipynb').read_text())
nb['cells'][0]['source']=['# A5 release synthetic QA v3 — audited environment\n','No canonical CSV, DEV archive, real held-out data or A4 training. Synthetic test authorization is a fixture, not FINAL approval.\n']
s=''.join(nb['cells'][7]['source']);s=s.replace('3cf5dabb3604085c6d595cd26e6086fec9e9028a05a867b261cc4ae3e9b3526f',manifest_hash).replace('A5_V4_XAI_Synthetic_QA_Source.zip','A5_V4_Release_Synthetic_QA_v3_Source.zip');nb['cells'][7]['source']=s.splitlines(keepends=True)
s='''# Full synthetic release suite; a skip is a failure for this release gate.
import xml.etree.ElementTree as ET
(RUN_ROOT/'qa_manifest.json').write_bytes(manifest)
env=dict(m5.env,PYTHONPATH=str(QA),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLBACKEND='Agg')
cmd=[str(m5.python),'-B','-m','pytest','tests/test_core.py','tests/test_unittest.py','tests/test_final_m1_m3.py','tests/test_xai.py','tests/test_release_qa.py','-v','--junitxml='+str(RUN_ROOT/'release_qa_junit.xml')]
r=subprocess.run(cmd,cwd=QA,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
(RUN_ROOT/'release_qa.log').write_text(r.stdout);print(r.stdout)
xml=ET.parse(RUN_ROOT/'release_qa_junit.xml').getroot()
skips=len(xml.findall('.//skipped')); failures=[]
if r.returncode or skips: failures.append('pytest failed or skipped tests: '+str(skips))
legacy=[str(m5.python),'-B','-m','pytest','kaggle_registry_revised/tests/test_m0.py','-v','--junitxml='+str(RUN_ROOT/'registry_qa_junit.xml')]
r3=subprocess.run(legacy,cwd=QA,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
(RUN_ROOT/'registry_qa.log').write_text(r3.stdout);print(r3.stdout)
if r3.returncode or ET.parse(RUN_ROOT/'registry_qa_junit.xml').getroot().findall('.//skipped'):failures.append('registry tests failed or skipped')
cmd=[str(m5.python),'-B',str(QA/'synthetic_release_run.py'),str(RUN_ROOT/'synthetic_artifacts')]
r2=subprocess.run(cmd,cwd=QA,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
(RUN_ROOT/'synthetic_run.log').write_text(r2.stdout);print(r2.stdout)
if r2.returncode: failures.append('synthetic integration or benchmark failed')
''';nb['cells'][8]['source']=s.splitlines(keepends=True)
s='''# Retain successful and partial evidence even on a test failure.
out=RUN_ROOT/'release_qa_v3_output';out.mkdir()
for p in [RUN_ROOT/'release_qa.log',RUN_ROOT/'release_qa_junit.xml',RUN_ROOT/'registry_qa_junit.xml',RUN_ROOT/'registry_qa.log',RUN_ROOT/'synthetic_run.log',RUN_ROOT/'qa_manifest.json']:
 if p.is_file():shutil.copyfile(p,out/p.name)
for folder in [m5.evidence,m5.environment,RUN_ROOT/'synthetic_artifacts']:
 if folder.exists():
  for p in folder.rglob('*'):
   if p.is_file() and not p.is_symlink() and 'wheelhouse' not in p.parts:
    q=out/p.relative_to(RUN_ROOT);q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,q)
items={p.relative_to(out).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.rglob('*')) if p.is_file()}
(out/'SHA256SUMS').write_text(''.join(v+'  '+k+'\\n' for k,v in items.items()))
print('Release QA evidence:',out)
if failures: raise RuntimeError('; '.join(failures))
''';nb['cells'][9]['source']=s.splitlines(keepends=True)
for c in nb['cells']:
 if c['cell_type']=='code':c['execution_count']=None;c['outputs']=[];compile(''.join(c['source']),'<notebook>','exec')
(HERE/'A5_V4_Release_Synthetic_QA_v3_Kaggle.ipynb').write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n')
print('manifest SHA256',manifest_hash)
