import json,pathlib
D=pathlib.Path(__file__).resolve().parent
nb=json.loads((D/'A5_V4_FINAL_Release_v1_Kaggle.ipynb').read_text());nb['cells']=nb['cells'][:9];nb['cells'][0]['source']=['# Validation-only XAI registry adapter verification\n','Reads validation features only for inference; does not run official explanations or held-out scoring.\n'];s='''# Verify actual fitted adapters using validation features only.
cmd=[str(m5.python),'-B',str(CODE/'validation_xai_registry_check.py'),'--archive',str(DEV),'--auth',str(DEV_AUTH),'--source',str(A4_SOURCE),'--data',str(DATA),'--split',str(SPLIT),'--output',str(RUN_ROOT/'validation_adapter_report.json')]
env=dict(m5.env,PYTHONPATH=str(CODE),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
r=subprocess.run(cmd,cwd=CODE,env=env,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
(RUN_ROOT/'validation_adapter.log').write_text(r.stdout);print(r.stdout)
if r.returncode:raise RuntimeError('Validation adapter check failed')
print('Retain report, log, all M5 evidence and session provenance:',RUN_ROOT)
''';nb['cells'].append({'cell_type':'code','metadata':{},'execution_count':None,'outputs':[],'source':s.splitlines(keepends=True)})
for c in nb['cells']:
 if c['cell_type']=='code':compile(''.join(c['source']),'validation','exec')
(D/'A5_V4_Validation_Adapters_v1_Kaggle.ipynb').write_text(json.dumps(nb,indent=1,ensure_ascii=False)+'\n')
