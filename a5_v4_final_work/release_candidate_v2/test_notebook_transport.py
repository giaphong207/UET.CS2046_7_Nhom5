"""Local synthetic notebook transport and identity-guard checks; no CSV reads."""
import base64,hashlib,json,pathlib,shutil,tempfile,zipfile
ROOT=pathlib.Path(__file__).resolve().parents[1];NB=pathlib.Path(__file__).parent/'A5_V4_FINAL_Release_v2_Kaggle.ipynb'
notebook=json.loads(NB.read_text());code=[c for c in notebook['cells'] if c['cell_type']=='code'];print('notebook code cells',len(code))
with tempfile.TemporaryDirectory() as d:
 root=pathlib.Path(d);inputs=root/'input';inputs.mkdir();run=root/'run';run.mkdir()
 src=ROOT/'kaggle_registry_byte_preserved/A5_V4_M0_Kaggle_Input_Bundle.zip.base64.txt';shutil.copyfile(src,inputs/src.name)
 dummy=inputs/'stub';dummy.write_text('fixture')
 cfg={k:str(dummy) for k in ('release_source','release_notebook','data','m0_evidence','xai_evidence','release_qa','validation_report','team','execution_acceptance')};cfg['m0_input']=str(inputs/src.name); source=ROOT/'release_candidate_v1/A5_V4_FINAL_Release_Source_v1.zip.base64.txt';shutil.copyfile(source,inputs/source.name);cfg['release_source']=str(inputs/source.name);cfg['action']='subject';(inputs/'a5_final_runtime.json').write_text(json.dumps(cfg))
 env={'INPUT_ROOT':inputs,'RUN_ROOT':run,'Path':pathlib.Path,'json':json,'hashlib':hashlib,'zipfile':zipfile}
 exec(''.join(code[6]['source']),env);exec(''.join(code[7]['source']),env)
 assert hashlib.sha256(env['DEV'].read_bytes()).hexdigest()=='a336e8c2760ab46b4beeae38b3a3beeb326190fa8aa42f02035b0e6202bc596d'
 assert hashlib.sha256(env['DEV_AUTH'].read_bytes()).hexdigest()=='d9418da9548d2a82e1b15a3acc3676e8185552d8cef7e53ef3771e1cb7441b93'
 assert hashlib.sha256(env['SPLIT'].read_bytes()).hexdigest()=='26f95eee418ae5510ce7e2f27369f02cf3385104dadb0b327715ef924c11bae3'
 exec(''.join(code[8]['source']),env)
 assert env['transport'].read_bytes()==(ROOT/'release_candidate_v1/A5_V4_FINAL_Release_Source_v1.zip').read_bytes()
 guard=''.join(code[-1]['source']).split("(RUN_ROOT/'notebook_execution_identity.json')")[0]
 class History: pass
 class Shell: pass
 shell=Shell();shell.history_manager=History();expected=[''.join(c['source']).strip() for c in code];shell.history_manager.input_hist_raw=['']+expected
 env.update(RELEASE_NOTEBOOK=NB,get_ipython=lambda:shell)
 exec(guard,env)
 shell.history_manager.input_hist_raw[-2]+='\n# unexpected modification'
 try:exec(guard,env)
 except RuntimeError:pass
 else:raise AssertionError('identity guard accepted changed code')
 print('M0 recovery, release transport bytes and runtime identity guard: PASS')
