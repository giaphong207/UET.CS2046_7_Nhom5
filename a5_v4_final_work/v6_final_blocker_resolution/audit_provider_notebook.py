#!/usr/bin/env python3
import argparse,hashlib,json,pathlib
p=argparse.ArgumentParser();p.add_argument('--download',required=True);p.add_argument('--frozen',default='release_candidate_v6/A5_V4_Official_FINAL_Kaggle.ipynb');p.add_argument('--require-offline',action='store_true');a=p.parse_args()
d=pathlib.Path(a.download);m=d/'kernel-metadata.json';meta=json.loads(m.read_text());remote=d/meta['code_file'];frozen=pathlib.Path(a.frozen)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
code=lambda p:[''.join(c['source']) for c in json.loads(p.read_text())['cells'] if c['cell_type']=='code']
f=code(frozen);r=code(remote);datasets={'humanormalife/a5-v4-v6-runtime','humanormalife/a5-v4-v6-source','alexteboul/diabetes-health-indicators-dataset','humanormalife/uet-diabetes-a5-v4-m0-byte-preserved','humanormalife/uet-diabetes-v3-m5-revised'}
assert sha(frozen)=='b99f92161993cedffec270b51758d8add18167d0a168d42ae453469496781680'
assert len(f)==len(r)==8 and f==r
assert meta['id']=='humanormalife/candidate-v6-verified-clean-8-cell' and meta['id_no']==149773300
assert len(meta['dataset_sources'])==5 and set(meta['dataset_sources'])==datasets
if a.require_offline:assert meta['enable_internet'] is False and meta['is_private'] is True and meta['enable_gpu'] is False and meta['enable_tpu'] is False
out={'status':'CODE_AND_DATASET_REFERENCES_PASS','frozen_notebook_sha256':sha(frozen),'downloaded_notebook_sha256':sha(remote),'metadata_sha256':sha(m),'code_cells':len(f),'cell_sha256':[hashlib.sha256(s.encode()).hexdigest() for s in r],'dataset_sources':meta['dataset_sources'],'enable_internet':meta['enable_internet'],'private':meta['is_private'],'gpu':meta['enable_gpu'],'tpu':meta['enable_tpu'],'kernel_id':meta['id_no'],'provider_script_version':'NOT_ESTABLISHED_BY_THIS_DOWNLOAD'}
print(json.dumps(out,indent=2))
