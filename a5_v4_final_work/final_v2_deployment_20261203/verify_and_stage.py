"""Verify original archive and byte-preserving unpacked upload staging; no data access."""
import hashlib,json,pathlib,zipfile
ROOT=pathlib.Path(__file__).resolve().parents[1];DEPLOY=pathlib.Path(__file__).resolve().parent;ZIP=DEPLOY/'A5_V4_FINAL_EVIDENCE_V2.zip';OUT=DEPLOY/'evidence_dataset'
sha=lambda b:hashlib.sha256(b).hexdigest()
def check_inventory(root,expected_sha,expected_count):
 raw=(root/'SHA256SUMS').read_bytes();assert sha(raw)==expected_sha
 entries={}
 for line in raw.decode().splitlines():
  digest,name=line.split('  ',1);p=pathlib.PurePosixPath(name)
  assert name not in entries and not p.is_absolute() and '..' not in p.parts
  f=root/name;assert f.is_file() and not f.is_symlink() and sha(f.read_bytes())==digest;entries[name]=digest
 assert len(entries)==expected_count
 assert set(entries)=={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and p!=root/'SHA256SUMS'}
 return entries
specs={'m0_registry_evidence_20261202':('986ca9c4268fe2ffad4630ab72f62cbed31491ba5f770909207240cd04170557',40),'xai_qa_evidence_20261203':('b3ae62f0452dbbc39228ef594eced80b86728dce182a8e237b9a2ba08560e8b6',39),'release_qa_v3_evidence_20261203':('ab88883dca2f45d30d446ccc7ad9c8af13904899dec1b64bba93c1315de4e2bd',110)}
expected={}
for folder,(digest,count) in specs.items():
 check_inventory(ROOT/folder,digest,count)
 for p in (ROOT/folder).rglob('*'):
  if p.is_file():expected[p.relative_to(ROOT).as_posix()]=p.read_bytes()
expected['validation_adapter_report.json']=(ROOT/'validation_adapter_evidence_20261203/validation_adapter_report.json').read_bytes()
expected['A5_V4_FINAL_Release_v2_Kaggle.ipynb']=(ROOT/'release_candidate_v2/A5_V4_FINAL_Release_v2_Kaggle.ipynb').read_bytes()
assert sha(expected['validation_adapter_report.json'])=='d556339fe08abd3301474b7bcff3d0f0b9f69a7ee53fc62b39eeae14a4bd0229'
assert sha(expected['A5_V4_FINAL_Release_v2_Kaggle.ipynb'])=='d5e502151a642b123ad88ad90dd8f0b4b3dda56f20f6b2f5e8413bebd2c7ea01'
assert sha(ZIP.read_bytes())=='aae8fff09b2217e02fe59f1da0224167cb3269f705128b41077ae1c4f8074d50'
with zipfile.ZipFile(ZIP) as z:
 names=z.namelist();assert len(names)==len(set(names)) and set(names)==set(expected) and z.testzip() is None
 for info in z.infolist():
  n=info.filename;p=pathlib.PurePosixPath(n);assert not p.is_absolute() and '..' not in p.parts and not info.is_dir() and '\\' not in n and ((info.external_attr>>16)&0o170000)!=0o120000
  assert z.read(n)==expected[n],n
 if OUT.exists():
  assert set(expected)=={p.relative_to(OUT).as_posix() for p in OUT.rglob('*') if p.is_file()}
  assert all((OUT/n).read_bytes()==b for n,b in expected.items())
 else:
  OUT.mkdir()
  for n,b in expected.items():
   p=OUT/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b)
for folder,(digest,count) in specs.items():check_inventory(OUT/folder,digest,count)
assert sha((ROOT/'A5_V4_XAI_POLICY_PROPOSAL.json').read_bytes())=='338d0bc400e3df477a85e3101eeaedf465f91b5cc79351e02bb96564b16b7886'
assert sha((ROOT/'release_candidate_v1/A5_V4_FINAL_Release_Source_v1.zip').read_bytes())=='61ad309049e8725e4999b10eba336e4a53f6e77cb540a4e99bcd81959f949dcc'
cfg=json.loads((DEPLOY/'runtime_subject/a5_final_runtime.json').read_text());assert cfg['action']=='subject' and 'authorization' not in cfg
assert set(cfg)=={'action','m0_input','release_source','release_notebook','data','m0_evidence','xai_evidence','release_qa','validation_report','team','execution_acceptance'}
assert all(v.startswith('/kaggle/input/') for k,v in cfg.items() if k!='action')
print('Evidence ZIP SHA256:',sha(ZIP.read_bytes()),'members:',len(expected))
print('Original and staged inventories: PASS (M0 40, targeted XAI 39, release QA 110)')
print('Exact notebook, policy, scientific ZIP and runtime syntax: PASS')
print('Staging directory:',OUT)
print('Acceptance files: NOT PROVIDED; subject execution cannot proceed')
