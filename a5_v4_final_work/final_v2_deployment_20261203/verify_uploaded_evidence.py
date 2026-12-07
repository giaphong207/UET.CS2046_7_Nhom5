"""Read-only post-upload check of a Kaggle-mounted evidence dataset."""
import hashlib,pathlib,sys
root=pathlib.Path(sys.argv[1]);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
specs={'m0_registry_evidence_20261202':('986ca9c4268fe2ffad4630ab72f62cbed31491ba5f770909207240cd04170557',40),'xai_qa_evidence_20261203':('b3ae62f0452dbbc39228ef594eced80b86728dce182a8e237b9a2ba08560e8b6',39),'release_qa_v3_evidence_20261203':('ab88883dca2f45d30d446ccc7ad9c8af13904899dec1b64bba93c1315de4e2bd',110)}
for folder,(digest,count) in specs.items():
 base=root/folder;inv=base/'SHA256SUMS';assert sha(inv)==digest;entries={}
 for line in inv.read_text().splitlines():
  h,n=line.split('  ',1);p=pathlib.PurePosixPath(n);assert n not in entries and not p.is_absolute() and '..' not in p.parts
  f=base/n;assert f.is_file() and not f.is_symlink() and sha(f)==h,n;entries[n]=h
 assert len(entries)==count and set(entries)=={p.relative_to(base).as_posix() for p in base.rglob('*') if p.is_file() and p!=inv},folder
 print(folder,'PASS',count)
for name,digest in [('validation_adapter_report.json','d556339fe08abd3301474b7bcff3d0f0b9f69a7ee53fc62b39eeae14a4bd0229'),('A5_V4_FINAL_Release_v2_Kaggle.ipynb','d5e502151a642b123ad88ad90dd8f0b4b3dda56f20f6b2f5e8413bebd2c7ea01')]:
 assert sha(root/name)==digest;print(name,'PASS')
print('Mounted evidence files and nested artifacts verified.')
