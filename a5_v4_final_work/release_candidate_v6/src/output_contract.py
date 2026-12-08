"""Serialization helpers shared by production writer; no input/model access."""
import hashlib,json,pathlib

def sha(path):
 h=hashlib.sha256()
 with pathlib.Path(path).open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def write_json(path,value):
 with pathlib.Path(path).open('x') as f:json.dump(value,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
def inventory(root):
 root=pathlib.Path(root);paths=list(root.rglob('*'))
 if any(x.is_symlink() for x in paths):raise ValueError('symlinks forbidden')
 return {p.relative_to(root).as_posix():sha(p) for p in sorted(paths) if p.is_file() and p.name not in ('SHA256SUMS','COMPLETE.json')}
