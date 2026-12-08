"""Strict zip/directory bundle verification and exact-byte base64 reconstruction."""
import base64,hashlib,json,pathlib,zipfile

def digest(b):return hashlib.sha256(b).hexdigest()
def members(path):
 p=pathlib.Path(path)
 if p.is_dir():
  allpaths=list(p.rglob('*'))
  if any(x.is_symlink() for x in allpaths):raise ValueError('symlink')
  return {x.relative_to(p).as_posix():x.read_bytes() for x in allpaths if x.is_file()}
 with zipfile.ZipFile(p) as z:
  names=z.namelist()
  if len(names)!=len(set(names)) or any(i.is_dir() or i.filename.startswith('/') or '..' in pathlib.PurePosixPath(i.filename).parts or '\\' in i.filename or (i.external_attr>>16)&0o170000==0o120000 for i in z.infolist()):raise ValueError('unsafe zip')
  return {n:z.read(n) for n in names}
def verify_bundle(path,expected_manifest):
 files=members(path);raw=files.pop('manifest.json')
 if digest(raw)!=expected_manifest:raise ValueError('manifest mismatch')
 manifest=json.loads(raw)
 if set(files)!=set(manifest['files']):raise ValueError('transport membership mismatch')
 for n,b in files.items():
  if digest(b)!=manifest['files'][n]:raise ValueError('transport hash mismatch: '+n)
 return manifest,files
def decode_dev(data,encoded_hash,decoded_hash):
 if digest(data)!=encoded_hash:raise ValueError('encoded archive mismatch')
 b=base64.b64decode(data,validate=True)
 if digest(b)!=decoded_hash:raise ValueError('decoded archive mismatch')
 return b
def verify_inventory(root,inventory):
 root=pathlib.Path(root)
 for n,h in inventory.items():
  p=root/n
  if pathlib.PurePosixPath(n).is_absolute() or '..' in pathlib.PurePosixPath(n).parts or p.is_symlink() or not p.is_file() or digest(p.read_bytes())!=h:raise ValueError('output inventory mismatch: '+n)
