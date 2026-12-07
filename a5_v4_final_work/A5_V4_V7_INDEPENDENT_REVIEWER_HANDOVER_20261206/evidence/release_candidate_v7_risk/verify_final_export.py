import hashlib,sys,zipfile
from pathlib import PurePosixPath
with zipfile.ZipFile(sys.argv[1]) as z:
 names=z.namelist()
 if len(names)!=len(set(names)) or any(PurePosixPath(n).is_absolute() or '..' in PurePosixPath(n).parts or '\\' in n for n in names) or z.testzip(): raise SystemExit('unsafe or corrupt archive')
 lines=z.read('SHA256SUMS').decode().splitlines(); seen=set()
 for line in lines:
  h,n=line.split('  ',1)
  if n in seen or n not in names or hashlib.sha256(z.read(n)).hexdigest()!=h:raise SystemExit('inventory mismatch: '+n)
  seen.add(n)
 if set(names)!=seen|{'SHA256SUMS','COMPLETE.json'}:raise SystemExit('inventory coverage mismatch')
 print('archive inventory verified; independently review production verification and custody')
