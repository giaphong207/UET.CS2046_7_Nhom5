"""Read-only frozen input integrity checks, no deserialization or data access."""
import argparse,hashlib,json,pathlib,zipfile
A='a336e8c2760ab46b4beeae38b3a3beeb326190fa8aa42f02035b0e6202bc596d'
M='9d38e3564886013479bc2ba6cf5578a564b95af3485ec5325f91ccaf72ab19c4'
D='d9418da9548d2a82e1b15a3acc3676e8185552d8cef7e53ef3771e1cb7441b93'
S='2d60a11aa100ca2075227148675d1aff5de34e5e77e8a936e3208b96a605c067'
DATA='19f367e3e3350768f0c144c5d73ee5b355f67a57eaaa86ca7bd8aec594d8b1d0'
SPLIT='26f95eee418ae5510ce7e2f27369f02cf3385104dadb0b327715ef924c11bae3'
def digest(b): return hashlib.sha256(b).hexdigest()
def filehash(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
 return h.hexdigest()
def require(condition,message):
 if not condition: raise ValueError(message)
def check_authorization(approval, manifest):
 require(approval.get('status')=='APPROVED' and approval.get('decisions_approved') is True and all(approval.get(k) for k in ('approver','approved_at','reference')),'DEV approval invalid')
 require(manifest['approval']['authorization_sha256']==D and approval['subject']['scope']=='DEV_TRAIN_VALIDATION_ONLY','DEV binding mismatch')
 require(approval['subject']['source']==manifest['source_identity'] and approval['subject']['source']['sha256']==S,'source subject mismatch')
def verify(archive,auth,source,data,split):
 require(filehash(archive)==A,'archive mismatch');require(filehash(auth)==D,'DEV authorization mismatch')
 require(filehash(data)==DATA,'dataset mismatch');require(filehash(split)==SPLIT,'split mismatch')
 approval=json.loads(pathlib.Path(auth).read_text()); root=pathlib.Path(source)
 with zipfile.ZipFile(archive) as z:
  names=z.namelist(); require(len(names)==len(set(names)),'duplicate archive members')
  b=z.read('manifest.json'); require(digest(b)==M,'manifest mismatch');m=json.loads(b)
  inv=json.loads(z.read('artifact_inventory.json'));require(m['artifact_sha256']==inv,'inventory mismatch')
  require(digest(z.read('artifact_inventory.json'))==m['artifact_inventory_sha256'],'inventory digest mismatch')
  require(set(names)==set(inv)|{'manifest.json','artifact_inventory.json'},'archive member mismatch')
  for name,h in inv.items():
   require('/' not in name and '\\' not in name and name not in ('.','..'),'unsafe artifact name')
   require(digest(z.read(name))==h,'artifact mismatch: '+name)
  lock=json.loads(z.read('selection_lock.json')); require(digest(z.read('selection_lock.json'))==m['selection_lock_sha256'],'lock mismatch')
  require(all(inv.get(n)==h for n,h in lock['artifacts'].items()),'lock binding mismatch')
  check_authorization(approval,m); subj=approval['subject']
  require(lock['scope']=='DEV_TRAIN_VALIDATION_ONLY' and lock['subject']==subj,'selection lock subject mismatch')
  files=subj['source']['files'];require(digest(json.dumps(files,sort_keys=True,separators=(',',':')).encode())==S,'source subject digest mismatch')
  actual=list((root/'src'/'diabetes_research').glob('*.py'))+list((root/'research'/'lead_modeling'/'a4_a5'/'scripts').glob('*.py'))+list((root/'v4_support').glob('*'))+[root/'shared_splits'/'shared_split_indices.npz',root/'shared_splits'/'shared_split_manifest.json']
  require({str(p.relative_to(root)) for p in actual if p.is_file()}==set(files),'source file set mismatch')
  for n,h in files.items():
   p=(root/n).resolve();require(p.is_relative_to(root.resolve()) and p.is_file() and filehash(p)==h,'source file mismatch: '+n)
  require(subj['dataset_sha256']==m['dataset_sha256']==DATA and subj['split_sha256']==m['split_sha256']==SPLIT,'data binding mismatch')
  require(subj['protocol_sha256']==files['v4_support/protocol_v4.json'] and subj['environment_lock_sha256']==m['environment']['lock_sha256']==inv['requirements-lock.txt'],'protocol/environment binding mismatch')
  require(m['scope']=='DEV_TRAIN_VALIDATION_ONLY' and m['held_out_prediction_performed'] is False and m['held_out_evaluation_performed'] is False,'invalid DEV scope')
  require(m['final_model']=='B3' and m['reduced_model']=='A3-10','selection mismatch')
  return {'status':'INPUT_INTEGRITY_PASSED','archive_sha256':A,'manifest_sha256':M,'authorization_sha256':D,'source_sha256':S,'dataset_sha256':DATA,'split_sha256':SPLIT,'selection_lock_sha256':m['selection_lock_sha256'],'registry_sha256':inv['fitted_models.joblib'],'artifact_count':len(inv),'registry_deserialized':False,'held_out_accessed':False}
if __name__=='__main__':
 p=argparse.ArgumentParser(); [p.add_argument('--'+x,required=True) for x in ('archive','auth','source','data','split')]; a=p.parse_args(); print(json.dumps(verify(a.archive,a.auth,a.source,a.data,a.split),indent=2))
