"""Read-only verification of the downloaded targeted XAI QA evidence."""
import hashlib,json,pathlib,zipfile,xml.etree.ElementTree as ET
ROOT=pathlib.Path(__file__).resolve().parent
ARCHIVE=pathlib.Path.home()/'Downloads/A5_V4_XAI_SYNTHETIC_QA_20261203.zip'
EVIDENCE=ROOT/'xai_qa_evidence_20261203'; SOURCE=ROOT/'kaggle_xai_synthetic_qa/A5_V4_XAI_Synthetic_QA_Source.zip'
def sha(b):return hashlib.sha256(b).hexdigest()
def run():
 raw=(EVIDENCE/'SHA256SUMS').read_bytes(); lines=raw.decode().splitlines(); items={}
 for line in lines:
  digest,n=line.split('  ',1);p=pathlib.PurePosixPath(n)
  if n in items or p.is_absolute() or '..' in p.parts or len(digest)!=64:raise ValueError('invalid inventory')
  f=EVIDENCE/n
  if f.is_symlink() or not f.is_file() or sha(f.read_bytes())!=digest:raise ValueError('evidence mismatch '+n)
  items[n]=digest
 if len(items)!=39 or set(items)!={p.relative_to(EVIDENCE).as_posix() for p in EVIDENCE.rglob('*') if p.is_file() and p.name!='SHA256SUMS'}:raise ValueError('inventory membership')
 with zipfile.ZipFile(ARCHIVE) as z:
  names=z.namelist()
  if len(names)!=len(set(names)) or set(names)!=set(items)|{'SHA256SUMS'}:raise ValueError('archive membership')
  if any(z.read(n)!=(EVIDENCE/n).read_bytes() for n in names):raise ValueError('archive extraction differs')
 with zipfile.ZipFile(SOURCE) as z:
  names=z.namelist();raw_manifest=z.read('qa_manifest.json');manifest=json.loads(raw_manifest)
  if len(names)!=len(set(names)) or set(names)!=set(manifest['files'])|{'qa_manifest.json'}:raise ValueError('source membership')
  if any(sha(z.read(n))!=h for n,h in manifest['files'].items()):raise ValueError('source hash mismatch')
 xml=ET.parse(EVIDENCE/'xai_qa_junit.xml').getroot();suites=list(xml.iter('testsuite'))
 if len(suites)!=1:raise ValueError('unexpected junit suites')
 suite=suites[0];cases=list(suite.iter('testcase'))
 if len(cases)!=22 or any(int(suite.attrib[x]) for x in ('errors','failures','skipped')) or any(list(c) for c in cases):raise ValueError('junit not clean')
 if {c.attrib['classname'].split('.')[1] for c in cases}!={'test_core','test_xai'}:raise ValueError('test scope')
 tests=[c.attrib['classname']+'::'+c.attrib['name'] for c in cases]
 assert any(t.endswith('::test_shap_real_synthetic_plots') for t in tests) and any(t.endswith('::test_lime_real_synthetic_reproducibility_and_plots') for t in tests)
 setup=json.loads((EVIDENCE/'evidence/setup.json').read_text());replay=json.loads((EVIDENCE/'evidence/environment_replay.json').read_text())
 assert replay['status']=='PASS' and replay['resolved_packages']==replay['replayed_packages'] and len(replay['replayed_packages'])==49 and 'uet-diabetes-research' in replay['replayed_packages']
 assert all(json.loads((EVIDENCE/('evidence/native_'+n+'.001.json')).read_text())['status']=='PASS' for n in ['source','environment','gate'])
 return {'schema':'A5_XAI_QA_EVIDENCE_BINDING_1','archive_sha256':sha(ARCHIVE.read_bytes()),'inventory_sha256':sha(raw),'inventory_entries':len(items),'archive_members':len(items)+1,'source_zip_sha256':sha(SOURCE.read_bytes()),'qa_manifest_sha256':sha(raw_manifest),'source_files_sha256':manifest['files'],'junit_sha256':items['xai_qa_junit.xml'],'log_sha256':items['xai_qa.log'],'run_id':setup['run_id'],'platform':setup['platform'],'python':setup['python'],'packages':replay['replayed_packages'],'junit':suite.attrib,'test_ids':tests,'reported_pytest_seconds':14.23,'scope':['tests/test_core.py','tests/test_xai.py'],'outcome':'TARGETED_SYNTHETIC_PASS_NOT_FULL_RELEASE_QA','provenance_limitations':['Interactive FileExistsError recovery and manifest-checked source reuse reported by user; recovery action and source reuse are not independently logged in this evidence.','Saved log/XML overwrite previous files on rerun; number of pytest invocations and whether earlier output was overwritten are unproven.','Notebook version URL, session identifier and image identifier are null.','No SHAP/LIME figure files are in the archive.','QA source identity is bound to supplied frozen transport; exact executing source reuse is not independently attested in the retained evidence.']}
if __name__=='__main__':print(json.dumps(run(),indent=2,sort_keys=True))
