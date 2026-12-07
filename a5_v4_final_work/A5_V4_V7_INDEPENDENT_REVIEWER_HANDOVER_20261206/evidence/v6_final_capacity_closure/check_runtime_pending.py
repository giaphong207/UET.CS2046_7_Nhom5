#!/usr/bin/env python3
import hashlib,json,pathlib,sys
p=pathlib.Path(__file__).resolve().parent/'runtime'; a=json.loads((p/'authorization.json').read_text());g=json.loads((p/'register.json').read_text());c=json.loads((p/'a5_final_runtime_v6.json').read_text()); h=lambda f:hashlib.sha256((p/f).read_bytes()).hexdigest()
assert a['status']=='PENDING' and g['state']=='PENDING' and c['mode']=='SUBJECT_ONLY'
assert a['qa_evidence_sha256']==h('reviewed_qa_evidence.zip') and a['capacity_evidence_sha256']==h('reviewed_capacity_evidence.json')
assert g['prior_attempts'] is None
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[1]/'release_candidate_v6/src'))
from manual_governance import validate
try: validate(a['subject'],a,g)
except PermissionError: print('PASS: pending records fail closed; QA/capacity hashes match; mode SUBJECT_ONLY')
else: raise SystemExit('ERROR: pending records passed authorization')
