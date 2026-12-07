"""Construct a candidate subject without opening real input data or fitted models.

Input digests are pinned identities from prior evidence, not fresh verification.
"""
import argparse,hashlib,json,pathlib,tempfile
from scope_and_subject import extract_source

def sh(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def build_subject(source_zip,notebook,expected_source_sha):
 raw=pathlib.Path(source_zip).read_bytes()
 with tempfile.TemporaryDirectory() as d:
  root=pathlib.Path(d)/'source';manifest=extract_source(raw,root,expected_source_sha)
  lock=sh(root/'environment_kaggle.lock');protocol=sh(root/'protocol_candidate.json')
 return {'schema':'A5_V4_CANDIDATE_SUBJECT_4','status':'PENDING','source_zip_sha256':expected_source_sha,'source_manifest_sha256':manifest,'candidate_protocol_sha256':protocol,'environment_lock_sha256':lock,'notebook_sha256':sh(notebook),'pinned_input_identities':{'archive_sha256':'a336e8c2760ab46b4beeae38b3a3beeb326190fa8aa42f02035b0e6202bc596d','registry_sha256':'d6a3bcb5fad6b67cb57414aa37f4a290018fd3084359721bc044d1ba61bbe2eb','dataset_sha256':'19f367e3e3350768f0c144c5d73ee5b355f67a57eaaa86ca7bd8aec594d8b1d0','split_sha256':'26f95eee418ae5510ce7e2f27369f02cf3385104dadb0b327715ef924c11bae3','selection_lock_sha256':'24e897514905fab09af9be29b81df355dce2397f15fafa807232a8ffeb95201d'},'input_identity_status':'PINNED_FROM_PRIOR_EVIDENCE_NOT_REVERIFIED','final_execution_enabled':False,'warning':'Candidate identity only; full release, execution governance and reviewer authorization are incomplete.'}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--source-zip',required=True);p.add_argument('--notebook',required=True);p.add_argument('--expected-source-sha256',required=True);a=p.parse_args();print(json.dumps(build_subject(a.source_zip,a.notebook,a.expected_source_sha256),indent=2,sort_keys=True))
