# Artifact identity verification

| Artifact | Calculation | Result | Original path (relative to work directory) |
|---|---|---|---|
| Protocol | raw SHA256 | MATCH: `a5cec02f26325851a9e553547767d3af37a12e85099fe125a9a74c7a5b4d5f9c` | `release_candidate_v7_risk/protocol_candidate.json` |
| Notebook | raw SHA256 | MATCH: `0d1de976dd3d4e4653741c9c18ade7c877b58f599ac70b5fa44fc1a410bf7c24` | `release_candidate_v7_risk/A5_V4_Official_FINAL_Kaggle.ipynb` |
| Candidate source ZIP | raw SHA256 | MATCH: `b7fd54f0a87ba6363a566ba1f370c800ca37db8952ebc119c57092bd12b547d0` | `release_candidate_v7_risk/A5_V4_Candidate_v7_Source.zip` |
| Selection | canonical SHA256 | MATCH: `b2d1dc8e1c0dc92c66533877f661eca3b7f146f6f3d308e010327c4401ea3b2a` | `lime_v1_qa_preapproval_handover_20261204/DEV_selection.json` |
| Source manifest | raw SHA256 | MATCH: `01fbe699c2bc4861f0bc5da02251635b6601878567d3be6319ccddac9333f999` | `release_candidate_v7_risk/source_manifest.json` |
| QA evidence | raw SHA256 | MATCH: `d41c63f347a82fd8ec824c9576afd4aceebc2984a181160e941911dad5d05cc3` | `release_candidate_v7_risk/final_authorization_preparation/reviewed_qa_evidence.zip` |
| Capacity evidence | raw SHA256 | MATCH: `4acebd9d927503f75a190618647803847d5a77c32a153c1de7916615337a2cb6` | `release_candidate_v7_risk/final_authorization_preparation/reviewed_capacity_evidence.json` |
| Registry | raw SHA256 | MATCH: `d6a3bcb5fad6b67cb57414aa37f4a290018fd3084359721bc044d1ba61bbe2eb` | `lime_v1_qa_preapproval_handover_20261204/fitted_models.joblib` |
| Subject | canonical SHA256 | MATCH: `ffda0da9fb1a252442e05456ed8be65c7ef8e1c95115875e16fcf807ac6157e9` | `candidate_v7_subject_evidence_20261206/production_attempt/subject.json` |

Selection raw bytes SHA256 `724ac2840b904a499a71d13c6e761d9c4c1f9b1a2ffdda11bdc92a8674262679`; subject raw bytes SHA256 `8d9d1bcdc194a9789aa140eae30e5be3f5382c98dfb941da603a71e4b91f3af2`. Canonical JSON uses sorted keys, compact separators, UTF-8 and ensure_ascii=False as the frozen code. Source ZIP byte identity also matches decoded Base64 transport. The registry is separately copied byte-for-byte from the existing original handover, not deserialized.

BLOCKER: deployed runtime QA ZIP is `8436204df36926a3e844f010d4bfea6b758af55f6e2837f63c66b71b6558bb3c`, capacity JSON is `23fb832506df1e4a3fd1833326e7f48e2165be2c39175eed4cb711e529c4781c`; neither is the requested reviewed artifact. Both variants are included to expose the discrepancy; do not bind the wrong bytes. Authenticated approval and mounted hashes remain pending.
