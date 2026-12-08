# Proposed packaging correction — review required

The original notebook is preserved. The only notebook cell change writes `source_manifest.json` directly from the already ZIP-hash-verified archive into the extracted source directory, after the other members. `lime_gate.implementation_hash()` requires that file. Scientific source, protocol, source ZIP and runtime settings are unchanged.

Original notebook SHA256 `47141d8324e6234888763e99f1f1518d150758232234027cd4b0a08f0693fac4`; proposed notebook SHA256 `72ed3804ef97b7cc254f3cea675e5bcbc13d670df93b1c5c1eb30d0b5ebbcb31`. The proposed notebook is not approved and is not evidence of how the completed run was executed. It requires independent review and acceptance as a new deployment artifact; existing v2 technical approval does not authenticate this new notebook. Do not use to execute FINAL.

Run `python3 -m unittest discover -s lime_v2_notebook_manifest_fix_proposed -v` from the workspace. The regression executes the actual original and proposed extraction cells on the original source ZIP, reproduces the missing-manifest failure and checks that the corrected extraction makes the expected implementation digest available. It uses no model or dataset and does not launch Kaggle.
