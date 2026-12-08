# LIME capacity v2 change record

The guard remains active throughout each fresh explainer and explanation. It allows only one previously unfitted StandardScaler belonging to the current LIME constructor, when the immediate caller is the locked constructor and its training argument is the exact authorized reference array. Its internal `partial_fit` is allowed only during that same scaler's fit. Other guarded fit, partial_fit, fit_transform and fit_predict calls are blocked; restoration is exception-safe. Ridge remains available for LIME's local surrogate. This class-patching guard assumes a single-threaded worker and is not a hostile-code security boundary.

The source manifest is now bound into schema 2 approval and verified against source files; the notebook pins the ZIP and the output verifier checks the embedded manifest and approval binding. The pending record is outside the ZIP to avoid self-referential hashes. v1 approval cannot authorize v2. Protocol bytes remain unchanged and no sampling, feature, model, split or LIME settings were intentionally changed. No real benchmark was run.

| Artifact | v1 SHA256 | v2 SHA256 |
|---|---|---|
| source ZIP | `687afbcf4d49bcca2a23c3db03a5abf7480333e780b43a40d3ef75680254dc3f` | `099fcfc4d3300bebe083a3021572d070a7525eaeca4982564566f81ac1964cb2` |
| protocol | `9291707d082acf3060052f074a2e61f250da4855f982073653540666821a029f` | `9291707d082acf3060052f074a2e61f250da4855f982073653540666821a029f` |
| source manifest | `17a1229b1e29a529d1a620e662d4e2feab33a3f10bff38dce6a9f7e20b664352` | `1246a5e9bfee6223b8af49523b2db568422efec4787bea84e7b349f676fb58bd` |
| notebook | `2c22763a2893ddae6492ede249c143494e99b3ed70f481773942c7735cd6a885` | `47141d8324e6234888763e99f1f1518d150758232234027cd4b0a08f0693fac4` |

Source ZIP is versioned independently of protocol. Reviewer must accept the v2 implementation manifest and notebook/source ZIP, not just the unchanged protocol. See v2 README for deployment.
