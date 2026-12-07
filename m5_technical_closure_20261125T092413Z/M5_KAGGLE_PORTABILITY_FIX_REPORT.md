**Portability remediation is corroborated by the revised target export. No new notebook defect was identified and no preparation notebook, helper, dependency lock or transport was changed by this closure audit.**

| Original issue | Shipped remediation | Revised target evidence |
|---|---|---|
| Kaggle recursively extracted tar.gz/ZIP payloads | Base64 transport with encoded/decoded SHA and exact compressed source bytes; safe complete-root extraction | Transport log matches shipped manifest and all 62 approved source files. |
| Python 3.13 lacked ensurepip | Both venvs use `--without-pip`; pinned pip 26.3 bootstraps directly from its verified wheel using a one-line hashed lock | Two actual creation/bootstrap/verify-pip logs, then complete offline hash installations. |
| Inherited unavailable matplotlib_inline backend | Research subprocesses set Agg and private cache; inherited Python path/home removed; actual imports/PNG rendering checked | Import diagnostics pass; actual synthetic SHAP/LIME callbacks and six valid PNG files. |
| Missing early provenance / potential rerun overwrite | Exclusive run/stage/attempt/export paths, timestamped stdout/stderr/elapsed records and immutable failure export | 34 command logs, runtime index, all final drift fields true; 138 members verified. |
| Live pinned ref needed for readiness | Successful main lookup and exact Hưng ref equality are required | Actual 09:12:27 UTC lookup matches approved commit and observed main. |

The exact notebook SHA is `26e5cdbaa35bc503b7adea046ce1b89d826963e84a55d636efecf13ae8082461`, portable helper SHA `c9e2c5d7718b6f013f7fac8ff43ad9602310cac3ed9e2ca5d046104c48ca682a`, transport SHA `83be7208f2f45e8066d11eeb9880873d39c2b404a57dba0c229412932c87e6c1`. They match `../m5_final_audit_20261125T063753Z/revised/package_final/` exactly. The revised target does not re-resolve dependencies: it replays the original audited 48-wheel lock in both venvs and installs full root `[dev,explain]` offline with no build isolation/dependency resolution.

The operator confirms a newly started Kaggle session, no previous runtime reuse and successful completion of all 14 cells without manual patches. Command logs substantiate installation, verification, compatibility and regression execution in the exported run namespace. Clean-session portability is operator-confirmed and artifact-corroborated; provider restart identity/version association remains independently unverified. Empty archived notebook outputs alone are not provider execution proof.

The nonfatal wrapt warning now has an actual frozen traceback: `/usr/lib/python3.13/sitecustomize.py`, line 9, imports wrapt; base has 2.5.1, frozen has none. The hook SHA is recorded, while its full source/behavior is not exported. Preserve stderr and document that imports/checks/tests succeeded. Do not silently install wrapt, switch packages or modify the validated lock.

The source README/old constraints contain historical pre-Kaggle status text. Preserve those source bytes; this additive closure report records the later evidence without changing the approved source identity. The old original audit's missing manual-driver history is not reconstructed retroactively. Revised artifacts remain separate from originals.

No rerun or additional portability patch is required by the evidence currently inspected. Remaining work is provider provenance/quotas, capacity and scientific/team release review.
