**M5 environment/dataset checklist — original run verified; revised clean-session checks remain required.**

| Check | Original evidence | Required in the revised session |
|---|---|---|
| Approved complete root | GO: commit 614ff78e25af65502bb20b995b003dcca922b75c; tree e5517d9bba83479174f7921e6cc84044a4e6d43f; 62 tracked files match Git bytes | Verify both transport identities and all source hashes; reject component-only copies |
| Live origin/main and Hưng | Original lookup matched main 0e39f5c2fbdb007393597e9585ccb7a279ea35b0 and approved Hưng commit | Successful fresh lookup and exact pinned Hưng match; no moving-source substitution |
| Runtime profile | Linux x86_64, glibc 2.39, Python 3.13.18 | Exact Python 3.13.18, compatible binary wheels, actual build/import diagnostics |
| Isolated bootstrap | Original manual fix succeeded; provenance incomplete | Both venvs `--without-pip`; verified pip 26.3 wheel bootstrap independent of base pip |
| Complete packages | GO: 48 dependencies plus root 0.3.0 | Install audited lock offline; verify every wheel SHA, exact distributions and root `[dev,explain]` |
| Dependency closure | GO: target Linux/Python 3.13 markers and versions satisfy active requirements | Actual pip check, pip-inspect, metadata bounds, exact inventory and actual imports |
| XGBoost / sklearn | GO: 3.2.0 / 1.9.1; actual synthetic native fitting, clone/CV, selector and serialization | Repeat the unchanged compatibility fixture; no RF fallback |
| SHAP / LIME | GO: 0.54.1 / 0.2.0.1; actual synthetic explanations/plots | Agg before imports; 4/8 synthetic SHAP/additivity and LIME 1,000-per-case; retain official 500/100 budget |
| Optional packages | numba/llvmlite/wrapt absent; no active research requirement missing | Preserve lock; diagnose startup hook separately; retain required Linux NCCL dependency |
| Original CSV | GO: 253,680 rows ×22 columns; SHA19f… verified | Discover exactly one matching binary CSV under read-only `/kaggle/input`; reject balanced/relabeled/deduplicated variants |
| Shared split archive | GO: SHA26f…; manifest/original .npy hashes verified | Use the bundled immutable archive/manifests; no regeneration or fallback |
| Membership and order | GO: 177,576 train /38,052 validation /38,052 test, full coverage, zero overlap | Both native report and canonical CLI must verify exact returned recipe/order, not seed or set membership alone |
| Scientific configuration | GO for integrity/enforcement: YAML/amendments match approved source; PENDING gate refuses release | Verify unchanged source/protocol/amendment; never bypass or rewrite approval |
| Regressions | GO: 295 tests, no failures/errors/skips; XML and command agree | Repeat in the frozen clean target; retain XML and exact testcase counts |
| Final drift | GO in original run | Rehash source/CSV/gate/lock/wheels and compare final installed versions |
| Host resources | Supplementary JSON verified, 4 CPUs, MemAvailable31,388,092 kB, disk free15,225,008,128 bytes | Collect actual affinity/cgroup/ancestor caps and filesystem measurements separately |
| Platform identity/quotas | NO-GO: missing/unverified session/image IDs and time/output limits; supplied version unassociated | Record genuine evidence; missing values continue to fail checks |
| Commands and export | GO for preparation only; original ZIP/index matched | Print only; official directories absent; verify every export member and external ZIP SHA |
| Clean-session/capacity proof | NO-GO | Actual unchanged 14-cell Kaggle execution, independent version/run association and reviewed capacity |

Full critical identities are CSV `19f367e3e3350768f0c144c5d73ee5b355f67a57eaaa86ca7bd8aec594d8b1d0`, split `26f95eee418ae5510ce7e2f27369f02cf3385104dadb0b327715ef924c11bae3`, split manifest `34f958e9975a8df8af5bf021f4c230478bdf30fce08e3e85f3c063bb95c36996`, source archive `1e1f00f15939fc6f738a1a43d3d0404631f3fdc47a38ed4dce7cc977e00e90dd`, native source `993961640a66d4eafc7d5c3a34d6ef72c81cc295426e99091e0d8d40e69fa7a1`, protocol `77cc4f865fd74ab8a3704d54b69a471c613dffff4efd912017a4f4eb159b758c` and amendment `92301e9ccb561cee06c7d94b3247295fe534a7c90133bb17ddb5c1763a7c6add`.

Run the final notebook's executable verification cells and follow [M5_CLEAN_SESSION_REPRODUCTION_GUIDE.md](M5_CLEAN_SESSION_REPRODUCTION_GUIDE.md) for export validation. Native source, dataset, gate, compatibility and plan evidence paths are indexed in its runtime manifest. The local software test log is `local_portability_validation_final.command.json`; it does not replace actual Kaggle execution.
