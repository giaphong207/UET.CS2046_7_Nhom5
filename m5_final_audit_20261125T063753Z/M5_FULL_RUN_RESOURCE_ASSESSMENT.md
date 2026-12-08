**M5 full-run capacity decision: NO-GO pending effective limits, service quotas and workload review. No full A4/A5 runtime is estimated or established.**

The supplementary file is exactly 2,518 bytes, SHA256 `0f88ef9d6fa06ff7ef5be74aa053fc46b41778dc6b5eb36a8d36960aa049cb8c`. Its `run_id` matches the immutable original export, inventory and readiness report. Platform, visible CPU count and MemTotal match the original environment evidence. Its later timestamp and dynamic values are consistent with supplementary measurement. It was not indexed by the earlier ZIP, so this corroboration does not independently identify the Kaggle session or saved version. See [supplementary_resource_audit.json](supplementary_resource_audit.json).

| Measurement | Original verified evidence | Supplementary verified JSON, 06:34:05 UTC |
|---|---|---|
| Runtime | Interactive | Interactive |
| Platform | Linux x86_64, glibc 2.39, Python 3.13.18 | Same platform; Python is established by the earlier environment evidence |
| Visible logical CPUs | 4 | 4 |
| Host MemTotal | 32,869,296 kB | 32,869,296 kB |
| Host MemAvailable | 27,617,132 kB at environment verification | **31,388,092 kB** |
| Filesystem total | Not recorded in the original setup | 20,957,446,144 bytes |
| Filesystem free | 20,133,011,456 bytes at setup; 16,431,624,192 later | **15,225,008,128 bytes** |
| Cgroup memory limit / CPU quota / affinity | Not exported | Not exported |
| Session time limit / output quota | Null | Null |

Linux `/proc/meminfo` kB represents 1,024 bytes. MemTotal is about 31.35 GiB; supplementary MemAvailable is about 29.93 GiB. Disk free is about 14.18 GiB. The earlier pasted MemAvailable of 31,403,428 kB is user-reported; the supplied JSON's 31,388,092 kB is the verified measurement. MemAvailable is a host snapshot, not an allocation guarantee. Filesystem free space is not an output quota. Interactive and committed runs require separately documented limits.

Measured original helper durations are source 1.104871 s, environment 3.486227 s, gate 1.321553 s, dataset verification 2.292756 s, synthetic compatibility 3.782920 s, plan 1.198095 s and final source verification 1.081830 s. The regression XML records 295 tests in **65.950 s**, with zero failures/errors/skips. Original command wrappers did not export elapsed timings for installation, wheel building or replay; those timings are unavailable, not zero.

The preserved local training-only sensitivity manifest records **106.591341 s** for its complete six-fit driver. Its independently fixed estimator has 160 trees, depth 4, learning rate 0.08, no weighting and two jobs. The duration includes verification/fold construction and other driver work; no per-fit duration is supplied. This is earlier local training-only evidence with a distinct source identity/preset, not a Kaggle benchmark or an official A4 timing. No sensitivity artifact was modified or experiment rerun.

| Locked workload | Static accounting from approved source |
|---|---|
| B1/B2/B3 tuning | 10 configurations × 3 folds + one refit per family: 93 classifier fits. Finite spaces contain 10/72/288 configurations. Search scheduling uses `n_jobs=1`; RF/XGBoost estimators use 2 jobs. |
| B0 and A1 | One Dummy fit and one controlled weighted XGBoost fit. A2 reuses A1 probabilities; threshold selection adds no classifier fit. |
| Primary k=21/15/10/5 | 12 CV pipelines plus 4 full-training pipelines; each fits a fresh ranker and downstream XGBoost: 32 classifier fits. Fold models are retained. |
| Total official A4 | **127 underlying classifier fits**: 31 LR, 31 RF, 64 XGBoost and 1 Dummy. This corresponds to 111 pipeline/model fit jobs. Scaler/selector operations are additional. Official mode does not run secondary ANOVA fits. |
| A5 bootstrap | 1,000 common attempted draws on 38,052 locked test cases; up to four unique model AP calculations per draw, not six. Single-class attempts are excluded without replacement. Exactly B2−B1, B3−B1 and FINAL−B3 remain enabled. |
| SHAP | 500 explained rows, 100 training-background rows, chunks 25, prediction batches 2,048, `max_evals=max(2*21+1,50)=50`. An idealized 2.5-million background-row evaluation budget is a planning bound, not a runtime estimate; masker reuse changes actual calls. |
| LIME | Up to three cases × 1,000 perturbations, plus local surrogate work. A5 also verifies/recomputes locked predictions and produces reporting artifacts; it performs no refit or selection. |

The raw 253,680×21 float64 feature matrix alone occupies 42,618,240 bytes. Pandas copies, CV arrays, retained selector models, forests, caches and serialization increase peak memory. No original preflight artifact measures official peak RSS or model sizes. The synthetic 96-row/8-tree test cannot establish them.

Independent wheel accounting in [wheel_storage_accounting.json](wheel_storage_accounting.json) measures 591,520,140 wheel bytes and 1,066,272,653 uncompressed member bytes. Two venv payload copies alone imply about 2.133 GB, before metadata/bytecode/transient overhead. Add the wheelhouse, source and an approximately 600 MB preflight export. Base64 inputs remain on the read-only mount. This provides a setup storage baseline; it excludes unknown official model and result sizes and is not a proven quota requirement.

The revision records readable cgroup memory/CPU limits and ancestors, memory usage/peak/events, process affinity, host memory and filesystem data separately. A null finite limit means no finite readable limit was observed; cgroup namespace/parent visibility still needs review. Service time and output limits require dated account/runtime evidence. A public image's latest digest or an API-requested timeout cannot establish the actual interactive image or service allowance.

If more capacity evidence is needed, review a bounded **synthetic-only** proposal before execution: at most 3,000 constructed rows ×21 features, seed 42, CPU/two jobs, no CSV access, no search or held-out metrics; one LR, RF and XGBoost fit plus one k=10 ranker/downstream pipeline (five classifier fits total), then the existing small SHAP/LIME budgets. Proposed hard-stop bounds are 180 seconds wall time, 2 GiB memory and 100 MiB output, enforced by a separately reviewed Linux monitor/cgroup where supported. These are abort limits, not predicted runtime/resource use. Report only stage durations, peak RSS and bytes. This proposal is **not executed** and cannot yield a full-data forecast. Any training-only timing on canonical rows requires explicit separate scope approval and its own immutable run, without selection or held-out access.

Capacity approval requires effective CPU/memory limits, actual session and output quotas, sufficient measured storage headroom, and a reviewed timing strategy covering tuning, retained models, bootstrap and explanations. Keep trials/CV, model families, k values, threshold rules, paired comparisons and official explanation budgets unchanged. Proceed only through a separately authorized scientific release.
