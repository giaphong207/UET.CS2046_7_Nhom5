**Full A4/A5 capacity: PENDING REVIEW / NO-GO for official execution. The recorded resources support preparation, but full-workload feasibility is unestablished.**

Revised Cell-13 evidence is indexed by the immutable export, run `m5_20261125T091211064585Z_6f36eed2d1a9`, at `2026-11-25T09:15:56.209543+00:00`. Raw readings and derived values were cross-checked independently. The earlier supplementary resource file remains separate and unchanged.

| Resource | Verified revised measurement | Interpretation |
|---|---|---|
| Runtime type | Interactive | Does not establish committed-run limits. |
| Host CPU / affinity | 4 / [0,1,2,3] | Visible logical CPUs and allowed process CPUs. |
| `cpu.max` | 400000 / 100000 μs = 4 cores | Visible quota upper bound; not a throughput guarantee. |
| `memory.max` | 32,212,254,720 bytes = 30 GiB | Visible cgroup cap; hidden ancestors may constrain it. |
| Cgroup current / peak | 5,627,011,072 / 8,597,745,664 bytes = 5.241 / 8.007 GiB | Whole visible cgroup during preflight; not official fit peak RSS. |
| Memory events | OOM, OOM-kill, group OOM-kill all zero | Recorded snapshot counters. |
| Host MemTotal / MemAvailable | 32,869,292 / 31,386,872 kB | About 31.347 / 29.933 GiB; Linux kB is 1,024 bytes. Host availability is not a session allowance. |
| Filesystem total / free | 20,957,446,144 / 17,835,962,368 bytes | 19.518 / 16.611 GiB, before ZIP creation. |
| Filesystem used | 3,104,706,560 bytes | Used + available free differs from total by 16,777,216 reserved bytes. |
| Session time / output quota | Null / null | Provider/account/runtime evidence required. |
| Session/image IDs | Null / null | Run namespace, host fields and mount fingerprints do not supply them. |

The cgroup mount and `proc_self_cgroup=0::/` expose a namespaced root. No stronger parent cap is visible; that is a visibility limitation. CPU throttling counters include two throttled periods and 2,044 μs, which describe the observed preflight only. A CUDA-enabled XGBoost build and NCCL distribution do not imply available GPU hardware or an approved GPU model configuration.

| Stage | Measured revised wall time |
|---|---:|
| Resolution hashed installation | 40.219639 s |
| Frozen hashed installation | 40.526867 s |
| Synthetic compatibility helper command | 5.249071 s |
| Canonical split CLI | 3.565161 s |
| Regression command / JUnit suite | 84.541130 / 83.574 s |
| Setup-to-final resource snapshot interval | 224.853771 s |

The snapshot interval excludes export completion and is not a full-notebook runtime. All 34 command timestamps/elapsed values are available in the verified semantic report. The old local training-only GroupSplit driver completed in 106.591341 s for a fixed six-fit preset on the Mac; that sealed evidence is not a Kaggle capacity benchmark and was not rerun.

| Locked work | Static accounting from the approved source |
|---|---|
| B1 LR / B2 RF / B3 XGBoost | Each uses 10 sampled finite configurations ×3 training folds plus a refit: 31 fits per family. Finite spaces are 10 / 72 / 288. |
| B0 / A1 / A2 | One Dummy fit, one weighted B3-configured XGBoost fit; A2 reuses A1. |
| Feature selection | k=21/15/10/5: 12 CV pipelines +4 full-training pipelines; each has a fresh ranker and downstream XGBoost fit: 32 classifier fits. |
| Total A4 | **127 classifier fits**: LR 31, RF 31, XGBoost 64, Dummy 1; 111 pipeline/model jobs. Scaler and selector processing is additional. |
| A5 bootstrap | 1,000 common attempted draws of 38,052 test positions; up to four unique AP calculations per draw. Single-class draws are logged/excluded without replacement. Exactly three locked comparisons. |
| A5 SHAP | 500 explained /100 background rows, permutation, chunks 25, prediction batch 2,048; source max_evals is 50 for 21 input features. 500×50×100 is an idealized 2.5-million row-evaluation planning budget, not measured calls or runtime. Masker reuse changes actual calls. |
| A5 LIME | Up to three cases ×1,000 perturbations plus surrogate work. A5 also validates/recomputes locked predictions and exports figures. No classifier refit is planned. |

Search scheduling uses one outer job; RF/XGBoost use two estimator jobs. Keep those validated settings. The full float64 feature matrix alone is 42,618,240 bytes. Pandas copies, retained fold rankers/downstream models, forests, caches, serialized model files and export duplicates add unknown official peak requirements. The measured cgroup peak is not an upper bound on those requirements.

The wheelhouse is 591,520,140 bytes; all wheel members total 1,066,272,653 uncompressed bytes. Two environment payload copies imply 2,132,545,306 bytes before metadata/transient overhead. Add the wheelhouse, source and 600,845,168-byte preflight export. Base64 inputs reside on the read-only input mount. Revised free space was measured before that export, so a post-export free-space value must be measured separately if needed. Provider output allowance may differ from writable filesystem capacity. These totals exclude the unmeasured official models, figures and common-group B/C workload.

Capacity acceptance needs dated actual provider time/output limits for the intended execution mode, a reviewer-approved timing/resource strategy covering all stages, resource monitoring and export headroom, and an explicit interruption/recovery policy. No resumable official training mechanism is established by this preflight; do not assume that changing sessions permits safe partial model continuation. Preserve incomplete directories and authorize any restart separately without selecting results across failed runs.

If the reviewer needs more evidence, the existing bounded synthetic-only benchmark remains a **proposal, not executed**: at most 3,000 constructed rows ×21 features, seed 42; one LR/RF/XGBoost fit and one k=10 ranker/downstream pipeline (five fits), then small synthetic SHAP/LIME. Proposed abort bounds are 180 s wall time, 2 GiB memory and 100 MiB output, enforced by a reviewed Linux monitor where supported. Those bounds are not forecasts. Report stage durations, peak RSS and bytes, with no real CSV or held-out access. It tests plumbing and resource collection, not full-data capacity. Any canonical training-only benchmark requires a distinct approved scope and immutable harness that genuinely enforces that authorization; the current A4 command cannot be used for it because it scores held-out test. No benchmark, scheduler change, budget reduction or gate modification is performed here.
