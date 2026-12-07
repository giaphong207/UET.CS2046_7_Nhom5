# Minimal synthetic capacity probe — prepared, not yet run at scale

The current evidence leaves full-production bounds unproven. A source inspection found that `verify_production.verify` recomputes all eight 1,000-draw contrasts independently, in addition to the production bootstrap. The earlier linear scenario did not separately account for this; it is not an upper bound and must not be treated as one. The single 38,052-by-1,000 int64 draw matrix is 304,416,000 bytes; the verifier also regenerates an expected matrix of the same size, before counting other live copies, predictions, models and Python overhead. Do not infer session peak from adding isolated process peaks.

`capacity_probe/bootstrap_verify_probe.py` measures the actual frozen `paired_bootstrap`, synthetic draw compression and reading, and a transcription of the independent verifier's complete contrast recomputation on 38,052 synthetic rows and 1,000 draws, including cgroup/RSS snapshots and disk observations. It verifies the frozen source manifest and the two source member hashes; it never accepts data, model, labels, split or prediction input. No model is trained or deserialized. The tiny 200-row/3-draw local self-test passed; it is wiring evidence only, not capacity measurement. The probe is one targeted new measurement, not a rerun of SHAP/LIME benchmarks or consolidated QA. It still cannot establish an upper bound for production load, real-model inference/SHAP/LIME, plots, complete verification or archive export; synthetic probability shape, host contention and process baseline differ.

Operator, if reviewer agrees this measurement is useful: in a separate private CPU, network-disabled Kaggle session attach only M5 preparation, v6 source, and a private dataset `humanormalife/a5-v4-v6-capacity-probe` containing exactly `bootstrap_verify_probe.py`. Do not attach M0, canonical data, models, runtime, authorization, register or held-out observations. Use a separate notebook: copy only the first seven code cells of the frozen `A5_V4_Consolidated_QA_Kaggle.ipynb` to replay offline M5 and verify/extract source (do not run its test/rehearsal/export cells). Then run this new cell:

```python
import os, subprocess
from pathlib import Path
probe = Path('/kaggle/input/datasets/humanormalife/a5-v4-v6-capacity-probe/bootstrap_verify_probe.py')
report = RUN_ROOT/'v6_synthetic_capacity_probe.json'
env = dict(m5.env, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
r = subprocess.run([str(m5.python), '-B', str(probe), '--source-dir', str(CODE/'src'), '--report', str(report)], env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
(RUN_ROOT/'v6_synthetic_capacity_probe.log').write_text(r.stdout)
print(r.stdout)
if r.returncode: raise RuntimeError('Probe failed; retain partial log and environment evidence')
```

Retain the report, log, script hash, environment gates, setup/session resources, provider session and actual mounted input evidence; privately bind them to the capacity review. The report writes no synthetic score/contrast values. The probe does not run full verifier; it measures its bootstrap portion. No full-scale probe has been performed by this audit.

Remaining genuine evidence: actual provider session wall, memory including parent limits, available storage and output ceilings; production model load and full inference cost/memory, complete independent verification beyond bootstrap, full-size output/temporary storage and export, real workload variability and a conservative synthesis including setup, measured stages and justified upper allowances. Existing real-model SHAP/LIME evidence can inform but does not bound these. Independently evaluate retry window. Four required validator pairs must be positive and each upper estimate <=80% verified limit; UNKNOWN is not approval. If genuine provider values or full bounds cannot be established without a prohibited operation, FINAL remains blocked; do not invent them. See `v6_exact_subject_readiness/CAPACITY_AND_REQUIRED_EVIDENCE.md` for baseline measurements.
