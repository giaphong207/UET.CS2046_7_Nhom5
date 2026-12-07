# LIME capacity v1 failure — implementation defect

Run `m5_20261204T101413494741Z_350c25136fd3`. The supplied failure report says the M5 environment, source identity, approval and dataset integrity gates passed. B3 failed before a case report, and A3-10 was not reached. The reported traceback is:

```
lime_runner.py, line 52: explainer = LimeTabularExplainer(ref, ...)
lime/lime_tabular.py, line 258: self.scaler.fit(training_data)
registry_contract.py, line 36: RuntimeError: fit forbidden during registry verification
```

The v1 `ForbidFit` replaces `StandardScaler.fit` on the class globally. The locked LIME 0.2.0.1 wheel (SHA256 `2630d11ad829e593ec7b8fc0a896400b277bff516c910af0f8de8b0843b617b3`) constructs `StandardScaler(with_mean=False)` at line 257 and fits it on `training_data` at line 258. This legitimate explainer-owned fit is caught by the predictive guard. The sitecustomize wrapt warning is not identified as the cause. No package bytes were modified.

The failed run directory and logs were not present in this workspace, so their precise existing partial-file inventory and hashes cannot be independently established. The supplied report establishes no completed LIME case report; A3-10 was not reached. The v1 runner would create output containing protocol, approval, canonical split and `B3.log` before raising, but this is an inference from source, not a verified inventory. Preserve and inventory the actual run directory when available; do not replace it. Existing v1 package remains untouched.

This is an implementation defect, not infrastructure failure. There is no completed capacity result or official explanation to interpret. Retry is justified only after the synthetic M5 test and independent review and authorization of v2. FINAL remains PENDING.
