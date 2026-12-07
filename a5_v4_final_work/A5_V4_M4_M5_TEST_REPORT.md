# Sprint 3 test report

- `python3 -m unittest discover -s a5_v4_final_work/tests -p 'test_xai.py' -v`: 11 tests, 9 passed, 0 failed, 2 skipped. The skipped tests require SHAP/matplotlib and LIME/matplotlib; see `xai_synthetic_tests.log`.
- `python3 -m unittest discover -s a5_v4_final_work/tests -p 'test_final_m1_m3.py' -v`: 13 passed, 0 failed, 0 skipped; see `xai_m1_m3_regression.log`.
- `python3 -m unittest discover -s a5_v4_final_work/tests -p 'test_unittest.py' -v`: 7 passed, 0 failed, 0 skipped; see `xai_legacy_regression.log`.

Local tests cover synthetic FINAL and REDUCED adapters and pipeline equivalence, ordering, class/probability validity, SHAP shapes and additivity validation, shared deterministic sampling and disjoint background, category determinism and empty cases, feature metadata, policy gate, no-loader-before-approval, failure before final manifest, bootstrap/metric regression, fit guard and export-integrity checks. They do not execute the actual SHAP/LIME explainers or create plots.

The previous pytest-only `tests/test_core.py` also remains unexecuted locally because pytest is unavailable. `kaggle_xai_synthetic_qa/A5_V4_XAI_Synthetic_QA_Kaggle.ipynb` uses the existing verified M5 offline replay and runs both `tests/test_core.py` and `tests/test_xai.py` with the audited SHAP, LIME, matplotlib and pytest. It is prepared, not executed. Actual SHAP/LIME reproducibility, plotting and API compatibility must not be claimed before that QA succeeds. It uses synthetic data only and needs no dataset or model registry.
