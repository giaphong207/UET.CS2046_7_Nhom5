# Synthetic QA

Local command: `python3 -m unittest discover -s a5_v4_final_work/tests -p 'test_unittest.py' -v`. Actual result: 7 tests passed, 0 failed, 0 skipped; see `synthetic_test.log`. The invalid-input test covers five subcases. This local Python is not the audited Kaggle environment. A separate pytest suite was prepared but could not run because pytest is absent; it is not included in the count.

The passing tests cover confusion metrics, undefined cases, invalid labels/probabilities/rows, deterministic paired bootstrap and identical alias, and the deliberately impassable release gate. They do not establish registry replay, fit interception, environment rejection, tamper cases, feature ordering, SHAP/LIME, plots or export integrity. These remain required before release.
