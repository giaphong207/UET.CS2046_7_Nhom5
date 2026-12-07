# M0 tests

`python3 -m unittest discover -s a5_v4_final_work/kaggle_registry_revised/tests -v`: 13 tests passed, 0 failures, 0 errors, 0 skips (see `local_test.log`). Coverage includes altered archive and authorization hash, changed authorization subject, source transport tamper, simulated environment mismatch, registry entries, aliases, feature order, probability tolerance, forbidden fit with a trusted fitted synthetic estimator, validation-row access guard, invalid inventory, Base64 integrity, and synthetic ZIP/directory equivalence. The environment unit test tests the standalone comparator; production separately invokes the original A4 environment gate. These checks do not prove arbitrary interception of every possible fit or held-out access path.

`packaging_test.log` records a separate actual bundle ZIP/unpacked equivalence, original archive/auth byte verification and compilation of all 11 notebook code cells. The actual input verification CLI passed against the original input files; `input_integrity_report.json` records it. Python syntax compilation is not execution.

Not run locally: the audited Linux offline replay, full M5 helper, trusted A4 registry deserialization, real validation predictions and whole notebook Save & Run All. Those require the specified Kaggle environment and must pass there; no model compatibility or Kaggle result is claimed here.
