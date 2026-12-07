# Kaggle execution instructions

Use a clean CPU notebook session with Linux x86_64 and Python **3.13.18**. This is a hard requirement of the original audited M5 environment; if the Kaggle base Python differs, stop rather than changing the lock. Enable sufficient disk and time for M5's two offline replays. Do not install packages manually.

Attach three read-only inputs:

1. The existing M5 revised preparation input: `/Users/humanormal/Projects/UET.CS2046_7_Nhom5/m5_final_audit_20261125T063753Z/revised/package_final/m5_kaggle_preparation_revised_bundle.zip` (SHA256 `b0073a91de0f841b43679aedcf98d0c8b7ce097eb855b594f756536789f90ada`), or its Kaggle-unpacked directory containing `transport_manifest.json`, `m5_portable.py`, and `payloads/`. Reuse the existing private Kaggle dataset if already uploaded.
2. The new `A5_V4_M0_Kaggle_Input_Bundle.zip` from this directory, or the unpacked `bundle_contents/` as one private Kaggle dataset. This single bundle contains the A5 M0 source, original reviewed A4 source transport, original DEV archive encoded losslessly and original DEV authorization. No separate uploads are needed for those files. Its independent checksum is in `SHA256SUMS`.
3. The existing dataset containing the original `diabetes_binary_health_indicators_BRFSS2015.csv`, SHA256 `19f367e3e3350768f0c144c5d73ee5b355f67a57eaaa86ca7bd8aec594d8b1d0`.

Upload/open `A5_V4_Registry_Verification_Revised_Kaggle.ipynb`. Discovery searches `/kaggle/input` and expects one matching candidate for each input. If discovery is ambiguous, edit only the first code cell's `PREPARATION_INPUT`, `M0_INPUT`, and/or `DATA_PATH` from `None` to the exact respective `/kaggle/input/...` paths. Record real context values there only if known; leave unavailable fields `None`. Keep inputs read-only. Choose **Save & Run All**, then download `m0_output/` and preserve the actual notebook version URL/ID and console logs. Verify `SHA256SUMS`, inspect the logs/report, and obtain team acceptance of the tolerance and provenance. No registry success is established until that execution succeeds and is reviewed.

The notebook stops if any gate fails. Do not alter a tolerance or source identity to force a pass. Do not execute held-out evaluation or any FINAL consumer as part of this run.
