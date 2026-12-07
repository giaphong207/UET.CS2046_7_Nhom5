# Registry-verification Kaggle step

Prepared files: `kaggle/A5_V4_Registry_Verification_Kaggle.ipynb`, `kaggle/a5_source_transport.zip`, and `kaggle/reviewed_a4_source.zip`. Verify `kaggle/SHA256SUMS` independently and upload these as well as the original DEV archive, original DEV authorization and canonical dataset. Set the five paths in the notebook to the attached Kaggle inputs. These notebooks currently require ZIP transport inputs; unpacked transport support remains to be implemented. The split is inside the reviewed A4 source transport. Recreate the audited M5 Linux x86_64 Python 3.13.18 environment and exact 48-distribution profile plus project distribution using the existing M5 preparation; no package changes. The environment gate checks exact identities before deserialization.

Save & Run All creates a unique `/kaggle/working/a5_v4_<uuid>` directory, validates input and source hashes, loads only after environment verification, and attempts validation-only replay. Download `registry_verification_report.json` and record the actual saved-version URL/ID, input IDs and execution logs for independent review. An Interactive run is not equivalent to Save & Run All. The replay has not been executed or validated on Kaggle; debug and review any failures before relying on it.

Equivalent CLI (after unpacking source transports and setting paths):

```sh
python registry_verify.py --archive "$DEV_ZIP" --auth "$DEV_AUTH" --source "$A4_SOURCE" --data "$DATA_CSV" --split "$A4_SOURCE/shared_splits/shared_split_indices.npz" --output "$NEW_OUTPUT/registry_verification_report.json"
```

The FINAL notebook is a non-executable barrier scaffold; it cannot perform FINAL even with an approval. No FINAL step is authorized or ready.
