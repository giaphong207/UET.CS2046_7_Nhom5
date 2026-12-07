# Operator next commands — no FINAL execution

Work from `~/Projects/UET.CS2046_7_Nhom5/a5_v4_final_work`. These commands do not authorize FINAL. Kaggle authentication and private access are required for the read-only download; ensure current CLI supports required options. They pull latest, not a version-specific claim:

```bash
mkdir -p v6_final_blocker_resolution/provider_latest_check
kaggle kernels pull humanormalife/candidate-v6-verified-clean-8-cell -p v6_final_blocker_resolution/provider_latest_check -m
python3 v6_final_blocker_resolution/audit_provider_notebook.py --download v6_final_blocker_resolution/provider_latest_check
python3 v6_final_blocker_resolution/audit_provider_notebook.py --download v6_final_blocker_resolution/offline_kernel --require-offline
```

Obtain authenticated mapping between `scriptVersionId=378575760` and provider's version ordinal first. If an ordinal is confirmed and CLI supports versioned pull, substitute `humanormalife/candidate-v6-verified-clean-8-cell/<PROVIDER_VERSION_ORDINAL>` for the first command's slug into a new directory, then run the same audit on that directory. Do not treat the scriptVersionId as an ordinal. Check provider metadata and preserve the mapping.

Optional capacity probe upload, only after reviewer selects the targeted synthetic measurement, use one of these depending on whether this private dataset already exists (the ID is proposed; inspect first):

```bash
kaggle datasets create -p v6_final_blocker_resolution/capacity_probe_upload --dir-mode skip
# OR, for the existing private dataset only:
kaggle datasets version -p v6_final_blocker_resolution/capacity_probe_upload -m 'Synthetic capacity probe only' --dir-mode skip
```

Verify CLI options against `kaggle datasets create --help` / `kaggle datasets version --help`; ensure the dataset is private. Follow `CAPACITY_PROBE_INSTRUCTIONS.md` for the actual synthetic-only Kaggle cell and evidence collection. No M0 or canonical dataset may be attached to that session.

The staged `offline_kernel/kernel-metadata.json` has `enable_internet=false`, five references and private CPU settings, but it is not provider deployment evidence. **Do not push it yet.** If and only if independent reviewers accept the proposed amendment, all readiness/capacity gates and a genuine protected attempt have been established and final runtime dataset version uploaded, the one controlled offline save command is:

```bash
kaggle kernels push -p v6_final_blocker_resolution/offline_kernel --no-run
```

Capture the provider version and source, metadata and actual dataset snapshot after the save; prove the later interactive execution uses the identified version/snapshot and is private/CPU/offline. `--no-run` does not prove that relationship and is not FINAL authorization. If provider semantics or independent pre-cell-8 attestation cannot be verified, stop. Do not run `kaggle kernels push` without `--no-run`, do not run cell 8, and do not create a TEST_STARTED record as part of preparation. The five pending runtime files are in `runtime/`; exact final names, gate checks and material version caveats are in `../v6_exact_subject_readiness/DEPLOYMENT_AND_VERSION_BINDING.md` and `VERSION_BINDING_AMENDMENT_PROPOSED.md`.
