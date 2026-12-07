# Proposed validation-only real-model permutation SHAP study

Approval by D of the selection rule and resource limits is required before running. Primary B3; A3-10 only with explicit approval. Verify the original DEV archive, authorization, source, dataset and split hashes, registry and adapter identities and feature order; verify reduced selector when applicable. Original A4 DEV transport and audited M5 environment must be reused. No fitting, target-column reads, held-out row parsing, predictions or scoring. Dataset byte hashing is an integrity operation, distinct from parsing held-out records.

Prespecify deterministic sampling: sort canonical validation IDs and training IDs; numpy default_rng(42), choose 20 validation IDs then 100 training IDs without replacement, sort outputs. Reuse exactly these IDs and background across budgets and seeds. Positive-class probability with SHAP Permutation Explainer: budgets 1, 4, 16; seeds 11, 23, 47. Verify installed SHAP source/version semantics before interpreting max_evals, including feature-varying behavior, rather than assuming a nominal budget was executed. No changes based on results.

Retain values, expected values, probabilities, IDs, feature order and per-run timing; calculate mean absolute importance, top-5 sets and ordered top-10, attribution RMSE, global rank Spearman and top-k overlaps against 16 seed-mean reference; additivity residuals, separately recorded cold/warm time, isolated peak memory where feasible and environment/resource diagnostics. The 16 mean is a reference, not truth. Report measured throughput and qualified capacity estimate for 500 global rows, 100 backgrounds and approved local-case count, including uncertainty, startup, LIME and I/O caveats. Toy timings cannot establish real capacity.

Status: protocol prepared; an executable benchmark and independent output verifier are still required. No benchmark run has occurred.

## Team scope update

The earlier B3-only/optional-A3 wording is superseded: both B3 and A3-10 are included in benchmark v2, 18 configurations total, with the same sampled IDs. The two-model stability rule is in `A5_V4_SHAP_BUDGET_SELECTION_RULE.md`. The source and protocol hashes are new; v1 remains historical. Authentic independent approval from Ngân remains required before execution. Capacity must include LIME and 20% reserve; SHAP-only estimates cannot authorize production.
