# Old vs New Experiment Report

## Design

- old version: initial verified data only, then direct sparse-law inference.
- new version: same initial data, then TVQ+ chooses follow-up questions that are
  answered by the oracle/verifier before sparse-law inference.
- system: Duffing
- local-model challenge seed: 0

## Final comparison

| version             | policy   | oracle_queries | mean_nrmse | median_nrmse | support_rate | mean_coeff_error | mean_support_f1 |
| ------------------- | -------- | -------------- | ---------- | ------------ | ------------ | ---------------- | --------------- |
| new_tvq_pipeline    | tvq_plus | 4              | 0.002966   | 0.0027       | 1            | 0.004773         | 1               |
| old_naive_data_only | none     | 0              | 70.55      | 100          | 0            | 3.046            | 0.5681          |

## Query curve

| version             | policy   | t | oracle_queries | mean_nrmse | median_nrmse | support_rate | mean_support_f1 | mean_coeff_error | mean_terms |
| ------------------- | -------- | - | -------------- | ---------- | ------------ | ------------ | --------------- | ---------------- | ---------- |
| new_tvq_pipeline    | tvq_plus | 0 | 0              | 70.55      | 100          | 0            | 0.5681          | 3.046            | 10.03      |
| new_tvq_pipeline    | tvq_plus | 1 | 1              | 26.98      | 0.6638       | 0.4167       | 0.8364          | 0.3551           | 5.583      |
| new_tvq_pipeline    | tvq_plus | 2 | 2              | 0.02529    | 0.004822     | 0.9833       | 0.9981          | 0.01597          | 4.017      |
| new_tvq_pipeline    | tvq_plus | 3 | 3              | 0.003723   | 0.00299      | 1            | 1               | 0.005241         | 4          |
| new_tvq_pipeline    | tvq_plus | 4 | 4              | 0.002966   | 0.0027       | 1            | 1               | 0.004773         | 4          |
| old_naive_data_only | none     | 0 | 0              | 70.55      | 100          | 0            | 0.5681          | 3.046            | 10.03      |

## Example equations for seed 0

Old data-only automated proxy:

```text
dx/dt = + 0.9445*v + 0.5833*x² + 1.8545*xv + 0.3913*v² + 2.8807*x³
dv/dt = - 0.9589*x - 0.1564*v - 0.8024*x² - 1.0358*xv + 1.6681*x³
```

New TVQ pipeline automated proxy:

```text
dx/dt = + 1.0002*v
dv/dt = - 0.9943*x - 0.1990*v - 0.5012*x³
```

Use `old_version_prompt_seed0.md` before reading this report if you
want a blind local-model run.
