# Old vs New Experiment Report

## Design

- old version: initial verified data only, then direct sparse-law inference.
- new version: same initial data, then TVQ+ chooses follow-up questions that are
  answered by the oracle/verifier before sparse-law inference.
- system: Duffing
- local-model challenge seed: 0

## Final comparison

| version             | policy   | oracle_queries | n_runs | mean_nrmse | median_nrmse | ci95_nrmse | support_rate | ci95_support | mean_coeff_error | ci95_coeff_error | mean_support_f1 |
| ------------------- | -------- | -------------- | ------ | ---------- | ------------ | ---------- | ------------ | ------------ | ---------------- | ---------------- | --------------- |
| new_tvq_pipeline    | tvq_plus | 1              | 4      | 50.22      | 50.45        | 56.33      | 0.25         | 0.49         | 0.2278           | 0.1645           | 0.8763          |
| old_naive_data_only | none     | 0              | 4      | 100        | 100          | 0          | 0            | 0            | 3.271            | 1.526            | 0.5744          |

## Query curve

| version             | policy   | t | oracle_queries | n_runs | mean_nrmse | median_nrmse | ci95_nrmse | support_rate | ci95_support | mean_support_f1 | mean_coeff_error | ci95_coeff_error | mean_terms |
| ------------------- | -------- | - | -------------- | ------ | ---------- | ------------ | ---------- | ------------ | ------------ | --------------- | ---------------- | ---------------- | ---------- |
| new_tvq_pipeline    | tvq_plus | 0 | 0              | 4      | 100        | 100          | 0          | 0            | 0            | 0.5744          | 3.271            | 1.526            | 10         |
| new_tvq_pipeline    | tvq_plus | 1 | 1              | 4      | 50.22      | 50.45        | 56.33      | 0.25         | 0.49         | 0.8763          | 0.2278           | 0.1645           | 5.25       |
| old_naive_data_only | none     | 0 | 0              | 4      | 100        | 100          | 0          | 0            | 0            | 0.5744          | 3.271            | 1.526            | 10         |

## Example equations for seed 0

Old data-only automated proxy:

```text
dx/dt = - 0.1118*x + 0.9736*v - 0.5777*x² - 0.5196*xv - 0.2602*v² + 6.5073*x³
dv/dt = - 0.9658*x - 0.1526*v - 0.6294*x² - 0.7029*xv + 2.2422*x³
```

New TVQ pipeline automated proxy:

```text
dx/dt = + 1.0003*v
dv/dt = - 0.9853*x - 0.2007*v - 0.5039*x³
```

Use `old_version_prompt_seed0.md` before reading this report if you
want a blind local-model run.
