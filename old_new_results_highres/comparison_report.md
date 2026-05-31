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
| new_tvq_pipeline    | tvq_plus | 4              | 40     | 0.002346   | 0.002288     | 0.0004148  | 1            | 0            | 0.004572         | 0.0009592        | 1               |
| old_naive_data_only | none     | 0              | 40     | 82.92      | 100          | 11.64      | 0            | 0            | 3.696            | 0.4551           | 0.589           |

## Query curve

| version             | policy   | t | oracle_queries | n_runs | mean_nrmse | median_nrmse | ci95_nrmse | support_rate | ci95_support | mean_support_f1 | mean_coeff_error | ci95_coeff_error | mean_terms |
| ------------------- | -------- | - | -------------- | ------ | ---------- | ------------ | ---------- | ------------ | ------------ | --------------- | ---------------- | ---------------- | ---------- |
| new_tvq_pipeline    | tvq_plus | 0 | 0              | 40     | 82.92      | 100          | 11.64      | 0            | 0            | 0.589           | 3.696            | 0.4551           | 9.7        |
| new_tvq_pipeline    | tvq_plus | 1 | 1              | 40     | 28.35      | 0.6397       | 13.88      | 0.45         | 0.1561       | 0.8558          | 0.3935           | 0.1402           | 5.375      |
| new_tvq_pipeline    | tvq_plus | 2 | 2              | 40     | 0.01145    | 0.005628     | 0.009235   | 0.975        | 0.049        | 0.9972          | 0.007799         | 0.003844         | 4.025      |
| new_tvq_pipeline    | tvq_plus | 3 | 3              | 40     | 0.003432   | 0.002819     | 0.000667   | 1            | 0            | 1               | 0.005417         | 0.0009398        | 4          |
| new_tvq_pipeline    | tvq_plus | 4 | 4              | 40     | 0.002346   | 0.002288     | 0.0004148  | 1            | 0            | 1               | 0.004572         | 0.0009592        | 4          |
| old_naive_data_only | none     | 0 | 0              | 40     | 82.92      | 100          | 11.64      | 0            | 0            | 0.589           | 3.696            | 0.4551           | 9.7        |

## Example equations for seed 0

Old data-only automated proxy:

```text
dx/dt = - 0.1118*x + 0.9736*v - 0.5777*x² - 0.5196*xv - 0.2602*v² + 6.5073*x³
dv/dt = - 0.9658*x - 0.1526*v - 0.6294*x² - 0.7029*xv + 2.2422*x³
```

New TVQ pipeline automated proxy:

```text
dx/dt = + 0.9994*v
dv/dt = - 0.9938*x - 0.2001*v - 0.5018*x³
```

Use `old_version_prompt_seed0.md` before reading this report if you
want a blind local-model run.
