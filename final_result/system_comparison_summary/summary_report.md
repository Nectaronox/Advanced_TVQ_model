# Dynamical-System Experiment Summary

This report re-aggregates the existing raw results in `final_result/csv`. For the drag-force simulation, the representative run is the harder noisy setting `sigma=0.05`.

## TVQ+ Final Performance

| System                    | Noise  | Budget | Seeds | Median NRMSE | Support | F1     | Coeff Err | Terms  | True Terms |
| ------------------------- | ------ | ------ | ----- | ------------ | ------- | ------ | --------- | ------ | ---------- |
| Duffing oscillator        | 0.0100 | 4      | 12    | 0.00283      | 1.0000  | 1.0000 | 0.00413   | 4.0000 | 4          |
| Forced Duffing            | 0.0100 | 8      | 12    | 0.00101      | 0.7500  | 0.9559 | 0.0505    | 7.7500 | 7          |
| Coupled Forced Duffing    | 0.0100 | 6      | 12    | 0.00136      | 1.0000  | 1.0000 | 0.00194   | 14     | 14         |
| Quadratic Drag Projectile | 0.0500 | 2      | 12    | 0.000806     | 1.0000  | 1.0000 | 0.000431  | 5.0000 | 5          |

## Final Performance By Policy

| System                    | Policy | Noise  | Budget | Seeds | Median NRMSE | NRMSE CI95 | Support | Support CI95 | F1     | Coeff Err | Coeff CI95 | Terms  | True Terms |
| ------------------------- | ------ | ------ | ------ | ----- | ------------ | ---------- | ------- | ------------ | ------ | --------- | ---------- | ------ | ---------- |
| Duffing oscillator        | Random | 0.0100 | 4      | 12    | 0.00965      | 0.0472     | 1.0000  | 0            | 1.0000 | 0.0222    | 0.0184     | 4.0000 | 4          |
| Duffing oscillator        | Fisher | 0.0100 | 4      | 12    | 0.00308      | 0.00113    | 1.0000  | 0            | 1.0000 | 0.00534   | 0.00179    | 4.0000 | 4          |
| Duffing oscillator        | TVQ+   | 0.0100 | 4      | 12    | 0.00283      | 0.00114    | 1.0000  | 0            | 1.0000 | 0.00413   | 0.00118    | 4.0000 | 4          |
| Forced Duffing            | Random | 0.0100 | 8      | 12    | 0.00223      | 0.00898    | 0.2500  | 0.2559       | 0.8471 | 0.0979    | 0.0294     | 9.7500 | 7          |
| Forced Duffing            | Fisher | 0.0100 | 8      | 12    | 0.00109      | 0.000289   | 0.6667  | 0.2786       | 0.9455 | 0.0558    | 0.0249     | 7.9167 | 7          |
| Forced Duffing            | TVQ+   | 0.0100 | 8      | 12    | 0.00101      | 0.00017    | 0.7500  | 0.2559       | 0.9559 | 0.0505    | 0.0262     | 7.7500 | 7          |
| Coupled Forced Duffing    | Random | 0.0100 | 6      | 12    | 0.00287      | 16.3       | 0.7500  | 0.2559       | 0.9674 | 0.1284    | 0.1744     | 14.7   | 14         |
| Coupled Forced Duffing    | Fisher | 0.0100 | 6      | 12    | 0.00157      | 0.000316   | 1.0000  | 0            | 1.0000 | 0.00201   | 0.000444   | 14     | 14         |
| Coupled Forced Duffing    | TVQ+   | 0.0100 | 6      | 12    | 0.00136      | 0.000271   | 1.0000  | 0            | 1.0000 | 0.00194   | 0.000302   | 14     | 14         |
| Quadratic Drag Projectile | Random | 0.0500 | 2      | 12    | 1.0976       | 16.2       | 0.3333  | 0.2786       | 0.7605 | 0.0530    | 0.0284     | 6.5000 | 5          |
| Quadratic Drag Projectile | Fisher | 0.0500 | 2      | 12    | 0.000664     | 0.0460     | 0.8333  | 0.2202       | 0.9322 | 0.3248    | 0.5994     | 5.5833 | 5          |
| Quadratic Drag Projectile | TVQ+   | 0.0500 | 2      | 12    | 0.000806     | 0.000445   | 1.0000  | 0            | 1.0000 | 0.000431  | 0.000156   | 5.0000 | 5          |

## TVQ+ vs Random At Final Budget

| System                    | TVQ NRMSE | Random NRMSE | TVQ/Random NRMSE | TVQ Support | Random Support | Support Gain | TVQ Coeff Err | Random Coeff Err |
| ------------------------- | --------- | ------------ | ---------------- | ----------- | -------------- | ------------ | ------------- | ---------------- |
| Duffing oscillator        | 0.00283   | 0.00965      | 0.2935           | 1.0000      | 1.0000         | 0            | 0.00413       | 0.0222           |
| Forced Duffing            | 0.00101   | 0.00223      | 0.4524           | 0.7500      | 0.2500         | 0.5000       | 0.0505        | 0.0979           |
| Coupled Forced Duffing    | 0.00136   | 0.00287      | 0.4747           | 1.0000      | 0.7500         | 0.2500       | 0.00194       | 0.1284           |
| Quadratic Drag Projectile | 0.000806  | 1.0976       | 0.000734         | 1.0000      | 0.3333         | 0.6667       | 0.000431      | 0.0530           |

## Generated Graphs

- `median_nrmse_curves.png`: median target rollout NRMSE across oracle queries.
- `support_recovery_curves.png`: exact support recovery rate across oracle queries.
- `tvq_final_bars.png`: compact TVQ+ final-performance view.

## Source Files

| System                    | Run note                                        | Seeds | Budget | Source file                                                                  |
| ------------------------- | ----------------------------------------------- | ----- | ------ | ---------------------------------------------------------------------------- |
| Duffing oscillator        | plain Duffing; sigma=0.01; budget=4             | 12    | 4      | C:\adp_lab\final_result\csv\core_raw_results.csv                             |
| Forced Duffing            | forced autonomous Duffing; sigma=0.01; budget=8 | 12    | 8      | C:\adp_lab\final_result\csv\forced_duffing_budget8_raw_results.csv           |
| Coupled Forced Duffing    | coupled forced Duffing; sigma=0.01; budget=6    | 12    | 6      | C:\adp_lab\final_result\csv\coupled_duffing_budget6_raw_results.csv          |
| Quadratic Drag Projectile | quadratic drag projectile; sigma=0.05; budget=2 | 12    | 2      | C:\adp_lab\final_result\csv\drag_projectile_noise005_budget2_raw_results.csv |
