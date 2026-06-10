# TVQ+ Validation Results: Ablation, Equations, and Query-Efficiency Statistics

This note records the additional Python simulations requested for the paper.
It supports three additions:

1. TVQ+ component ablations.
2. Representative recovered symbolic equations.
3. Query-efficiency statistics and paired tests.

The run is an ablation/statistics addendum, not a replacement for the original
`final_result/system_comparison_summary` benchmark. To keep support-gain
ablation tractable, the validation run used a smaller support ensemble.

## Run Configuration

Command template:

```powershell
.\.venv\Scripts\python.exe -B run_tvq_validation_study.py `
  --systems <system> `
  --seeds 12 `
  --n-candidates 32 `
  --support-ensemble 6 `
  --output final_result\<per-system-output> `
  --overwrite
```

Combined output:

```text
final_result\tvq_validation_study
```

Improved/tuned output:

```text
final_result\tvq_validation_improved
```

Generated artifacts:

| File | Contents |
|---|---|
| `raw_results.csv` | Per-step metrics for all runs |
| `final_ablation_summary.csv` | Final metric summary by system and ablation |
| `query_efficiency_summary.csv` | First-support and AUC query-efficiency metrics |
| `paired_tests.csv` | Paired t-test and Wilcoxon tests for TVQ+ vs random/Fisher |
| `selected_equation_examples.csv` | Representative recovered equations |
| `failure_equation_examples.csv` | Representative failed support-recovery equations |
| `summary_report.md` | Auto-generated compact report |

The improved run adds `TVQ+ tuned`, a reweighted variant motivated by the first
ablation:

```text
lambda_T = 0.38
lambda_F = 0.36
lambda_S = 0.20
lambda_M = 0.03
lambda_C = 0.02
lambda_U = 0.01
```

Interpretation: EPIG, Fisher, and support discrimination are emphasized; MDL,
cost, and verifier risk are kept as light regularizers.

Simulation scale:

```text
systems: 4
methods: 8
seeds per method: 12
time-step rows: 2304
final equation runs: 384
```

## 1. Ablation Results

Methods:

| Method | Meaning |
|---|---|
| TVQ+ full | EPIG + Fisher + support + MDL - cost - risk |
| TVQ+ tuned | More EPIG/Fisher/support, less MDL/cost/risk |
| TVQ+ w/o EPIG | `lambda_T = 0` |
| TVQ+ w/o Fisher | `lambda_F = 0` |
| TVQ+ w/o support | `lambda_S = 0`, support gain disabled |
| TVQ+ w/o MDL | `lambda_M = 0` |
| TVQ+ w/o risk | `lambda_U = 0` |
| Fisher | Fisher-only baseline |
| Random | Uniform random query baseline |

### Final Metrics

| System | Method | Median NRMSE | Support | Mean F1 | Coeff Err |
|---|---|---:|---:|---:|---:|
| Duffing | TVQ+ full | 0.00224 | 1.000 | 1.000 | 0.00315 |
| Duffing | TVQ+ tuned | 0.00235 | 1.000 | 1.000 | 0.00278 |
| Duffing | w/o EPIG | 0.00334 | 1.000 | 1.000 | 0.00510 |
| Duffing | w/o Fisher | 0.00281 | 1.000 | 1.000 | 0.00459 |
| Duffing | w/o support | 0.00252 | 1.000 | 1.000 | 0.00649 |
| Duffing | w/o MDL | 0.00224 | 1.000 | 1.000 | 0.00315 |
| Duffing | w/o risk | 0.00235 | 1.000 | 1.000 | 0.00300 |
| Duffing | Fisher | 0.00203 | 1.000 | 1.000 | 0.00521 |
| Duffing | Random | 0.00979 | 1.000 | 1.000 | 0.01495 |
| Forced Duffing | TVQ+ full | 0.000791 | 0.667 | 0.941 | 0.05745 |
| Forced Duffing | TVQ+ tuned | 0.000996 | 0.750 | 0.956 | 0.06703 |
| Forced Duffing | w/o EPIG | 0.00149 | 0.417 | 0.897 | 0.07645 |
| Forced Duffing | w/o Fisher | 0.00129 | 0.750 | 0.942 | 0.06702 |
| Forced Duffing | w/o support | 0.00133 | 0.750 | 0.956 | 0.04645 |
| Forced Duffing | w/o MDL | 0.000867 | 0.750 | 0.956 | 0.06022 |
| Forced Duffing | w/o risk | 0.000743 | 0.667 | 0.941 | 0.05785 |
| Forced Duffing | Fisher | 0.000762 | 0.417 | 0.901 | 0.06502 |
| Forced Duffing | Random | 0.00141 | 0.583 | 0.896 | 0.07079 |
| Coupled Duffing | TVQ+ full | 0.00193 | 1.000 | 1.000 | 0.00222 |
| Coupled Duffing | TVQ+ tuned | 0.00185 | 1.000 | 1.000 | 0.00229 |
| Coupled Duffing | w/o EPIG | 0.00243 | 0.917 | 0.989 | 0.01537 |
| Coupled Duffing | w/o Fisher | 0.00158 | 1.000 | 1.000 | 0.00239 |
| Coupled Duffing | w/o support | 0.00242 | 0.917 | 0.992 | 0.01102 |
| Coupled Duffing | w/o MDL | 0.00186 | 1.000 | 1.000 | 0.00222 |
| Coupled Duffing | w/o risk | 0.00145 | 1.000 | 1.000 | 0.00240 |
| Coupled Duffing | Fisher | 0.00131 | 1.000 | 1.000 | 0.00185 |
| Coupled Duffing | Random | 0.00321 | 0.500 | 0.914 | 0.17740 |
| Drag Projectile | TVQ+ full | 0.000906 | 0.833 | 0.936 | 0.14389 |
| Drag Projectile | TVQ+ tuned | 0.000796 | 0.917 | 0.968 | 0.08908 |
| Drag Projectile | w/o EPIG | 0.00101 | 0.833 | 0.929 | 0.09443 |
| Drag Projectile | w/o Fisher | 0.000906 | 0.750 | 0.897 | 0.14915 |
| Drag Projectile | w/o support | 0.000511 | 0.833 | 0.936 | 0.09724 |
| Drag Projectile | w/o MDL | 0.000906 | 0.833 | 0.936 | 0.14389 |
| Drag Projectile | w/o risk | 0.000795 | 0.917 | 0.968 | 0.08911 |
| Drag Projectile | Fisher | 0.000464 | 1.000 | 1.000 | 0.000467 |
| Drag Projectile | Random | 0.18286 | 0.500 | 0.780 | 0.06558 |

### Ablation Takeaways

1. EPIG is important on Duffing, Forced Duffing, and Coupled Duffing. Removing
   it worsens median NRMSE and often support recovery.

2. Support gain is important on Coupled Duffing: removing it drops exact support
   from 1.000 to 0.917 and increases coefficient error from 0.00222 to 0.01102.

3. MDL has little effect in this validation setting for Duffing and Drag, and a
   modest effect elsewhere. This argues for either a better MDL proxy or a more
   cautious claim about MDL.

4. The risk penalty is not consistently helpful under the current candidate
   pools. Removing risk is similar or slightly better in several systems. This
   suggests the risk term should be treated as a safety regularizer, not as a
   guaranteed accuracy booster.

5. Fisher is a very strong baseline. TVQ+ beats random clearly, but does not
   uniformly beat Fisher. The paper should not claim universal TVQ+ dominance.

6. The tuned variant improves the model in the most useful way for the paper:
   it improves support/query efficiency rather than merely final NRMSE. On
   Coupled Duffing, median first support improves from 4.0 to 3.5 and
   median AUC-NRMSE improves from 250.07 to 150.52. On Forced Duffing, final
   support improves from 0.667 to 0.750 and median first support improves from
   6.5 to 4.0. On Drag, support improves from 0.833 to 0.917 and coefficient
   error drops from 0.14389 to 0.08908.

## 2. Query-Efficiency Statistics

Metrics:

| Metric | Direction | Meaning |
|---|---|---|
| `first_support_t` | lower is better | First query step where exact support is recovered; unrecovered runs count as `budget + 1` |
| `auc_nrmse` | lower is better | Area under clipped rollout-NRMSE curve |
| `auc_support` | higher is better | Area under exact-support recovery curve |

### TVQ+ Full vs Random

| System | Metric | TVQ Mean | Random Mean | Mean Improvement | Paired t p | Wilcoxon p |
|---|---|---:|---:|---:|---:|---:|
| Duffing | final NRMSE | 0.00223 | 0.03220 | 0.02997 | 0.0257 | 0.00049 |
| Duffing | AUC NRMSE | 62.90 | 121.67 | 58.77 | 0.00219 | 0.00098 |
| Duffing | first support | 1.42 | 2.42 | 1.00 | 0.00393 | 0.0137 |
| Duffing | AUC support | 3.08 | 2.08 | 1.00 | 0.00393 | 0.0137 |
| Forced Duffing | final NRMSE | 0.00101 | 0.00146 | 0.000447 | 0.0838 | 0.129 |
| Forced Duffing | AUC NRMSE | 71.08 | 105.15 | 34.07 | 0.158 | 0.0122 |
| Forced Duffing | first support | 5.67 | 5.42 | -0.25 | 0.837 | 0.860 |
| Coupled Duffing | final NRMSE | 0.00221 | 8.45477 | 8.45256 | 0.332 | 0.0269 |
| Coupled Duffing | first support | 3.92 | 5.33 | 1.42 | 0.0721 | 0.0703 |
| Coupled Duffing | coeff error | 0.00222 | 0.17740 | 0.17518 | 0.0512 | 0.00098 |
| Drag Projectile | final NRMSE | 0.04538 | 8.93165 | 8.88627 | 0.307 | 0.00146 |
| Drag Projectile | first support | 2.00 | 2.17 | 0.17 | 0.615 | 0.555 |

### TVQ+ Tuned vs Random

| System | Metric | Tuned Mean | Random Mean | Mean Improvement | Paired t p | Wilcoxon p |
|---|---:|---:|---:|---:|---:|---:|
| Duffing | final NRMSE | 0.00277 | 0.03220 | 0.02943 | 0.0266 | 0.00049 |
| Duffing | first support | 1.33 | 2.42 | 1.08 | 0.00062 | 0.00391 |
| Duffing | coeff error | 0.00278 | 0.01495 | 0.01216 | 0.0205 | 0.00146 |
| Forced Duffing | AUC NRMSE | 62.76 | 105.15 | 42.40 | 0.0505 | 0.00049 |
| Forced Duffing | first support | 4.25 | 5.42 | 1.17 | 0.284 | 0.312 |
| Coupled Duffing | final NRMSE | 0.00185 | 8.45477 | 8.45292 | 0.332 | 0.0210 |
| Coupled Duffing | first support | 3.58 | 5.33 | 1.75 | 0.0196 | 0.0254 |
| Coupled Duffing | AUC support | 2.92 | 1.42 | 1.50 | 0.0254 | 0.0273 |
| Drag Projectile | final NRMSE | 0.02536 | 8.93165 | 8.90629 | 0.305 | 0.00146 |
| Drag Projectile | first support | 1.83 | 2.17 | 0.33 | 0.339 | 0.354 |

### TVQ+ Full vs Fisher

| System | Main observation |
|---|---|
| Duffing | TVQ+ has lower coefficient error than Fisher, but Fisher reaches support slightly earlier. |
| Forced Duffing | TVQ+ and Fisher are nearly tied on final NRMSE; TVQ+ has higher final support rate. |
| Coupled Duffing | Fisher has slightly lower final NRMSE and coefficient error; both recover exact support in all seeds. |
| Drag Projectile | Fisher is clearly stronger in this validation setting. |

Statistical conclusion:

```text
TVQ+ is strongly better than random on Duffing and improves random on several
query-efficiency metrics. The tuned variant improves support and query-efficiency
relative to the original full objective in several systems, especially Coupled
and Forced Duffing. Against Fisher, the result is still system-dependent.
Fisher should remain a primary baseline, and TVQ+ should be presented as a
target-aware extension that improves random and sometimes improves Fisher-relevant
metrics, not as a universally dominant policy.
```

## 3. Representative Recovered Equations

### Duffing / TVQ+ Full / Seed 2

```text
dx/dt = 1*v
dv/dt = - 0.999*x - 0.1986*v - 0.4994*x^3
```

Ground truth:

```text
dx/dt = 1*v
dv/dt = - 1*x - 0.2*v - 0.5*x^3
```

### Forced Duffing / TVQ+ Full / Seed 11

```text
dx/dt = 1*v
dv/dt = - 0.9996*x - 0.1999*v + 0.25*c - 0.5009*x^3
dc/dt = - 1.199*s
ds/dt = 1.2*c
```

Ground truth:

```text
dx/dt = 1*v
dv/dt = - 1*x - 0.2*v + 0.25*c - 0.5*x^3
dc/dt = - 1.2*s
ds/dt = 1.2*c
```

### Coupled Forced Duffing / TVQ+ Full / Seed 9

```text
dx1/dt = 0.9996*v1
dv1/dt = - 1.218*x1 - 0.1507*v1 + 0.2196*x2 + 0.1788*c - 0.4507*x1^3
dx2/dt = 0.9993*v2
dv2/dt = 0.219*x1 - 1.471*x2 - 0.1809*v2 + 0.1407*s - 0.3484*x2^3
dc/dt = - 1.1*s
ds/dt = 1.1*c
```

### Quadratic Drag Projectile / TVQ+ Full / Seed 5

```text
dpx/dt = 1*vx
dpy/dt = 0.9999*vy
dvx/dt = - 0.1198*|v|vx
dvy/dt = - 9.811*1 - 0.1198*|v|vy
```

Ground truth:

```text
dpx/dt = vx
dpy/dt = vy
dvx/dt = -0.12*|v|vx
dvy/dt = -9.81 -0.12*|v|vy
```

## 4. Failure Example Worth Discussing

Random querying on Coupled Duffing can produce low rollout error while still
recovering the wrong symbolic support:

```text
dx1/dt = 1*v1
dv1/dt = - 1.23*x1 - 0.149*v1 + 0.2138*x2 + 0.1806*c
         - 0.3735*x1^3 + 0.1868*x2^3 + 0.3153*x1^2x2 + 0.4263*x1x2^2
dx2/dt = 1*v2
dv2/dt = 0.2181*x1 - 1.47*x2 - 0.1812*v2 + 0.1411*s
         - 0.07194*x1^2 - 0.08631*x2^2 - 0.1558*x1x2
         + 0.1961*x1^3 + 0.7145*x1^2x2 + 0.8684*x1x2^2
dc/dt = - 1.1*s
ds/dt = 1.099*c
```

This is a useful example for the paper because it shows why final rollout NRMSE
alone is insufficient for scientific law discovery. A model can predict a
target rollout well while inventing extra symbolic terms.

## 5. Recommended Paper Changes

Add a new ablation subsection:

```text
Component ablations show that EPIG and support discrimination are the most
important non-Fisher additions in the harder sparse-law settings. Removing EPIG
hurts Duffing, Forced Duffing, and Coupled Duffing. Removing support gain hurts
Coupled Duffing support recovery and coefficient error. MDL and verifier-risk
terms are less consistently beneficial under the present implementation, so we
treat them as regularizers rather than universal performance drivers.
```

Add a new equation-recovery table:

```text
Recovered equations should be shown for Duffing, Forced Duffing, Coupled
Duffing, and Drag Projectile, not only as metrics. This makes the paper look
like scientific law discovery rather than generic active learning.
```

Add a query-efficiency paragraph:

```text
Against random querying, TVQ+ significantly improves Duffing final NRMSE,
AUC-NRMSE, first support recovery, AUC support, and coefficient error. On
Coupled Duffing and Drag Projectile, TVQ+ improves random in final NRMSE by
Wilcoxon tests despite heavy-tailed failures. Against Fisher, results are
system-dependent, so Fisher remains a strong baseline rather than a strawman.
```

Most important caveat:

```text
The ablation confirms that the current TVQ+ objective is promising but not yet
fully tuned. A top-tier submission should present this honestly and avoid
claiming universal dominance over Fisher.
```

## 6. Implemented Model Improvement

I added `tvq_tuned` to both `run_tvq_validation_study.py` and the production
`acquisition.py` dispatcher. The default `tvq_plus` behavior is unchanged; the
tuned variant is available as an explicit policy.

Smoke command:

```powershell
.\.venv\Scripts\python.exe -B -c "from experiment_runner import run_experiment_matrix; run_experiment_matrix(systems=['duffing'], policies=['tvq_tuned','random'], seeds=1, budget=1, output_dir='final_result/tvq_tuned_policy_smoke')"
```

Recommended paper wording:

```text
Motivated by component ablations, we additionally evaluate a tuned TVQ variant
that reallocates weight from MDL/cost/risk toward EPIG, Fisher gain, and support
discrimination. This tuned variant improves query-efficiency and support
recovery in several systems, most notably Coupled and Forced Duffing, but still
does not uniformly dominate Fisher. We therefore report it as an ablation-driven
refinement rather than as a universally optimal acquisition.
```

Recommended next engineering step:

```text
Keep `tvq_plus` as the default policy and expose `tvq_tuned` as an explicit
query-efficiency variant. Before replacing the default, run a broader seed sweep
or a cross-system weight search. The current evidence supports it as a better
query-efficiency variant, but not as a universal replacement for TVQ+ full.
```
