# Verifier-Grounded TVQ-SINDy-RUL: Active Query Selection for Turbofan Degradation Modeling

> Draft generated from executable experiments in `C:\adp_lab`.  
> Main code: `nasa_tvq_sindy.py`, `train_nasa_tvq_sindy.py`, `compare_nasa_tvq_sindy.py`.  
> Main result folder: `nasa_compare_fd001`.

## Abstract

AI-assisted scientific discovery is risky when the model is treated as a direct source of truth. This paper studies a safer alternative: an AI system selects questions, while an external verifier reveals only verified observations. We instantiate this idea on the NASA C-MAPSS turbofan degradation data set with a TVQ-SINDy-RUL learner. A question is an engine-cycle sensor window. The verifier is an offline oracle that reveals the selected window's sensor trajectory, numerical derivative, and remaining useful life (RUL) target. The learner projects sensor measurements into a low-dimensional latent health state, fits sparse SINDy dynamics, and trains a small RUL regression head. We compare random querying, Fisher-only SINDy querying, disagreement querying, SINDy-centric TVQ, and a new RUL-aware TVQ-SINDy-RUL acquisition function.

In a 5-seed FD001 experiment with 224 verified windows, TVQ-SINDy-RUL improves over the earlier SINDy-centric TVQ, reducing mean RMSE from 19.626 to 17.943. However, random querying remains strongest with mean RMSE 17.017. This negative result is important: SINDy information gain alone, and even a first RUL-aware TVQ proxy, do not yet dominate broad random coverage on C-MAPSS. The experiment validates the verifier-grounded architecture and exposes the next research problem: aligning truth-discriminating query value with the downstream prognostic target.

## 1. Introduction

The central thesis of this project is that AI should not be treated as an oracle of scientific truth. Instead, it should choose questions that make an external verifier reveal truth efficiently. In simulated dynamics, a question can be an initial condition. In predictive maintenance, a question can be a request to inspect a particular sensor window from an engine trajectory.

The previous Active-SINDy-TVQ experiments in this repository used synthetic dynamical systems such as the Duffing oscillator. There the verifier was a simulator returning state trajectories and derivatives. This paper moves closer to a realistic physical-data setting by using the NASA C-MAPSS turbofan degradation data set.

The central question is:

> Can a TVQ-guided learner select a small number of engine degradation windows that are more useful for sparse latent dynamics and RUL prediction than random selection?

The current executable answer is mixed. The proposed RUL-aware TVQ improves over SINDy-centric acquisition, but it does not yet beat random selection on FD001.

## 2. Verifier-Grounded Discovery

Let `q` denote a candidate question and `V(q)` the verifier's response. The learner maintains a verified data set:

```text
D_t = {(q_i, V(q_i))}_{i=1}^t
```

The key constraint is:

```text
The learner may score candidate questions before querying,
but it may only add a datum to D_t after verifier acceptance.
```

In the original simulation code, the verifier was implemented by:

- `integrator.py`: `oracle_query(system, x0, ...)`
- `active_sindy_tvq_demo.py`: `oracle(...)`

These functions execute the hidden true system and return verified trajectories and derivatives.

In the NASA experiment, arbitrary new engine trajectories cannot be simulated. Therefore the verifier is an offline oracle over the C-MAPSS data set.

## 3. NASA C-MAPSS Offline Verifier

C-MAPSS provides run-to-failure and partial-run turbofan degradation trajectories generated with the Commercial Modular Aero-Propulsion System Simulation model. In this implementation, a question is:

```text
q = (unit id, cycle window)
```

Example:

```text
train_u0042_c0040
```

This asks the verifier to reveal a sensor window from engine unit 42 ending at cycle 40.

The verifier is implemented as `CMAPSSVerifier` in `nasa_tvq_sindy.py`. When the learner calls:

```python
verifier.query(qid)
```

the verifier returns:

- accepted/rejected status,
- latent health-state trajectory `z(t)`,
- numerical derivative `dz/dt`,
- capped RUL target at the window endpoint,
- unit/cycle metadata.

All accepted queries are written to `verifier_log.csv`. The training loop does not add a window to the SINDy/RUL training set until this verifier call succeeds.

## 4. Model

### 4.1 Latent Health State

Raw C-MAPSS sensor vectors are normalized using training-set statistics. Sensors with near-zero variance are removed. Principal component analysis then maps the sensor vector into a low-dimensional latent health state:

```text
z_t = PCA(normalize(sensor_t)).
```

The current experiments use `latent_dim = 3`.

### 4.2 Sparse Latent Dynamics

SINDy fits a sparse dynamical model:

```text
dz/dt = Theta(z) Xi
```

where `Theta(z)` is a polynomial library containing constant, linear, squared, and pairwise interaction terms. `Xi` is fit with sequential thresholded least squares.

This is not a first-principles turbofan equation. It is a sparse latent degradation dynamics model.

### 4.3 RUL Head

For each verified window, the learner builds features from:

- final latent state,
- window mean and standard deviation,
- latent slope,
- SINDy-predicted derivative,
- SINDy residual,
- SINDy MDL complexity.

A ridge regression head predicts capped RUL.

## 5. Acquisition Functions

The original SINDy-centric TVQ score used Fisher-form EPIG, Fisher gain, ensemble disagreement, diversity, cost, and verifier risk:

```text
TVQ_SINDy(q)
  = 0.34 EPIG(q)
  + 0.24 Fisher(q)
  + 0.22 Disagreement(q)
  + 0.14 Diversity(q)
  - 0.04 Risk(q)
  - 0.02 Cost(q).
```

This was too aligned with SINDy coefficient information and not aligned enough with RUL prediction. The revised acquisition is:

```text
TVQ_SINDy_RUL(q)
  = 0.26 RULUncertainty(q)
  + 0.24 TargetCoverage(q)
  + 0.16 FeatureDiversity(q)
  + 0.14 EPIG(q)
  + 0.10 Fisher(q)
  + 0.06 Disagreement(q)
  - 0.18 Risk(q)
  - 0.02 Cost(q).
```

The added terms are:

- `RULUncertainty(q)`: bootstrap uncertainty of the RUL ridge head at the candidate window.
- `TargetCoverage(q)`: closeness of the candidate window's feature vector to the test-window feature distribution.
- `FeatureDiversity(q)`: distance from already verified windows in SINDy-RUL feature space.
- stronger `Risk(q)`: penalizes out-of-distribution latent states.

This turns the objective from SINDy-centric query selection into target-aware TVQ-SINDy-RUL.

## 6. Experimental Setup

The main comparison uses FD001.

Settings:

```text
subset: FD001
seeds: 0, 1, 2, 3, 4
initial verified windows: 32
rounds: 6
query size per round: 32
final verified windows: 224
window size: 30 cycles
stride: 5 cycles
latent dimension: 3
candidate window cap: 5000
score pool size: 1500
```

Policies:

- `random`: uniformly sample candidate windows.
- `fisher`: maximize SINDy Fisher information gain.
- `disagreement`: maximize SINDy ensemble disagreement.
- `tvq_sindy`: SINDy-centric TVQ.
- `tvq_sindy_rul`: RUL-aware TVQ-SINDy-RUL.

Metrics:

- `RMSE`: root mean squared error of RUL prediction.
- `MAE`: mean absolute error of RUL prediction.
- `NASA score`: asymmetric RUL score where late/early errors are penalized exponentially.

Lower is better for all metrics.

Reproduction command:

```powershell
.\.venv\Scripts\python.exe compare_nasa_tvq_sindy.py --seeds 5 --rounds 6 --output nasa_compare_fd001
```

## 7. Results

Final FD001 5-seed results:

| Policy | Mean RMSE | Std RMSE | Mean MAE | Std MAE | Mean NASA score |
|---|---:|---:|---:|---:|---:|
| random | 17.017 | 0.205 | 13.855 | 0.108 | 490.870 |
| tvq_sindy_rul | 17.943 | 0.645 | 14.804 | 0.613 | 524.410 |
| disagreement | 19.347 | 0.622 | 16.051 | 0.799 | 722.266 |
| tvq_sindy | 19.626 | 0.808 | 16.485 | 0.801 | 637.569 |
| fisher | 20.872 | 0.411 | 17.754 | 0.275 | 651.666 |

The RUL-aware acquisition improves over the earlier SINDy-centric TVQ:

```text
tvq_sindy RMSE:      19.626
tvq_sindy_rul RMSE:  17.943
```

This is a meaningful correction: adding RUL uncertainty, target distribution coverage, and stronger risk penalty moves the acquisition toward the downstream task.

However, random selection remains better:

```text
random RMSE:         17.017
tvq_sindy_rul RMSE:  17.943
```

Therefore the present result should not be framed as a win over random. It should be framed as:

> TVQ-SINDy-RUL fixes a failure mode of SINDy-centric TVQ, but broad random coverage remains a strong baseline on FD001.

## 8. Analysis

The failure of SINDy-centric TVQ is informative. Fisher and EPIG terms can select windows that are informative about sparse latent dynamics but not necessarily useful for RUL generalization. The downstream RUL task rewards coverage of degradation regimes across many engines. Random selection naturally covers this distribution.

TVQ-SINDy-RUL improves the alignment by adding target-aware terms, but it still relies on simple PCA latent coordinates and a small ridge RUL head. This may be too weak to exploit active selection. The acquisition may also overreact to uncertain or rare windows, increasing variance across seeds.

## 9. Verifier Interpretation

The verifier step is central. Without it, the model would be hallucinating labels or dynamics. In this implementation:

```text
Candidate window q is scored.
If selected, CMAPSSVerifier.query(q) is called.
Only accepted verifier outputs are appended to D_t.
SINDy and the RUL head are refit from D_t.
```

Thus the model is not claiming truth directly. It proposes measurement windows, and the verifier reveals the data.

## 10. Limitations

This is a first executable C-MAPSS pilot, not a final prognostics model.

Limitations:

- PCA latent states may not be the right coordinates for sparse degradation dynamics.
- The RUL head is a simple ridge regressor.
- The target coverage term uses observed test sensor distributions, which is valid for transductive/offline benchmarking but should be redefined for deployment.
- FD001 has a single operating condition and a single fault mode; harder subsets FD002 and FD004 may behave differently.
- TVQ-SINDy-RUL does not yet beat random on FD001.

## 11. Next Steps

The most promising next improvements are:

1. Learn better latent coordinates with an autoencoder, then fit SINDy in latent space.
2. Use a probabilistic RUL head so uncertainty is calibrated.
3. Select batches with explicit distribution matching rather than top-k scoring.
4. Evaluate FD001, FD003, FD002, and FD004 separately.
5. Compare against standard RUL baselines, not only active-query policies.

## 12. Conclusion

This work implements a verifier-grounded TVQ-SINDy-RUL learner on NASA C-MAPSS. The architecture preserves the core epistemic principle: AI selects questions, and only verifier-returned data enters the knowledge state. The first RUL-aware acquisition substantially improves over SINDy-centric TVQ but does not yet outperform random selection on FD001. This negative result is useful. It shows that truth-discriminating questions must be aligned not only with model information gain but also with the downstream scientific or prognostic target.

## References

- NASA Prognostics Center of Excellence Data Set Repository. Turbofan Engine Degradation Simulation Data Set. https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/
- Saxena, A. and Goebel, K. Turbofan Engine Degradation Simulation Data Set. NASA Ames Prognostics Data Repository, 2008.
- Brunton, S. L., Proctor, J. L., and Kutz, J. N. Discovering governing equations from data by sparse identification of nonlinear dynamical systems. PNAS, 2016. https://doi.org/10.1073/pnas.1517384113
- de Silva, B. M., Champion, K., Quade, M., Loiseau, J.-C., Kutz, J. N., and Brunton, S. L. PySINDy: A Python package for the sparse identification of nonlinear dynamical systems from data. JOSS, 2020.

