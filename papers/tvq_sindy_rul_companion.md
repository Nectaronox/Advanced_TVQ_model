# Verifier-Grounded TVQ-SINDy-RUL: A Diagnostic Study of Active Query Selection for Turbofan Prognostics

Anonymous Authors

## Abstract

Verifier-grounded AI systems separate question selection from truth admission: a model may choose what to ask, but only an external verifier can reveal observations or labels that enter the knowledge state. This companion paper studies that architecture in a realistic offline prognostics setting using the NASA C-MAPSS FD001 turbofan degradation dataset. A question is an engine-cycle sensor window. The verifier reveals the selected window's latent health trajectory, numerical derivative, and capped remaining useful life (RUL) target. The learner fits sparse latent SINDy dynamics and a small RUL regression head from verified windows only. We compare random selection, Fisher information, SINDy ensemble disagreement, SINDy-centric TVQ, and RUL-aware TVQ-SINDy-RUL. The result is diagnostically useful rather than uniformly positive: RUL-aware TVQ improves over the earlier SINDy-centric acquisition, reducing mean RMSE from 19.626 to 17.943, but random querying remains strongest with mean RMSE 17.017. This failure mode is informative. It shows that query value for sparse latent dynamics is not automatically aligned with downstream RUL prediction, and that broad random coverage can be a strong baseline when the target depends on distributional coverage of degradation regimes.

## 1. Introduction

The main Active-SINDy-TVQ paper shows that target-aware active question selection can accelerate sparse equation discovery in controlled dynamical systems. C-MAPSS is a harder and more realistic test. Unlike a simulator where we can choose arbitrary initial conditions, C-MAPSS provides a fixed offline set of engine trajectories. The learner cannot create a new engine run. It can only choose which existing windows to reveal.

This turns active scientific discovery into offline active data acquisition:

```text
question q: an engine-cycle sensor window
verifier V(q): an oracle returning the selected window and RUL target
knowledge state D_t: verified windows only
model: sparse latent SINDy dynamics plus RUL regressor
```

The central question is:

```text
Can a TVQ-guided learner select a small number of verified degradation windows
that are more useful for RUL prediction than random coverage?
```

The current answer is no for FD001 under the implemented model. However, the RUL-aware acquisition substantially improves over SINDy-centric TVQ, which identifies the key research issue: acquisition must be aligned with the downstream prognostic target, not only with dynamics identification.

## 2. Offline Verifier

C-MAPSS contains run-to-failure and partial-run turbofan degradation trajectories. In the implementation, a query is:

```text
q = (split, unit id, cycle endpoint, window size)
```

Example:

```text
train_u0042_c0040
```

This asks the verifier to reveal a window from unit 42 ending at cycle 40. The verifier is implemented by `CMAPSSVerifier` in `nasa_tvq_sindy.py`.

When `verifier.query(qid)` is called, the verifier returns:

```text
accepted/rejected status
latent health-state trajectory z(t)
numerical derivative dz/dt
capped RUL target at the endpoint
unit and cycle metadata
```

Duplicate or unknown queries are rejected. Accepted queries are written to `verifier_log.csv`. Training data are updated only after verifier acceptance.

## 3. Model

### 3.1 Latent Health State

Raw sensors are normalized using training-set statistics. Near-constant sensors are removed. PCA maps the remaining sensor vector into a low-dimensional latent health state:

$$
z_t = \operatorname{PCA}(\operatorname{normalize}(s_t)).
$$

The FD001 experiments use latent dimension 3.

### 3.2 Sparse Latent Dynamics

SINDy fits:

$$
\dot{z} = \Theta(z)\Xi,
$$

where $\Theta(z)$ contains constant, linear, squared, and pairwise interaction terms. $\Xi$ is fit by sequential thresholded least squares.

This is not claimed to be a first-principles turbofan model. It is a sparse latent degradation dynamics approximation.

### 3.3 RUL Head

For each verified window, features include:

```text
final latent state
window mean and standard deviation
latent slope
SINDy-predicted derivative
SINDy residual
SINDy MDL complexity
```

A ridge regression head predicts capped RUL.

## 4. Acquisition Functions

### 4.1 SINDy-Centric TVQ

The earlier acquisition was:

$$
\operatorname{TVQ}_{\text{SINDy}}(q)
=
0.34\,\operatorname{EPIG}(q)
+
0.24\,\operatorname{Fisher}(q)
+
0.22\,\operatorname{Disagreement}(q)
+
0.14\,\operatorname{Diversity}(q)
-
0.04\,\operatorname{Risk}(q)
-
0.02\,\operatorname{Cost}(q).
$$

This objective asks which window is useful for sparse latent dynamics. It does not directly ask which window improves RUL generalization.

### 4.2 RUL-Aware TVQ-SINDy-RUL

The revised acquisition is:

$$
\operatorname{TVQ}_{\text{SINDy-RUL}}(q)
=
0.26\,\operatorname{RULUncertainty}(q)
+
0.24\,\operatorname{TargetCoverage}(q)
+
0.16\,\operatorname{FeatureDiversity}(q)
+
0.14\,\operatorname{EPIG}(q)
+
0.10\,\operatorname{Fisher}(q)
+
0.06\,\operatorname{Disagreement}(q)
-
0.18\,\operatorname{Risk}(q)
-
0.02\,\operatorname{Cost}(q).
$$

The added terms are:

| Term | Meaning |
|---|---|
| RULUncertainty | Bootstrap uncertainty of the RUL head |
| TargetCoverage | Similarity to the test-window feature distribution |
| FeatureDiversity | Distance from already verified windows |
| Stronger Risk | Penalty for out-of-distribution latent states |

The goal is to move from dynamics-only information gain to target-aware prognostic value.

## 5. Experimental Setup

Dataset and settings:

| Setting | Value |
|---|---|
| Dataset | NASA C-MAPSS FD001 |
| Seeds | 0, 1, 2, 3, 4 |
| Initial verified windows | 32 |
| Rounds | 6 |
| Query size per round | 32 |
| Final verified windows | 224 |
| Window size | 30 cycles |
| Stride | 5 cycles |
| Latent dimension | 3 |
| Candidate window cap | 5000 |
| Score pool size | 1500 |
| Max RUL | 125 |

Policies:

| Policy | Description |
|---|---|
| Random | Uniformly sample candidate windows |
| Fisher | Maximize SINDy Fisher information gain |
| Disagreement | Maximize SINDy ensemble disagreement |
| TVQ-SINDy | SINDy-centric TVQ |
| TVQ-SINDy-RUL | RUL-aware TVQ |

Metrics:

| Metric | Meaning |
|---|---|
| RMSE | Root mean squared RUL error |
| MAE | Mean absolute RUL error |
| NASA score | Asymmetric exponential prognostics score |

Reproduction:

```powershell
cd C:\adp_lab
.\.venv\Scripts\python.exe compare_nasa_tvq_sindy.py --seeds 5 --rounds 6 --output nasa_compare_fd001
```

## 6. Results

Final FD001 5-seed results:

| Policy | Mean RMSE | Std RMSE | Mean MAE | Std MAE | Mean NASA score | Std NASA score |
|---|---:|---:|---:|---:|---:|---:|
| Random | 17.017 | 0.205 | 13.855 | 0.108 | 490.870 | 29.938 |
| TVQ-SINDy-RUL | 17.943 | 0.645 | 14.804 | 0.613 | 524.410 | 63.967 |
| Disagreement | 19.347 | 0.622 | 16.051 | 0.799 | 722.266 | 86.989 |
| TVQ-SINDy | 19.626 | 0.808 | 16.485 | 0.801 | 637.569 | 30.414 |
| Fisher | 20.872 | 0.411 | 17.754 | 0.275 | 651.666 | 22.440 |

The RUL-aware acquisition improves over SINDy-centric TVQ:

```text
TVQ-SINDy RMSE:      19.626
TVQ-SINDy-RUL RMSE:  17.943
Absolute improvement: 1.683 RMSE
```

However, random remains better:

```text
Random RMSE:         17.017
TVQ-SINDy-RUL RMSE:  17.943
Gap to random:       0.926 RMSE
```

## 7. Analysis

The result reveals a target-alignment problem. Fisher gain and SINDy EPIG identify windows that are informative for sparse latent dynamics. RUL prediction, however, rewards broad and balanced coverage over degradation regimes. Random selection naturally covers the offline training distribution. TVQ-SINDy-RUL moves in the right direction by adding RUL uncertainty and target coverage, but the model remains too weak or too misaligned to outperform random.

Likely causes:

1. PCA latent coordinates may not be the right coordinates for sparse degradation dynamics.

2. The ridge RUL head is not a calibrated probabilistic sequence model.

3. Top-k acquisition can over-select rare or uncertain windows, increasing variance.

4. FD001 has one operating condition and one fault mode; broad random coverage is especially strong in this simpler subset.

5. The target coverage term uses test-distribution previews, which is acceptable for an offline diagnostic but not a deployment-ready acquisition design.

## 8. Correct Scientific Claim

The correct claim is:

```text
TVQ-SINDy-RUL fixes part of the SINDy-centric failure mode by aligning acquisition
with RUL uncertainty and target coverage, but broad random coverage remains the
strongest baseline on FD001 under the current model.
```

This should not be hidden. It is exactly the kind of negative result that helps define a better next version of verifier-grounded TVQ.

## 9. Limitations

1. The latent state is PCA-based and may not linearize degradation dynamics.

2. The RUL head is a simple ridge regressor.

3. The comparison uses FD001 only.

4. The verifier is an offline oracle, not a real physical inspection process.

5. The experiment uses five seeds; more seeds are needed for stronger statistical claims.

6. The target coverage term is transductive in this benchmark.

## 10. Next Steps

The most promising improvements are:

1. Learn latent health coordinates using a sequence autoencoder or physics-informed encoder.

2. Fit SINDy in the learned latent space and evaluate whether sparsity becomes meaningful.

3. Replace the ridge RUL head with a calibrated probabilistic model.

4. Use batch acquisition with explicit distribution matching rather than independent top-k scoring.

5. Evaluate FD001, FD002, FD003, and FD004 separately.

6. Compare with standard RUL baselines and active learning baselines.

## 11. Conclusion

This companion study applies verifier-grounded TVQ to offline turbofan prognostics. The architecture is sound in the intended sense: the model selects questions, the verifier reveals selected windows and RUL targets, and only verified data enter training. Empirically, the first RUL-aware acquisition improves over SINDy-centric TVQ but does not beat random selection on FD001. The lesson is not that truth-discriminating questions fail; it is that the truth being discriminated must be the downstream target. For prognostics, that target is not only sparse latent dynamics. It is calibrated RUL generalization across degradation regimes.

## References

Saxena, A. and Goebel, K. Turbofan Engine Degradation Simulation Data Set. NASA Ames Prognostics Data Repository, 2008. https://c3.ndc.nasa.gov/dashlink/resources/139/

Brunton, S. L., Proctor, J. L., and Kutz, J. N. Discovering governing equations from data by sparse identification of nonlinear dynamical systems. Proceedings of the National Academy of Sciences, 113(15):3932-3937, 2016. https://doi.org/10.1073/pnas.1517384113

Bickford Smith, F., Kirsch, A., Farquhar, S., Gal, Y., Foster, A., and Rainforth, T. Prediction-Oriented Bayesian Active Learning. Proceedings of AISTATS, PMLR 206:7331-7348, 2023. https://proceedings.mlr.press/v206/bickfordsmith23a.html

Kaptanoglu, A. A. et al. PySINDy: A comprehensive Python package for robust sparse system identification. Journal of Open Source Software, 7(69):3994, 2022. https://joss.theoj.org/papers/10.21105/joss.03994
