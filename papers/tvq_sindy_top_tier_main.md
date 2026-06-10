# Truth-Discriminating Questions: Verifier-Grounded Active Discovery of Sparse Scientific Laws

Anonymous Authors

## Abstract

AI systems are increasingly used to assist scientific discovery, but treating a model as a direct source of scientific truth creates a brittle loop: the model can propose hypotheses, explanations, code, and papers without any guarantee that these artifacts are grounded in an external truth source. This paper studies a narrower and safer role for AI: selecting questions that make an external verifier reveal truth efficiently. We formalize this idea as truth-discriminating question selection. A learner maintains only verifier-accepted knowledge, scores candidate questions by their expected value for discriminating sparse scientific laws, and updates its state only after a simulator, measurement oracle, data oracle, or proof kernel returns a verified answer. We instantiate the framework as Active-SINDy-TVQ, where questions are experimental initial conditions and answers are verified trajectories for sparse nonlinear dynamics discovery. The acquisition function, TVQ+, combines Fisher-form expected predictive information gain, D-optimal information gain, sparse-support discrimination, MDL compression, cost, and verifier risk. A Lean 4 formalization verifies the central soundness invariant: if the verifier is sound, adding only verifier-accepted statements preserves truth of the knowledge state, independent of the query policy. Across four dynamical-system benchmarks with 12 seeds each, TVQ+ reduces median rollout error relative to random querying and improves final support recovery on the harder forced, coupled, and drag systems. On the noisy quadratic-drag system, TVQ+ recovers exact support in 100% of seeds at budget 2, compared with 33.3% for random. We also report two boundary tests: a C-MAPSS turbofan RUL experiment where the current RUL-aware TVQ improves over SINDy-centric TVQ but does not beat random coverage, and a small MNIST active-labeling sanity check. The results support verifier-grounded question selection as a practical architecture for AI-assisted scientific discovery while clarifying where better target alignment is still needed.

## 1. Introduction

AI-assisted science often asks a generative model to produce a hypothesis, equation, proof sketch, experimental design, or explanation. This is useful, but it conflates two roles: proposing possibilities and certifying truth. In scientific workflows, truth is normally certified by something outside the proposer: an experiment, a simulator, a measurement device, a dataset label, a proof checker, or a trusted domain-specific oracle.

This paper proposes to make that separation explicit. The AI system should not be treated as a truth oracle. It should be treated as a question selector. At round $t$, the learner has a verified state $D_t$. It may score many possible questions $q$, such as an initial condition, control input, sensor window, or lemma. Once it chooses a question, an external verifier $\mathcal{V}$ returns an answer $Y_q$. Only the verifier output is allowed to enter the knowledge state.

Our main claim is:

> The safest high-leverage role for AI in scientific discovery is to choose questions that make external verifiers discriminate among candidate truths efficiently.

We study this claim in sparse equation discovery. SINDy identifies governing equations by fitting a sparse linear combination of candidate nonlinear terms. Its success depends strongly on the data collected: low-amplitude observations may hide nonlinear terms, while targeted interventions can expose them. This makes SINDy a natural testbed for truth-discriminating questions. The question is not "what equation should the AI write down?" but "which experiment should be run next so that the verifier returns data that separates the plausible equations?"

We introduce Active-SINDy-TVQ. The learner maintains a sparse dynamics posterior through an ensemble of SINDy fits, scores candidate initial conditions using TVQ+, queries an oracle trajectory verifier, and refits only from verified data. The method is evaluated on four systems: Duffing, forced Duffing, coupled forced Duffing, and a noisy quadratic-drag projectile. We also formalize the verifier-grounded update in Lean 4.

### Contributions

1. We formulate verifier-grounded truth-discriminating question selection as a closed-loop architecture for scientific discovery.

2. We derive a practical TVQ+ acquisition function for active sparse equation discovery, combining target-predictive information, Fisher information, support discrimination, MDL compression, cost, and verifier risk.

3. We implement Active-SINDy-TVQ and evaluate it on four nonlinear dynamical systems. TVQ+ improves final median rollout NRMSE relative to random querying in all four systems and improves exact support recovery in the harder systems.

4. We provide a Lean 4 proof skeleton showing that verifier-grounded knowledge updates preserve soundness when the verifier is sound. This guarantee is independent of whether the query policy is TVQ, random, or any other strategy.

5. We report boundary experiments on C-MAPSS RUL prediction and MNIST active labeling. These results clarify that TVQ must be aligned with the downstream target, not merely with model-information gain.

## 2. Problem Setting

Let $q \in \mathcal{Q}$ be a candidate question. In physical discovery, $q$ may be an experimental condition:

$$
q = (\mathbf{x}_0, \mathbf{u}_{0:T}, T, \Delta t, \mathcal{M}),
$$

where $\mathbf{x}_0$ is an initial condition, $\mathbf{u}_{0:T}$ is a control sequence, $T$ is the horizon, $\Delta t$ is the sampling interval, and $\mathcal{M}$ is a measurement set. A verifier $\mathcal{V}$ returns an answer:

$$
Y_q = \mathcal{V}(q).
$$

The verified dataset after $t$ rounds is:

$$
D_t = \{(q_i, Y_{q_i})\}_{i=1}^t.
$$

The learner may use a model to score questions before querying, but it may not add unverified claims to $D_t$ or to the knowledge state $\mathcal{K}_t$.

### Sparse Dynamics

We assume a dynamical system:

$$
\dot{\mathbf{x}}(t) =
\mathbf{f}(\mathbf{x}(t), \mathbf{u}(t)) + \boldsymbol{\varepsilon}(t).
$$

SINDy represents the derivative as a sparse linear combination of library terms:

$$
\dot{\mathbf{X}} = \Theta(\mathbf{X}, \mathbf{U})\Xi + E.
$$

Here $\Theta$ is a library of candidate functions and $\Xi$ is a sparse coefficient matrix. The question-selection problem is:

$$
q_t = \arg\max_{q \in \mathcal{Q}_t} a_t(q; D_t),
$$

where $a_t$ should favor questions whose verified answers most rapidly identify the sparse law that matters for target prediction.

## 3. Verifier-Grounded Soundness

Let $\mathcal{T}$ be the set of true statements. A verifier is sound if:

$$
\mathcal{V}(s)=1 \Rightarrow s \in \mathcal{T}.
$$

The knowledge state is updated only by verifier acceptance:

$$
\mathcal{K}_{t+1}
=
\mathcal{K}_t
\cup
\{s_t : \mathcal{V}(s_t)=1\}.
$$

Then if $\mathcal{K}_0 \subseteq \mathcal{T}$ and $\mathcal{V}$ is sound:

$$
\forall t,\quad \mathcal{K}_t \subseteq \mathcal{T}.
$$

This theorem is intentionally modest. It does not prove that TVQ is empirically optimal. It proves that the query proposer and the truth-admission mechanism are separated. A model may propose a bad question or a bad hypothesis, but rejected or unverifiable claims do not become knowledge.

The Lean 4 project in `TruthVerifier` verifies this invariant. The checked files are:

| File | Verified content |
|---|---|
| `TruthVerifier/Basic.lean` | Sound verifier definition, one-step update, multi-step soundness, monotonicity |
| `TruthVerifier/Convergence.lean` | Finite hypothesis filtering does not increase hypothesis-set size |
| `TruthVerifier/TVQ.lean` | TVQ-selected queries preserve soundness because updates still pass through the verifier |

The verified build command was:

```powershell
cd C:\adp_lab\TruthVerifier
lake build
```

The recorded status in `final_result/lean_verification.csv` is `success`.

## 4. TVQ+ Acquisition for Active-SINDy

Let $\theta = \operatorname{vec}(\Xi)$ be the vector of SINDy coefficients. We use a local Gaussian approximation:

$$
p(\theta \mid D_t) \approx \mathcal{N}(\hat{\theta}_t, F_t^{-1}),
$$

where $F_t$ is the current Fisher information matrix. A candidate question $q$ produces a predicted trajectory and a corresponding information matrix $U_q$. A target rollout $T$ similarly defines $U_T$.

### Fisher-Form EPIG

Expected predictive information gain asks how much observing $Y_q$ would reduce uncertainty about a target prediction $Y_T$:

$$
\operatorname{EPIG}_t(q) = I(Y_q;Y_T \mid D_t,q).
$$

Under the local linear-Gaussian approximation used here:

$$
\operatorname{EPIG}^{F}_t(q;T)
=
\frac{1}{2}
\left[
\log |F_t + U_T|
+
\log |F_t + U_q|
-
\log |F_t|
-
\log |F_t + U_q + U_T|
\right].
$$

This term rewards questions that excite coefficient directions that matter for target prediction, rather than directions that merely reduce parameter uncertainty.

### D-Optimal Fisher Gain

We also include the standard D-optimal gain:

$$
\Delta_F(q)
=
\frac{1}{2}
\left[
\log |F_t + U_q| - \log |F_t|
\right].
$$

### Support and MDL Terms

An ensemble of bootstrap SINDy fits gives support inclusion probabilities $p_{j,k}$ for term $j$ in output dimension $k$. Support entropy is:

$$
H(S_t) =
-\sum_{j,k}
\left[
p_{j,k}\log p_{j,k}
+
(1-p_{j,k})\log(1-p_{j,k})
\right].
$$

The support information gain proxy is the expected reduction in this entropy after augmenting the data with the candidate trajectory. We also use an MDL proxy:

$$
L(\Xi) = \#\{(j,k): |\Xi_{j,k}| > \tau\},
$$

with the MDL gain:

$$
\Delta \operatorname{MDL}_t(q)
=
L(\hat{\Xi}_t)
-
L(\hat{\Xi}_{t+1}(q)).
$$

### Full Objective

The implemented TVQ+ objective is:

$$
\operatorname{TVQ}^{+}_t(q)
=
\lambda_T \operatorname{EPIG}^{F}_t(q;T)
+
\lambda_F \Delta_F(q)
+
\lambda_S I(Y_q;S^\star\mid D_t)
+
\lambda_M \Delta\operatorname{MDL}_t(q)
-
\lambda_C C(q)
-
\lambda_U U_{\mathcal{V}}(q).
$$

In the implementation, all score components are robustly normalized across the candidate pool before combination. The verifier-risk penalty discourages questions whose predicted trajectories diverge or leave the stable region.

## 5. Algorithm

```text
Algorithm 1: Active-SINDy-TVQ

Input:
  initial verified data D_0
  candidate-question generator Q_t
  verifier V
  SINDy library Theta
  query budget B

for t = 0, ..., B-1 do
  Fit ensemble SINDy models on D_t.
  Estimate coefficient posterior, support probabilities, and MDL.
  Generate candidate questions Q_t.
  For each q in Q_t:
    Predict a local probe trajectory from the current model.
    Compute Fisher EPIG, Fisher gain, support gain, MDL gain,
    query cost, and verifier risk.
  Select q_t = argmax_q TVQ+(q).
  Query the verifier: Y_t = V(q_t).
  If accepted:
    D_{t+1} = D_t union {(q_t, Y_t)}.
  Else:
    D_{t+1} = D_t.
end for

Return final sparse equation and evaluation metrics.
```

## 6. Experiments

### Systems

We evaluate on four nonlinear dynamical systems:

| System | Noise | Budget | Seeds | True active terms |
|---|---:|---:|---:|---:|
| Duffing oscillator | 0.01 | 4 | 12 | 4 |
| Forced Duffing | 0.01 | 8 | 12 | 7 |
| Coupled forced Duffing | 0.01 | 6 | 12 | 14 |
| Quadratic drag projectile | 0.05 | 2 | 12 | 5 |

The quadratic-drag run uses a harder noisy setting, $\sigma=0.05$.

### Baselines

We compare:

| Policy | Description |
|---|---|
| Random | Uniformly sample a candidate question |
| Fisher | Maximize D-optimal Fisher information gain |
| TVQ+ | Maximize the combined target-predictive, support, MDL, cost, and risk objective |

### Metrics

We report:

| Metric | Meaning |
|---|---|
| Median NRMSE | Median normalized rollout error on target trajectories |
| Support | Exact support recovery rate across seeds |
| F1 | Mean support F1 score |
| Coeff Err | Mean coefficient error |
| Terms | Mean number of discovered active terms |

All reported dynamics numbers are produced from existing artifacts in `final_result/csv` and re-aggregated in `final_result/system_comparison_summary`.

## 7. Main Results

### TVQ+ Final Performance

| System | Noise | Budget | Seeds | Median NRMSE | Support | F1 | Coeff Err | Terms | True Terms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Duffing oscillator | 0.0100 | 4 | 12 | 0.00283 | 1.0000 | 1.0000 | 0.00413 | 4.0000 | 4 |
| Forced Duffing | 0.0100 | 8 | 12 | 0.00101 | 0.7500 | 0.9559 | 0.0505 | 7.7500 | 7 |
| Coupled forced Duffing | 0.0100 | 6 | 12 | 0.00136 | 1.0000 | 1.0000 | 0.00194 | 14.0000 | 14 |
| Quadratic drag projectile | 0.0500 | 2 | 12 | 0.000806 | 1.0000 | 1.0000 | 0.000431 | 5.0000 | 5 |

TVQ+ recovers exact support in all seeds for Duffing, coupled forced Duffing, and the noisy drag projectile. Forced Duffing remains harder: TVQ+ reaches 75.0% exact support recovery, compared with 66.7% for Fisher and 25.0% for random.

### Final Performance by Policy

| System | Policy | Median NRMSE | Support | F1 | Coeff Err | Terms |
|---|---|---:|---:|---:|---:|---:|
| Duffing oscillator | Random | 0.00965 | 1.0000 | 1.0000 | 0.0222 | 4.0000 |
| Duffing oscillator | Fisher | 0.00308 | 1.0000 | 1.0000 | 0.00534 | 4.0000 |
| Duffing oscillator | TVQ+ | 0.00283 | 1.0000 | 1.0000 | 0.00413 | 4.0000 |
| Forced Duffing | Random | 0.00223 | 0.2500 | 0.8471 | 0.0979 | 9.7500 |
| Forced Duffing | Fisher | 0.00109 | 0.6667 | 0.9455 | 0.0558 | 7.9167 |
| Forced Duffing | TVQ+ | 0.00101 | 0.7500 | 0.9559 | 0.0505 | 7.7500 |
| Coupled forced Duffing | Random | 0.00287 | 0.7500 | 0.9674 | 0.1284 | 14.6667 |
| Coupled forced Duffing | Fisher | 0.00157 | 1.0000 | 1.0000 | 0.00201 | 14.0000 |
| Coupled forced Duffing | TVQ+ | 0.00136 | 1.0000 | 1.0000 | 0.00194 | 14.0000 |
| Quadratic drag projectile | Random | 1.0976 | 0.3333 | 0.7605 | 0.0530 | 6.5000 |
| Quadratic drag projectile | Fisher | 0.000664 | 0.8333 | 0.9322 | 0.3248 | 5.5833 |
| Quadratic drag projectile | TVQ+ | 0.000806 | 1.0000 | 1.0000 | 0.000431 | 5.0000 |

TVQ+ is not uniformly best on every metric. Fisher has the lowest drag-projectile median NRMSE, but its support recovery and coefficient error are worse. TVQ+ gives the cleanest symbolic recovery in that setting.

### TVQ+ vs Random at Final Budget

| System | TVQ NRMSE | Random NRMSE | TVQ/Random NRMSE | TVQ Support | Random Support | Support Gain | TVQ Coeff Err | Random Coeff Err |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Duffing oscillator | 0.00283 | 0.00965 | 0.2935 | 1.0000 | 1.0000 | 0.0000 | 0.00413 | 0.0222 |
| Forced Duffing | 0.00101 | 0.00223 | 0.4524 | 0.7500 | 0.2500 | 0.5000 | 0.0505 | 0.0979 |
| Coupled forced Duffing | 0.00136 | 0.00287 | 0.4747 | 1.0000 | 0.7500 | 0.2500 | 0.00194 | 0.1284 |
| Quadratic drag projectile | 0.000806 | 1.0976 | 0.000734 | 1.0000 | 0.3333 | 0.6667 | 0.000431 | 0.0530 |

Across all four systems, TVQ+ improves median NRMSE relative to random and reduces coefficient error. The support gains are most visible on the harder forced, coupled, and noisy drag systems.

### Component Ablation and Tuned TVQ+

We additionally ran a component ablation study with 12 seeds per system. The study removes one TVQ+ component at a time and evaluates a tuned variant that reallocates weight from MDL, cost, and verifier risk toward EPIG, Fisher gain, and support discrimination:

$$
(\lambda_T,\lambda_F,\lambda_S,\lambda_M,\lambda_C,\lambda_U)
=
(0.38,0.36,0.20,0.03,0.02,0.01).
$$

The ablation supports two conclusions. First, EPIG and support discrimination are the most important non-Fisher additions: removing EPIG worsens Duffing, Forced Duffing, and Coupled Duffing, while removing support gain hurts Coupled Duffing support recovery and coefficient error. Second, MDL and verifier-risk terms are better viewed as regularizers in the current implementation rather than as uniformly accuracy-improving components.

| System | Method | Median NRMSE | Support | Mean F1 | Coeff Err |
|---|---|---:|---:|---:|---:|
| Duffing | TVQ+ full | 0.00224 | 1.000 | 1.000 | 0.00315 |
| Duffing | TVQ+ tuned | 0.00235 | 1.000 | 1.000 | 0.00278 |
| Duffing | w/o EPIG | 0.00334 | 1.000 | 1.000 | 0.00510 |
| Forced Duffing | TVQ+ full | 0.000791 | 0.667 | 0.941 | 0.05745 |
| Forced Duffing | TVQ+ tuned | 0.000996 | 0.750 | 0.956 | 0.06703 |
| Forced Duffing | w/o EPIG | 0.00149 | 0.417 | 0.897 | 0.07645 |
| Coupled Duffing | TVQ+ full | 0.00193 | 1.000 | 1.000 | 0.00222 |
| Coupled Duffing | TVQ+ tuned | 0.00185 | 1.000 | 1.000 | 0.00229 |
| Coupled Duffing | w/o support | 0.00242 | 0.917 | 0.992 | 0.01102 |
| Drag Projectile | TVQ+ full | 0.000906 | 0.833 | 0.936 | 0.14389 |
| Drag Projectile | TVQ+ tuned | 0.000796 | 0.917 | 0.968 | 0.08908 |
| Drag Projectile | Fisher | 0.000464 | 1.000 | 1.000 | 0.000467 |

The tuned variant improves query efficiency in several systems. On Coupled Duffing, median first-support recovery improves from 4.0 to 3.5 queries and median AUC-NRMSE improves from 250.07 to 150.52. On Forced Duffing, final support improves from 0.667 to 0.750 and median first-support recovery improves from 6.5 to 4.0. On Drag, support improves from 0.833 to 0.917. However, Fisher remains a very strong baseline and is best on Drag in this validation run. We therefore report the tuned variant as an ablation-driven refinement, not as a universally dominant policy.

### Duffing Mechanism Study

The simplest mechanistic test is Duffing:

$$
\dot{x}=v,\quad
\dot{v}=-x-0.2v-0.5x^3.
$$

Low-amplitude data can hide the cubic term. A useful question should select a high-amplitude initial condition that exposes the nonlinearity. In the 12-seed Duffing demo, TVQ and Fisher recover exact support after two oracle calls in 100% of runs; random reaches 58.3% at the same budget.

| Policy | Query | Median NRMSE | Exact support | Coeff Err | Mean selected amplitude |
|---|---:|---:|---:|---:|---:|
| Random | 1 | 50.6951 | 0.2500 | 0.9468 | 0.6871 |
| Fisher | 1 | 0.1910 | 0.5000 | 0.1931 | 2.0897 |
| TVQ | 1 | 0.1684 | 0.5000 | 0.1398 | 2.1659 |
| Random | 2 | 0.0914 | 0.5833 | 0.2084 | 0.9691 |
| Fisher | 2 | 0.0063 | 1.0000 | 0.0086 | 2.0581 |
| TVQ | 2 | 0.0064 | 1.0000 | 0.0093 | 2.2279 |
| Random | 4 | 0.0037 | 1.0000 | 0.0109 | n/a |
| Fisher | 4 | 0.0026 | 1.0000 | 0.0066 | n/a |
| TVQ | 4 | 0.0027 | 1.0000 | 0.0062 | n/a |

The recovered seed-2 TVQ equation was:

$$
\dot{x}=0.999v,
$$

$$
\dot{v}=-1.014x-0.199v-0.496x^3,
$$

compared with the ground truth:

$$
\dot{x}=1.000v,\quad
\dot{v}=-1.000x-0.200v-0.500x^3.
$$

This illustrates the core mechanism: the learner does not hallucinate the cubic term; it selects a question whose verified trajectory makes the cubic term identifiable.

## 8. Boundary Tests

### C-MAPSS RUL

We also implemented an offline verifier over the NASA C-MAPSS FD001 turbofan dataset. A question is an engine-cycle sensor window. The verifier returns the selected latent health trajectory, numerical derivative, and RUL target. The learner fits sparse latent SINDy dynamics plus a small RUL regressor.

This experiment is a boundary test, not the main positive result. In a 5-seed FD001 run with 224 verified windows, RUL-aware TVQ improves over SINDy-centric TVQ but does not beat random selection:

| Policy | Mean RMSE | Std RMSE | Mean MAE | Mean NASA score |
|---|---:|---:|---:|---:|
| Random | 17.017 | 0.205 | 13.855 | 490.870 |
| TVQ-SINDy-RUL | 17.943 | 0.645 | 14.804 | 524.410 |
| Disagreement | 19.347 | 0.622 | 16.051 | 722.266 |
| TVQ-SINDy | 19.626 | 0.808 | 16.485 | 637.569 |
| Fisher | 20.872 | 0.411 | 17.754 | 651.666 |

The interpretation is important: SINDy information gain does not automatically optimize downstream prognostics. Random coverage is a strong baseline when the target rewards broad coverage of degradation regimes. A top-tier version of this work should frame C-MAPSS as an honest diagnostic of target-alignment limits.

### MNIST Active Labeling

As a small cross-domain sanity check, we trained a minor active learner where a question is an image and the verifier is the dataset label. With 868 labels, TVQ active learning reached 0.8900 final test accuracy, random active learning reached 0.8689, a full-label CNN reached 0.9793, and a same-label-budget supervised CNN reached 0.9274. This supports the general verifier-loop implementation, but it is not evidence for sparse scientific law discovery and should be treated as auxiliary.

## 9. Related Work

SINDy discovers governing equations by sparse regression over candidate nonlinear libraries [Brunton et al., 2016]. Extensions include SINDy with control [Brunton et al., 2016b], ensemble and weak-form approaches for low-data and noisy regimes [Fasel et al., 2022], and software ecosystems such as PySINDy [Kaptanoglu et al., 2022].

Information-theoretic active learning has long studied query selection by expected information gain. BALD selects labels that reduce posterior model uncertainty [Houlsby et al., 2011]. Prediction-oriented Bayesian active learning argues that acquisition should target predictive quantities rather than parameters, introducing EPIG for prediction-space information gain [Bickford Smith et al., 2023]. TVQ+ adapts this target-predictive idea to sparse law discovery and adds support, MDL, cost, and verifier-risk terms.

Symbolic scientific discovery systems, including AI Feynman, search for compact analytic expressions from data [Udrescu and Tegmark, 2020]. Our emphasis is complementary: rather than only searching expression space, we ask which verified experiment should be run next so that sparse laws become identifiable.

Formal proof assistants such as Lean 4 provide external verification for mathematical statements [de Moura and Ullrich, 2021]. Our Lean component does not formalize SINDy or numerical integration. It formalizes the epistemic invariant that verified-only knowledge updates preserve soundness under a sound verifier.

## 10. Limitations

First, the experiments are still small by top-tier empirical standards. The four-system benchmark uses 12 seeds per system, and the systems are synthetic or simulated. Larger benchmark suites, stronger baselines, and additional noise regimes are needed.

Second, the Lean proof verifies sound knowledge admission, not empirical optimality. It guarantees that TVQ does not bypass the verifier, but it does not prove that TVQ finds equations faster.

Third, TVQ+ depends on candidate pools, SINDy library design, numerical derivative quality, and local Gaussian approximations. If the library omits the true terms or derivatives are poor, the acquisition can fail.

Fourth, C-MAPSS shows that acquisition alignment matters. A question informative for latent SINDy dynamics may not be informative for RUL prediction. Future work should learn target-aware latent coordinates and calibrated prognostic uncertainty.

## 11. Conclusion

This paper reframes AI-assisted scientific discovery around question selection and verification. The AI proposes truth-discriminating questions; an external verifier answers; only verified outputs enter the knowledge state. In sparse dynamics discovery, this gives an executable Active-SINDy-TVQ loop. Across four benchmark systems, TVQ+ improves median rollout error and coefficient recovery relative to random querying, with especially strong gains in exact support recovery on harder systems. The Lean formalization verifies the soundness invariant behind the architecture. The boundary experiments show both promise and limits: TVQ transfers naturally to offline verifiers and label oracles, but downstream target alignment is essential. The central lesson is simple: reliable AI science should be less about generating answers and more about choosing the next question whose verified answer changes what we know.

## Reproducibility Artifacts

Main result files:

| Artifact | Path |
|---|---|
| Final dynamics table | `C:\adp_lab\final_result\system_comparison_summary\final_policy_table.csv` |
| TVQ vs random table | `C:\adp_lab\final_result\system_comparison_summary\tvq_vs_random_final.csv` |
| Curve summary | `C:\adp_lab\final_result\system_comparison_summary\combined_curve_summary.csv` |
| Duffing demo | `C:\adp_lab\paper_results_demo\active_sindy_tvq_summary.csv` |
| Ablation/tuned validation | `C:\adp_lab\final_result\tvq_validation_improved\final_ablation_summary.csv` |
| Query-efficiency validation | `C:\adp_lab\final_result\tvq_validation_improved\query_efficiency_summary.csv` |
| Representative equations | `C:\adp_lab\final_result\tvq_validation_improved\selected_equation_examples.csv` |
| Lean verification | `C:\adp_lab\final_result\lean_verification.csv` |
| C-MAPSS comparison | `C:\adp_lab\nasa_compare_fd001\comparison_summary.csv` |
| MNIST comparison | `C:\adp_lab\minor_ai_compare_mnist\comparison_summary.csv` |

Figures already generated:

| Figure | Path |
|---|---|
| Median NRMSE curves | `C:\adp_lab\final_result\system_comparison_summary\median_nrmse_curves.png` |
| Support recovery curves | `C:\adp_lab\final_result\system_comparison_summary\support_recovery_curves.png` |
| TVQ final bars | `C:\adp_lab\final_result\system_comparison_summary\tvq_final_bars.png` |

## References

Brunton, S. L., Proctor, J. L., and Kutz, J. N. Discovering governing equations from data by sparse identification of nonlinear dynamical systems. Proceedings of the National Academy of Sciences, 113(15):3932-3937, 2016. https://doi.org/10.1073/pnas.1517384113

Brunton, S. L., Proctor, J. L., and Kutz, J. N. Sparse identification of nonlinear dynamics with control. IFAC-PapersOnLine, 49(18):710-715, 2016.

Bickford Smith, F., Kirsch, A., Farquhar, S., Gal, Y., Foster, A., and Rainforth, T. Prediction-Oriented Bayesian Active Learning. Proceedings of AISTATS, PMLR 206:7331-7348, 2023. https://proceedings.mlr.press/v206/bickfordsmith23a.html

de Moura, L. and Ullrich, S. The Lean 4 theorem prover and programming language. CADE 28, 625-635, 2021. https://link.springer.com/chapter/10.1007/978-3-030-79876-5_37

Fasel, U., Kutz, J. N., Brunton, B. W., and Brunton, S. L. Ensemble-SINDy: Robust sparse model discovery in the low-data, high-noise limit, with active learning and control. Proceedings of the Royal Society A, 478:20210904, 2022. https://pmc.ncbi.nlm.nih.gov/articles/PMC9006119/

Houlsby, N., Huszar, F., Ghahramani, Z., and Lengyel, M. Bayesian active learning for classification and preference learning. arXiv:1112.5745, 2011. https://arxiv.org/abs/1112.5745

Kaptanoglu, A. A. et al. PySINDy: A comprehensive Python package for robust sparse system identification. Journal of Open Source Software, 7(69):3994, 2022. https://joss.theoj.org/papers/10.21105/joss.03994

Saxena, A. and Goebel, K. Turbofan Engine Degradation Simulation Data Set. NASA Ames Prognostics Data Repository, 2008. https://c3.ndc.nasa.gov/dashlink/resources/139/

Udrescu, S.-M. and Tegmark, M. AI Feynman: A physics-inspired method for symbolic regression. Science Advances, 6(16):eaay2631, 2020. https://pmc.ncbi.nlm.nih.gov/articles/PMC7159912/
