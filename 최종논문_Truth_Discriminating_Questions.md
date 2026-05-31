# Truth-Discriminating Questions: Verifier-Grounded Active Discovery of Sparse Scientific Laws

> **최종 검증본.** 이 원고는 `논문개선_수식수정_SINDy통합_v2.md`의 아이디어를 실제 코드 실행 결과와 Lean 4 검증 결과에 맞춰 정리한 최종 Markdown 논문 초안이다. 모든 display math는 `$$ ... $$`, inline math는 `$ ... $` 형식으로 작성했다.

## Abstract

Large language models are increasingly used as autonomous scientific agents, but direct generation of hypotheses remains vulnerable to hallucination and weak grounding. We propose a different role for AI in scientific discovery: not as a truth oracle, but as a generator of **truth-discriminating questions**. At each round, an agent selects an experiment, measurement, or lemma whose verified answer is expected to reduce uncertainty about the target scientific law. We instantiate this idea in Active-SINDy-TVQ, where questions are initial conditions for sparse dynamical-system discovery, and in a Lean 4 verifier skeleton, where accepted statements are allowed to enter the knowledge state only through a sound verifier.

The executable evidence supports the core claim at the level of a minimal verified pilot: in the Duffing oscillator, active query selection reveals the hidden cubic term much faster than random querying. In a 12-seed Duffing simulation, TVQ recovers exact support after two oracle calls in 100% of runs, while random querying recovers it in 58.3% at the same budget. A broader 3-system smoke benchmark also runs end-to-end, but Lotka-Volterra and Lorenz are already solved from the initial data and therefore do not yet constitute hard active-learning tests. The Lean 4 component verifies the formal soundness invariant: if the verifier is sound, adding only verifier-accepted statements preserves truth of the knowledge state.

## 1. Core Claim

The central claim of this paper is:

> **In scientific discovery, the most reliable role for AI is not to directly assert truth, but to choose questions that make an external verifier reveal truth efficiently.**

In physical discovery, a question is not merely a natural-language prompt. It can be an initial condition, forcing input, measurement horizon, sampling interval, or observed variable set:

$$
q = (\mathbf{x}_0,\mathbf{u}_{0:T},T,\Delta t,\mathcal{M}).
$$

The verifier $\mathcal{V}$ is an external mechanism such as a simulator, laboratory measurement process, numerical oracle, or proof kernel. The AI proposes $q$; the verifier returns $Y_q$; only verified information is admitted into the knowledge state.

## 2. Verifier-Grounded Knowledge Update

Let $\mathcal{T}$ be the set of true statements or true scientific structures. A verifier is sound if every accepted statement is true:

$$
\mathcal{V}(s)=1 \Rightarrow s \in \mathcal{T}.
$$

The knowledge state is updated only through verifier acceptance:

$$
\mathcal{K}_{t+1}
=
\mathcal{K}_t
\cup
\{s_t : \mathcal{V}(s_t)=1\}.
$$

Therefore, if $\mathcal{K}_0 \subseteq \mathcal{T}$ and $\mathcal{V}$ is sound, then for all $t$:

$$
\mathcal{K}_t \subseteq \mathcal{T}.
$$

This is a modest but important guarantee. The AI may propose bad hypotheses, but unverifiable or rejected hypotheses do not become knowledge.

### Lean 4 Verification

The Lean project in `TruthVerifier` formalizes this invariant. The final command:

```powershell
lake build
```

completed successfully. The verified components are:

| File | Verified content |
|---|---|
| `TruthVerifier/Basic.lean` | sound verifier, one-step update, multi-step soundness, monotonicity |
| `TruthVerifier/Convergence.lean` | finite hypothesis filtering never increases hypothesis-set size |
| `TruthVerifier/TVQ.lean` | TVQ selection preserves soundness because the update still passes through the verifier |

The Lean result does **not** prove that TVQ always discovers the correct law fastest. It proves the grounding property: query selection and knowledge admission are separated, and truth preservation depends on the verifier.

## 3. Active-SINDy-TVQ

We instantiate the framework in sparse dynamics discovery. A dynamical system is assumed to satisfy:

$$
\dot{\mathbf{x}}(t)
=
\mathbf{f}(\mathbf{x}(t),\mathbf{u}(t))
+
\boldsymbol{\varepsilon}(t).
$$

SINDy represents the derivative as a sparse linear combination of library functions:

$$
\dot{\mathbf{X}}
=
\Theta(\mathbf{X},\mathbf{U})\Xi
+
E.
$$

The goal is not only to fit $\Xi$ from a fixed dataset, but to actively choose the next question $q$ that makes the sparse governing law easier to identify.

## 4. TVQ+ Acquisition Function

The paper uses a computable TVQ+ objective:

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

Here $\operatorname{EPIG}^{F}$ is a Fisher-form target predictive information gain:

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

The Fisher D-optimal gain is:

$$
\Delta_F(q)
=
\frac{1}{2}
\left[
\log |F_t + U_q| - \log |F_t|
\right].
$$

The interpretation is simple:

- Fisher gain asks whether $q$ excites uncertain coefficient directions.
- EPIG asks whether those directions matter for the target prediction.
- MDL and support terms favor compact, discriminated sparse laws.
- Cost and verifier-risk terms prevent expensive or unstable questions from dominating.

## 5. Experimental Setup

### 5.1 Main Pilot: Duffing Oscillator

The main verification system is the Duffing oscillator:

$$
\dot{x}=v,
$$

$$
\dot{v}=-x-0.2v-0.5x^3.
$$

The cubic term $x^3$ is the key hidden structure. With only low-amplitude observations, the system can look nearly linear. A good question should therefore choose a higher-amplitude initial condition that exposes the cubic nonlinearity.

The question is:

$$
q=(x_0,v_0).
$$

The verifier returns:

$$
\mathcal{V}(q)
=
\{x(t_i),v(t_i),\dot{x}(t_i),\dot{v}(t_i)\}_{i=1}^{N_q}.
$$

### 5.2 Baselines

| Method | Query rule |
|---|---|
| Random | choose a candidate initial condition uniformly |
| Fisher | maximize Fisher D-optimal gain |
| TVQ / TVQ+ | combine target information, Fisher gain, sparse-law discrimination, and cost |

### 5.3 Executed Commands

The final verification run used fresh output folders:

```powershell
py active_sindy_tvq_demo.py --output paper_results_demo
py run_all_experiments.py --systems duffing lotka lorenz --policies random fisher tvq_plus --seeds 12 --budget 4 --output paper_results_core
lake build
```

## 6. Results

### 6.1 Duffing Pilot Result

The focused Duffing demo is the cleanest test of the paper's main idea.

| Method | Query | Median NRMSE | Exact support recovery | Mean coeff. error | Mean selected amplitude |
|---|---:|---:|---:|---:|---:|
| Random | 1 | 50.6951 | 25.0% | 0.9468 | 0.6871 |
| Fisher | 1 | 0.1910 | 50.0% | 0.1931 | 2.0897 |
| TVQ | 1 | 0.1684 | 50.0% | 0.1398 | 2.1659 |
| Random | 2 | 0.0914 | 58.3% | 0.2084 | 0.9691 |
| Fisher | 2 | 0.0063 | 100.0% | 0.0086 | 2.0581 |
| TVQ | 2 | 0.0064 | 100.0% | 0.0093 | 2.2279 |
| Random | 4 | 0.0037 | 100.0% | 0.0109 | n/a |
| Fisher | 4 | 0.0026 | 100.0% | 0.0066 | n/a |
| TVQ | 4 | 0.0027 | 100.0% | 0.0062 | n/a |

This verifies the minimal experimental claim:

> When the initial data hide the cubic term, active question selection tends to choose high-amplitude probes and reveals the correct sparse support earlier than random querying.

The recovered seed-2 TVQ equation was:

$$
\dot{x}=0.999v,
$$

$$
\dot{v}=-1.014x-0.199v-0.496x^3.
$$

The ground truth is:

$$
\dot{x}=1.000v,
$$

$$
\dot{v}=-1.000x-0.200v-0.500x^3.
$$

### 6.2 Three-System Executable Benchmark

The broader run verifies that the experimental pipeline runs across Duffing, Lotka-Volterra, and Lorenz:

| System | Method | Final median NRMSE | Final recovery | Final mean coeff. error |
|---|---|---:|---:|---:|
| Duffing | Random | 0.009652 | 100.0% | 0.022203 |
| Duffing | Fisher | 0.003085 | 100.0% | 0.005345 |
| Duffing | TVQ+ | 0.002832 | 100.0% | 0.004133 |
| Lorenz | Random | 0.002379 | 100.0% | 0.000114 |
| Lorenz | Fisher | 0.002736 | 100.0% | 0.000079 |
| Lorenz | TVQ+ | 0.002239 | 100.0% | 0.000103 |
| Lotka-Volterra | Random | 0.000662 | 100.0% | 0.000296 |
| Lotka-Volterra | Fisher | 0.000677 | 100.0% | 0.000255 |
| Lotka-Volterra | TVQ+ | 0.000696 | 100.0% | 0.000311 |

The 3-system run is useful as an end-to-end implementation check, but it is not yet a strong active-learning benchmark. Lotka-Volterra and Lorenz were already recovered from the initial data, so they do not strongly test whether active questions improve sample efficiency.

### 6.3 Statistical Validation Status

The final validation script reported:

| Claim | Result |
|---|---|
| TVQ+ requires fewer queries than Random on Duffing | Directionally supported, but not significant at $\alpha=0.05$ in the 3-system runner: median 1.5 vs 2.0, $p=0.0712$ |
| TVQ+ has lower final coefficient error than Fisher on Duffing | Directionally supported, but not significant: 0.0041 vs 0.0053, $p=0.1131$ |
| TVQ+ maintains support recovery at $\sigma=0.01$ | Supported in this run: 100% recovery for Duffing, Lorenz, and Lotka-Volterra |
| TVQ+ selects higher-amplitude Duffing queries than Random | Supported: mean query norm 1.986 vs 0.809 |

Therefore, the correct wording is:

> The current implementation verifies the minimal mechanism and provides positive pilot evidence on Duffing, but it does not yet establish a broad statistically significant advantage across all systems.

## 7. What the Evidence Verifies

The combined code and Lean results verify three claims.

First, the verifier-grounded soundness invariant is formally checked in Lean: if a verifier accepts only true statements, then a knowledge state that admits only verifier-accepted statements remains sound.

Second, the Active-SINDy-TVQ loop is executable. It generates candidate questions, scores them, queries an oracle, refits SINDy, computes recovery metrics, and produces figures/tables.

Third, in the Duffing setting specifically, active query selection exposes the hidden cubic term earlier than random querying. This directly supports the paper's central scientific intuition.

## 8. What Remains Unverified

The current evidence does not prove that TVQ+ dominates every baseline in every system. In particular:

- Lorenz and Lotka-Volterra are too easy under the current initial conditions.
- The 12-seed 3-system run gives directional Duffing improvements but not $p<0.05$ significance for all claims.
- The Lean proof checks soundness of knowledge admission, not empirical optimality of TVQ.
- Real sensor data, derivative-estimation error, larger noise ablations, and richer SINDy libraries remain future work.

These limitations are not failures of the thesis. They define the honest scope of the present contribution: a verifier-grounded framework plus an executable pilot showing that better questions can accelerate sparse law discovery.

## 9. Final Claim

The final claim should be stated carefully:

> This work does not show that AI can directly discover truth without risk. It shows a safer and more testable architecture: AI proposes truth-discriminating questions, external verifiers answer them, and only verified outputs enter the knowledge state. In the Duffing pilot, this loop finds the hidden cubic term with fewer oracle calls than random querying.

## References

- Brunton, S. L., Proctor, J. L., and Kutz, J. N. Discovering governing equations from data: Sparse identification of nonlinear dynamical systems. PNAS, 2016.
- Brunton, S. L., Proctor, J. L., and Kutz, J. N. Sparse identification of nonlinear dynamics with control. NOLCOS, 2016.
- Mangan, N. M., Brunton, S. L., Proctor, J. L., and Kutz, J. N. Inferring biological networks by sparse identification of nonlinear dynamics. IEEE Transactions on Molecular, Biological and Multi-Scale Communications, 2016.
- de Silva, B. M., Champion, K., Quade, M., Loiseau, J.-C., Kutz, J. N., and Brunton, S. L. PySINDy: A Python package for the sparse identification of nonlinear dynamics from data. Journal of Open Source Software, 2020.
- Kaptanoglu, A. A. et al. PySINDy: A comprehensive Python package for robust sparse system identification. Journal of Open Source Software, 2022.
- Fasel, U., Kutz, J. N., Brunton, B. W., and Brunton, S. L. Ensemble-SINDy: Robust sparse model discovery in the low-data, high-noise limit, with active learning and control. Proceedings of the Royal Society A, 2022.
- Bickford Smith, F., Kirsch, A., Farquhar, S., Gal, Y., Foster, A., and Rainforth, T. Prediction-Oriented Bayesian Active Learning. AISTATS, 2023.

