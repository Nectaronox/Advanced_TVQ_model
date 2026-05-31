# Truth-Discriminating Questions: Verifier-Grounded Active Equation Discovery with EPIG and SINDy

> **수식 렌더링 안정화 규칙.** 이 문서는 마크다운/노션/워드 변환 과정에서 수식이 깨지지 않도록 모든 display math를 `$$ ... $$`, inline math를 `$ ... $`로 작성했다. `\[`·`\]`, `\(`·`\)`는 사용하지 않는다. ChatGPT 내부 citation 토큰도 사용하지 않고, 본문 인용은 `[Author et al., Year]` 형식으로 둔다.

## Abstract

Large language models are increasingly used as autonomous scientific agents, but direct generation of hypotheses, code, and manuscripts remains vulnerable to hallucination and weak grounding. We propose a different role for AI in scientific discovery: not as a truth oracle, but as a generator of **truth-discriminating questions**. At each round, an agent maintains a posterior over candidate scientific structures and selects an intervention, measurement, or lemma whose verified answer maximally reduces uncertainty over future target predictions. Our acquisition function combines **expected predictive information gain** (EPIG), minimum-description-length compression, reuse value, experiment cost, and verifier risk. We instantiate the framework in two executable settings: active sparse identification of nonlinear dynamics (Active-SINDy-TVQ) and Lean 4 lemma selection. In the physics setting, the agent chooses initial conditions, control inputs, and measurement horizons that most efficiently discriminate sparse dynamical equations. In the mathematics setting, the agent chooses verifiable lemmas that most reduce proof-search complexity. This reframes AI-assisted science as a closed loop between question generation and external verification.

## 1. Core claim

본 논문의 핵심 주장은 다음 한 문장으로 압축된다.

> **과학적 발견에서 AI의 가장 신뢰할 수 있는 역할은 답을 직접 생성하는 것이 아니라, 외부 검증기가 가장 많은 진실을 드러내게 하는 질문을 선택하는 것이다.**

현재 원고의 장점은 “AI를 정답 오라클이 아니라 질문 설계자로 본다”는 인식론적 전환이다. 다만 탑티어 학회용 논문으로 만들려면 이 철학을 작동 가능한 알고리즘과 벤치마크로 좁혀야 한다. 이를 위해 본 개정안은 물리 실험 축을 기존 AI Feynman 중심에서 **SINDy 기반 능동 동역학 식별**로 확장한다. SINDy는 많은 물리 시스템이 적절한 함수 라이브러리 안에서 소수의 지배 항만 가진다는 가정 아래, 데이터로부터 희소한 지배방정식을 찾는 방법이다 [Brunton et al., 2016]. 이 가정은 본 논문의 MDL·압축 이득 항과 자연스럽게 연결된다.

## 2. Contributions

본 논문은 다음 세 가지 기여로 정리한다.

1. **Verifier-grounded question selection.**  
   AI가 생성한 가설, 실험, 보조정리는 외부 검증기 $\mathcal{V}$를 통과해야만 지식 상태에 추가된다.

2. **EPIG-based truth-discriminating value.**  
   질문의 가치를 파라미터 불확실성 감소가 아니라, 타깃 예측 변수 $Y_T$의 불확실성 감소로 정의한다.

3. **Active-SINDy-TVQ.**  
   SINDy의 희소 지배방정식 탐색을 폐루프 질문 선택 문제로 바꾸어, 어떤 초기조건·제어입력·측정구간을 다음에 관측해야 하는지를 TVQ로 결정한다.

## 3. Notation

| Symbol | Meaning |
|---|---|
| $D_t$ | 시점 $t$까지 검증된 관측, 실험 결과, 증명 |
| $q$ | 후보 질문: 실험 조건, 초기조건, 제어입력, 측정 위치, 보조정리 |
| $\mathcal{V}$ | 외부 검증기: 시뮬레이터, 데이터 오라클, Lean 4 kernel |
| $\mathcal{H}_t$ | 시점 $t$의 후보 가설 집합 |
| $Y_q$ | 질문 $q$에 대한 검증된 응답 |
| $Y_T$ | 우리가 실제로 잘 예측하고 싶은 타깃 예측 변수 |
| $C(q)$ | 질문 실행 비용 |
| $U_{\mathcal{V}}(q)$ | 검증기 위험: timeout, noncompile, unsafe, out-of-budget |
| $L(h)$ | 가설 또는 보조정리의 계산 가능한 description length |

## 4. Verifier-grounded discovery

참 명제 또는 참 동역학 구조의 집합을 $\mathcal{T}$라고 하자. 검증기 $\mathcal{V}$가 sound하다는 것은 다음을 의미한다.

$$
\mathcal{V}(s)=1 \quad \Rightarrow \quad s \in \mathcal{T}.
$$

지식 상태는 검증된 산출물만 받아들인다.

$$
\mathcal{K}_{t+1}
=
\mathcal{K}_t
\cup
\{s_t : \mathcal{V}(s_t)=1\}.
$$

따라서 $\mathcal{K}_0 \subseteq \mathcal{T}$이고 $\mathcal{V}$가 sound하면, 모든 $t$에 대해 다음이 성립한다.

$$
\mathcal{K}_t \subseteq \mathcal{T}.
$$

이 정리는 단순하지만 중요하다. LLM이 환각을 생성하더라도, 검증기를 통과하지 못한 산출물은 지식 상태에 편입되지 않는다.

## 5. Truth-discriminating question value

질문 $q$의 가치를 다음과 같이 정의한다.

$$
\operatorname{TVQ}_t(q)
=
\lambda_E \widehat{\operatorname{EPIG}}_t(q)
+
\lambda_M \widehat{\Delta \operatorname{MDL}}_t(q)
+
\lambda_R \widehat{R}_t(q)
-
\lambda_C \widehat{C}_t(q)
-
\lambda_U \widehat{U}_{\mathcal{V},t}(q).
$$

각 항은 다음 의미를 갖는다.

| Term | Meaning |
|---|---|
| $\widehat{\operatorname{EPIG}}_t(q)$ | 질문 후 타깃 예측 불확실성이 얼마나 줄어드는가 |
| $\widehat{\Delta \operatorname{MDL}}_t(q)$ | 질문 후 살아남는 설명 구조가 얼마나 압축되는가 |
| $\widehat{R}_t(q)$ | 산출물이 다른 문제에서도 재사용될 가능성 |
| $\widehat{C}_t(q)$ | 실험·시뮬레이션·검증·LLM 호출 비용 |
| $\widehat{U}_{\mathcal{V},t}(q)$ | 검증기 예산 초과, timeout, noncompile, unsafe 위험 |

### 5.1 EPIG

EPIG는 다음과 같이 정의된다.

$$
\operatorname{EPIG}_t(q)
=
I(Y_q;Y_T \mid D_t,q).
$$

조건부 상호정보량의 항등식에 의해 다음과 같다.

$$
\operatorname{EPIG}_t(q)
=
H(Y_T \mid D_t)
-
\mathbb{E}_{y_q \sim p(y \mid q,D_t)}
\left[
H(Y_T \mid D_t \cup \{(q,y_q)\})
\right].
$$

즉, 좋은 질문은 파라미터를 많이 알려주는 질문이 아니라, 앞으로 중요한 예측의 엔트로피를 가장 크게 줄이는 질문이다.

### 5.2 MDL compression gain

진짜 Kolmogorov complexity $K(\cdot)$는 계산 불가능하므로 구현에 직접 쓰지 않는다. 대신 계산 가능한 MDL proxy를 사용한다.

$$
L(h)
=
a_1 n_{\mathrm{op}}(h)
+
a_2 n_{\mathrm{const}}(h)
+
a_3 \operatorname{depth}(h)
+
a_4 n_{\mathrm{ast}}(h)
+
a_5 n_{\mathrm{premise}}(h).
$$

사후 평균 복잡도는 다음과 같다.

$$
\bar{L}_t
=
\sum_{h \in \mathcal{H}_t}
w_t(h)L(h).
$$

질문 $q$의 압축 이득은 다음과 같이 둔다.

$$
\widehat{\Delta \operatorname{MDL}}_t(q)
=
\bar{L}_t
-
\mathbb{E}_{y_q}
\left[
\bar{L}_{t+1}
\right].
$$

### 5.3 Verifier risk

검증기 위험은 다음처럼 계산 가능한 형태로 정의한다.

$$
\widehat{U}_{\mathcal{V},t}(q)
=
\sigma\!\left(\gamma(L(q)-B_{\mathcal{V}})\right)
+
\eta \Pr(\mathrm{timeout}\mid q,\mathcal{V})
+
\zeta \Pr(\mathrm{noncompile}\mid q,\mathcal{V})
+
\xi \Pr(\mathrm{unsafe}\mid q).
$$

여기서 $B_{\mathcal{V}}$는 검증기의 예산이다. 이 식의 역할은 복잡하고 검증 불가능한 질문이 높은 EPIG를 갖더라도 선택되지 않게 하는 것이다.

## 6. SINDy as the missing bridge

SINDy는 본 논문의 물리 실험 축을 강화하는 가장 좋은 연결고리다. 기존 원고의 AI Feynman 실험은 정적 함수 $y=f(x)$의 기호회귀에 가깝다. 반면 많은 물리학 문제는 다음과 같은 동역학 방정식 발견 문제다.

$$
\dot{\mathbf{x}}(t)
=
\mathbf{f}(\mathbf{x}(t),\mathbf{u}(t))
+
\boldsymbol{\varepsilon}(t).
$$

SINDy는 후보 함수 라이브러리 $\Theta(\mathbf{X},\mathbf{U})$를 만들고, 희소 계수 행렬 $\Xi$를 찾는다.

$$
\dot{\mathbf{X}}
=
\Theta(\mathbf{X},\mathbf{U})\Xi
+
E.
$$

여기서

$$
\Theta(\mathbf{X},\mathbf{U})
=
\begin{bmatrix}
\theta_1(\mathbf{x}_1,\mathbf{u}_1) &
\theta_2(\mathbf{x}_1,\mathbf{u}_1) &
\cdots &
\theta_p(\mathbf{x}_1,\mathbf{u}_1) \\
\theta_1(\mathbf{x}_2,\mathbf{u}_2) &
\theta_2(\mathbf{x}_2,\mathbf{u}_2) &
\cdots &
\theta_p(\mathbf{x}_2,\mathbf{u}_2) \\
\vdots & \vdots & \ddots & \vdots \\
\theta_1(\mathbf{x}_N,\mathbf{u}_N) &
\theta_2(\mathbf{x}_N,\mathbf{u}_N) &
\cdots &
\theta_p(\mathbf{x}_N,\mathbf{u}_N)
\end{bmatrix}.
$$

희소성은 다음 최적화로 표현된다.

$$
\widehat{\Xi}
=
\arg\min_{\Xi}
\left\|
\dot{\mathbf{X}}
-
\Theta(\mathbf{X},\mathbf{U})\Xi
\right\|_2^2
+
\alpha \|\Xi\|_0,
$$

또는 계산 가능한 완화형으로

$$
\widehat{\Xi}
=
\arg\min_{\Xi}
\left\|
\dot{\mathbf{X}}
-
\Theta(\mathbf{X},\mathbf{U})\Xi
\right\|_2^2
+
\alpha \|\Xi\|_1.
$$

본 논문은 SINDy 자체를 새로 제안하는 것이 아니라, SINDy의 데이터 수집 단계를 능동화한다. 즉, 기존 SINDy가 “주어진 데이터에서 어떤 희소식을 찾을 것인가”를 묻는다면, 본 논문은 다음 질문을 묻는다.

> **어떤 초기조건, 제어입력, 측정 시간, 측정 변수 조합을 관측해야 후보 희소 동역학들이 가장 빨리 분리되는가?**

이것이 Active-SINDy-TVQ다.

## 7. Active-SINDy-TVQ formulation

SINDy에서 질문은 다음처럼 정의할 수 있다.

$$
q
=
(\mathbf{x}_0,\mathbf{u}_{0:T},T,\Delta t,\mathcal{M}),
$$

여기서 $\mathbf{x}_0$는 초기조건, $\mathbf{u}_{0:T}$는 제어입력 또는 외력, $T$는 관측 horizon, $\Delta t$는 sampling interval, $\mathcal{M}$은 관측할 변수 집합이다.

질문 $q$의 응답은 trajectory다.

$$
Y_q
=
\left\{
\mathbf{x}(t_i),\dot{\mathbf{x}}(t_i)
\right\}_{i=1}^{N_q}.
$$

후보 희소 구조의 support를 $S$라고 하자.

$$
S_j
=
\mathbf{1}
\left[
\Xi_j \neq 0
\right].
$$

Ensemble-SINDy를 사용하면 bootstrap된 모델들로부터 각 항의 inclusion probability를 추정할 수 있다.

$$
\widehat{p}_t(S_j=1)
=
\frac{1}{B}
\sum_{b=1}^{B}
\mathbf{1}
\left[
\widehat{\Xi}^{(b)}_j \neq 0
\right].
$$

이 support posterior는 두 가지 방식으로 쓸 수 있다. 첫째, 후보 동역학들의 예측분포를 만들 때 가중치로 사용한다. 둘째, ablation metric으로 support information gain을 계산한다.

$$
\operatorname{SIG}_t(q)
=
H(S\mid D_t)
-
\mathbb{E}_{Y_q}
\left[
H(S\mid D_t\cup\{(q,Y_q)\})
\right].
$$

하지만 메인 목적함수는 support gain이 아니라 EPIG다.

$$
\operatorname{EPIG}^{\mathrm{SINDy}}_t(q)
=
I(Y_q;Y_T\mid D_t,q),
$$

여기서 $Y_T$는 타깃 초기조건 또는 실제 관심 영역에서의 rollout이다.

$$
Y_T
=
\left\{
\mathbf{x}^{\star}(t_m;\mathbf{x}^{\star}_0,\mathbf{u}^{\star}_{0:T})
\right\}_{m=1}^{M}.
$$

따라서 Active-SINDy-TVQ 목적함수는 다음과 같다.

$$
\operatorname{TVQ}^{\mathrm{SINDy}}_t(q)
=
\lambda_E
\widehat{\operatorname{EPIG}}^{\mathrm{SINDy}}_t(q)
+
\lambda_M
\widehat{\Delta \operatorname{MDL}}^{\mathrm{SINDy}}_t(q)
+
\lambda_S
\widehat{\operatorname{SIG}}_t(q)
-
\lambda_C
\widehat{C}^{\mathrm{SINDy}}_t(q)
-
\lambda_U
\widehat{U}^{\mathrm{SINDy}}_t(q).
$$

$\operatorname{SIG}$는 선택 항이다. 메인 논문에서는 $\lambda_S=0$인 순수 EPIG 버전과 $\lambda_S>0$인 support-aware 버전을 ablation으로 비교한다.

## 8. Monte Carlo estimator

후보 SINDy 모델을 $h_k$라고 하고, 해당 모델의 posterior weight를 $w_t(h_k)$라고 하자. 질문 $q$에 대한 예측분포는 다음 mixture로 근사한다.

$$
p(Y_q\mid D_t,q)
\approx
\sum_{k=1}^{K}
w_t(h_k)
p(Y_q\mid h_k,q).
$$

타깃 rollout에 대해서도 같다.

$$
p(Y_T\mid D_t)
\approx
\sum_{k=1}^{K}
w_t(h_k)
p(Y_T\mid h_k).
$$

공동분포는 같은 모델 index를 공유하는 mixture로 둔다.

$$
p(Y_q,Y_T\mid D_t,q)
\approx
\sum_{k=1}^{K}
w_t(h_k)
p(Y_q\mid h_k,q)
p(Y_T\mid h_k).
$$

따라서 EPIG는 다음 KL 형태로 추정한다.

$$
\widehat{\operatorname{EPIG}}_t(q)
=
\frac{1}{M}
\sum_{m=1}^{M}
\log
\frac{
\widehat{p}(Y_q^{(m)},Y_T^{(m)}\mid D_t,q)
}{
\widehat{p}(Y_q^{(m)}\mid D_t,q)
\widehat{p}(Y_T^{(m)}\mid D_t)
}.
$$

계산량을 줄이려면 다음 2단계가 현실적이다.

1. cheap score로 후보 질문을 1차 선별한다.
2. 상위 $K_{\mathrm{top}}$개에 대해서만 Monte Carlo EPIG를 계산한다.

cheap score는 후보 모델들의 trajectory disagreement로 둔다.

$$
\operatorname{Disagree}_t(q)
=
\frac{1}{K}
\sum_{k=1}^{K}
\left\|
\hat{Y}_q^{(k)}
-
\bar{Y}_q
\right\|_2^2.
$$

## 9. Algorithm

```text
Algorithm 1: Active-SINDy-TVQ

Input:
    Initial dataset D0
    Candidate library Θ
    Oracle/simulator V
    Candidate question generator Q
    Target rollout distribution p_target
    Budget B

Initialize:
    Fit an ensemble of SINDy models on D0
    Estimate posterior weights w0(h) and support probabilities p0(Sj=1)

For t = 0, ..., B-1:
    1. Generate candidate questions Qt:
           q = (x0, u0:T, T, Δt, M)
    2. For each q in Qt:
           simulate/predict Yq under candidate SINDy models
           estimate EPIG_t(q)
           estimate MDL compression gain
           estimate support information gain
           estimate cost and verifier risk
           compute TVQ_t(q)
    3. Select q_t = argmax_q TVQ_t(q)
    4. Query verifier/oracle:
           Y_t = V(q_t)
    5. Update dataset:
           D_{t+1} = D_t ∪ {(q_t, Y_t)}
    6. Refit or update ensemble-SINDy posterior
Return:
    Sparse governing equations, selected questions, verifier logs
```

## 10. Physics experiments

### 10.1 Main benchmark: simulated dynamical systems

실험실 없이도 다음 시스템으로 강한 논문 실험을 만들 수 있다.

| System | State | Ground-truth dynamics | Why useful |
|---|---|---|---|
| Linear oscillator | $(x,v)$ | sparse linear ODE | sanity check |
| Damped oscillator | $(x,v)$ | damping coefficient 식별 | 기존 원고 예시와 연결 |
| Lotka–Volterra | $(x,y)$ | nonlinear interaction terms | SINDy 대표 예시 |
| Lorenz system | $(x,y,z)$ | chaotic nonlinear dynamics | trajectory prediction challenge |
| Duffing oscillator | $(x,v)$ | cubic nonlinearity | candidate-library 분리 |
| Forced pendulum | $(\theta,\omega)$ | trigonometric / control input | SINDYc 연결 |

### 10.2 Baselines

| Method | Query selection rule |
|---|---|
| Random | 후보 초기조건/제어입력을 무작위 선택 |
| Max variance | $Y_q$ 예측분산 최대 |
| Max disagreement | 후보 SINDy 모델 rollout 차이 최대 |
| Support entropy | SINDy support entropy 감소 최대 |
| E-SINDy active learning | ensemble uncertainty 기반 선택 |
| Ours: Active-SINDy-TVQ | EPIG + MDL + support + cost + risk |

### 10.3 Metrics

| Metric | Definition |
|---|---|
| Exact support recovery | true nonzero library terms recovered |
| Coefficient error | $\|\widehat{\Xi}-\Xi^\star\|_F / \|\Xi^\star\|_F$ |
| Rollout NRMSE | target trajectory prediction error |
| Query-to-recovery | exact support recovery까지 필요한 oracle calls |
| Library sparsity | selected term count |
| Verifier cost | simulation time + derivative estimation + fit time |
| Robustness | noise level별 recovery curve |

가장 중요한 그림은 다음 두 개다.

1. x축은 oracle query 수, y축은 rollout NRMSE 또는 exact support recovery.
2. x축은 noise level, y축은 recovery rate.

## 11. Static symbolic regression as secondary experiment

AI Feynman은 여전히 중요하지만, 본문에서는 SINDy 다음의 보조 실험으로 두는 것이 좋다. 이유는 SINDy가 “질문 선택”의 의미를 더 자연스럽게 만든다. 정적 함수회귀에서 질문은 입력점 $x$ 하나지만, SINDy에서 질문은 초기조건, 제어입력, 관측 horizon, sampling rate의 조합이므로 “실험 설계”라는 원고의 제목과 더 잘 맞는다.

AI Feynman 실험은 다음처럼 축소한다.

$$
y=f^\star(x)+\varepsilon,
$$

질문은

$$
q=x,
$$

응답은

$$
Y_q=f^\star(x).
$$

후보 식 posterior는 다음과 같이 둔다.

$$
w_t(h)
\propto
\exp
\left(
-\frac{1}{2\sigma^2}
\sum_{(x_i,y_i)\in D_t}
(y_i-h(x_i))^2
\right)
\exp(-\alpha L(h)).
$$

이 실험은 SINDy 실험의 “static limit”으로 소개하면 논문 구조가 깔끔해진다.

## 12. Lean 4 experiment

수학 실험은 SOTA 증명기가 되는 것이 아니라, “검증 가능한 보조정리 질문 선택”을 보여주는 파일럿으로 둔다.

보조정리 $\ell$의 TVQ는 다음과 같다.

$$
\operatorname{TVQ}^{\mathrm{Lean}}_t(\ell)
=
\lambda_E
\widehat{\operatorname{EPIG}}^{\mathrm{Lean}}_t(\ell)
+
\lambda_M
\widehat{\Delta L}^{\mathrm{proof}}_t(\ell)
+
\lambda_R
\widehat{R}_t(\ell)
-
\lambda_C
C_{\mathrm{Lean}}(\ell)
-
\lambda_U
U_{\mathrm{Lean}}(\ell).
$$

Lean proof complexity proxy는 다음처럼 둔다.

$$
L_{\mathrm{Lean}}(\ell)
=
\alpha_1 n_{\mathrm{ast}}(\ell)
+
\alpha_2 n_{\mathrm{premise}}(\ell)
+
\alpha_3 d_{\mathrm{ast}}(\ell)
+
\alpha_4 n_{\mathrm{sorry}}(\ell)
+
\alpha_5 \log(1+t_{\mathrm{verify}}(\ell)).
$$

평가 목표는 다음이다.

| Baseline | Description |
|---|---|
| Direct proof | 보조정리 없이 바로 증명 |
| Random lemma | 후보 lemma 중 무작위 선택 |
| Shortest lemma | 가장 짧은 lemma 선택 |
| Retrieval-only | 기존 mathlib lemma 검색만 사용 |
| LLM-ranked | LLM 판단으로 lemma 선택 |
| Ours: TVQ-Lean | proof complexity, reuse, verifier cost를 모두 고려 |

## 13. Related work insertion: SINDy paragraph

최종 논문의 Related Work에 아래 문단을 추가한다.

> **Sparse identification of nonlinear dynamics.** SINDy discovers governing equations of nonlinear dynamical systems by representing time derivatives as sparse linear combinations of nonlinear candidate functions [Brunton et al., 2016]. Its central assumption—that many physical systems are sparse in an appropriate function library—aligns closely with our MDL term, which rewards compact explanatory structures. SINDYc extends this framework to systems with forcing and control inputs [Brunton et al., 2016b], while implicit-SINDy handles rational and implicit dynamics [Mangan et al., 2016]. PySINDy provides a practical Python implementation with extensions for PDEs, implicit systems, constrained optimization, integral formulations, and ensembling [de Silva et al., 2020; Kaptanoglu et al., 2022]. Ensemble-SINDy is especially relevant because it uses bootstrap model ensembles to quantify uncertainty and has been shown to support active learning and control [Fasel et al., 2021]. Our work differs from these methods by treating data acquisition itself as a verifier-grounded question-selection problem: rather than only asking which sparse equation fits the data, we ask which next experiment makes the correct sparse equation easiest to identify.

## 14. Revised title options

가장 좋은 제목은 다음 둘 중 하나다.

1. **Truth-Discriminating Questions: Verifier-Grounded Active Discovery of Sparse Scientific Laws**
2. **Active-SINDy-TVQ: Verifier-Grounded Question Selection for Sparse Scientific Model Discovery**

첫 번째는 AI-for-Science 전체 메시지가 강하고, 두 번째는 SINDy 실험 중심 논문으로 더 구체적이다. 탑티어 학회에는 두 번째가 더 안전하다.

## 15. What to remove or weaken

| Current claim | Problem | Safer revision |
|---|---|---|
| AI의 괴델적 한계 | 철학적으로 과장되어 보일 수 있음 | finite-verifier limitation |
| Kolmogorov complexity로 안전성을 증명 | $K(\cdot)$ 계산 불가능 | MDL proxy motivated by algorithmic information |
| AI Feynman + Lean + Chemistry 모두 메인 | 범위 과다 | SINDy 메인, AI Feynman 보조, Lean 파일럿 |
| The AI Scientist 실패 | 공격적 표현 | autonomous agents expose grounding and self-evaluation challenges |
| MiniF2F SOTA 목표 | 학생 자원상 위험 | verifier-call reduction and lemma-selection efficiency |

## 16. Final experimental plan for a student

가장 현실적인 8주 계획은 다음이다.

| Week | Task | Output |
|---|---|---|
| 1 | Lorenz, Lotka–Volterra, Duffing oracle 구현 | `oracles.py` |
| 2 | PySINDy/E-SINDy fitting wrapper | `sindy_fit.py` |
| 3 | 후보 질문 생성: initial condition, control, horizon | `question_pool.py` |
| 4 | EPIG/TVQ estimator 구현 | `tvq.py` |
| 5 | baseline 구현 | `baselines.py` |
| 6 | 5개 시스템 × 5 seeds 실험 | raw logs |
| 7 | noise ablation, cost ablation | plots |
| 8 | 논문 초안 + appendix | workshop draft |

## References

- Brunton, S. L., Proctor, J. L., and Kutz, J. N. Discovering governing equations from data: Sparse identification of nonlinear dynamical systems. PNAS, 2016.
- Brunton, S. L., Proctor, J. L., and Kutz, J. N. Sparse identification of nonlinear dynamics with control. NOLCOS, 2016.
- Mangan, N. M., Brunton, S. L., Proctor, J. L., and Kutz, J. N. Inferring biological networks by sparse identification of nonlinear dynamics. IEEE Transactions on Molecular, Biological and Multi-Scale Communications, 2016.
- de Silva, B. M., Champion, K., Quade, M., Loiseau, J.-C., Kutz, J. N., and Brunton, S. L. PySINDy: A Python package for the sparse identification of nonlinear dynamics from data. Journal of Open Source Software, 2020.
- Kaptanoglu, A. A. et al. PySINDy: A comprehensive Python package for robust sparse system identification. Journal of Open Source Software, 2022.
- Fasel, U., Kutz, J. N., Brunton, B. W., and Brunton, S. L. Ensemble-SINDy: Robust sparse model discovery in the low-data, high-noise limit, with active learning and control. Proceedings of the Royal Society A, 2022.
- Bickford Smith, F., Kirsch, A., Farquhar, S., Gal, Y., Foster, A., and Rainforth, T. Prediction-Oriented Bayesian Active Learning. AISTATS, 2023.
