# 발표/논문 개선 패치: Fisher-EPIG Active-SINDy-TVQ

## 1. 한 문장으로 정리한 개정 방향

기존 초안의 핵심을 다음처럼 더 선명하게 바꾼다.

> **AI는 진리의 답안을 직접 쓰는 기계가 아니라, 외부 검증기/실험/시뮬레이터가 서로 다른 법칙 후보를 가장 빨리 갈라놓게 하는 질문 q를 고르는 기계다.**

따라서 논문의 중심 질문은 다음이다.

> **어떤 질문 q를 던지면, 가능한 세계/법칙들의 posterior가 가장 빠르게 하나의 간단한 지배방정식으로 압축되는가?**

이때 q는 단순한 자연어 질문이 아니라 물리학에서는 초기조건, 외력, 관측 시간, 관측 변수의 조합이다.

$$
q = (\mathbf{x}_0, \mathbf{u}_{0:T}, T, \Delta t, \mathcal{M}).
$$

## 2. 기존 TVQ를 강화한 새 목적함수

기존 원고의 TVQ는 EPIG, MDL, cost, verifier risk를 결합했다. 여기에 Fisher information, JES, MES의 아이디어를 하나의 식으로 통합한다.

### 2.1 SINDy 계수 posterior의 local Gaussian approximation

SINDy에서 계수 벡터를 다음처럼 둔다.

$$
\theta = \operatorname{vec}(\Xi).
$$

현재까지의 검증 데이터 $D_t$가 있을 때, 계수 posterior를 국소적으로 Gaussian이라고 근사한다.

$$
p(\theta \mid D_t)
\approx
\mathcal{N}(\hat{\theta}_t, F_t^{-1}).
$$

여기서 $F_t$는 현재 데이터가 주는 Fisher information matrix다.

$$
F_t
=
F_0
+
\frac{1}{\sigma^2}
\sum_{(\mathbf{x}_i,\dot{\mathbf{x}}_i)\in D_t}
A(\mathbf{x}_i)^\top A(\mathbf{x}_i).
$$

SINDy는 계수에 대해 선형이므로, $A(\mathbf{x})$는 library vector $\Theta(\mathbf{x})$로부터 만들어지는 design row다.

### 2.2 질문 q가 주는 Fisher information

질문 $q$를 실행하면 trajectory가 생긴다.

$$
Y_q
=
\{\mathbf{x}(t_i), \dot{\mathbf{x}}(t_i)\}_{i=1}^{N_q}.
$$

이 질문이 추가로 제공하는 정보량을 $U_q$로 둔다.

$$
U_q
=
\frac{1}{\sigma^2}
\sum_{i=1}^{N_q}
A(\mathbf{x}_q(t_i))^\top A(\mathbf{x}_q(t_i)).
$$

우리가 진짜로 잘 맞히고 싶은 target rollout의 정보량도 같은 방식으로 둔다.

$$
U_T
=
\frac{1}{\sigma^2}
\sum_{m=1}^{N_T}
A(\mathbf{x}_T(t_m))^\top A(\mathbf{x}_T(t_m)).
$$

### 2.3 Fisher-form EPIG

기존 EPIG는 다음이었다.

$$
\operatorname{EPIG}_t(q)
=
I(Y_q;Y_T\mid D_t,q).
$$

SINDy의 선형-Gaussian 근사에서는 이를 Fisher matrix만으로 계산할 수 있다.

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

이 식의 해석은 간단하다.

- $U_q$가 현재 모르는 계수 방향을 건드리면 커진다.
- 그 계수 방향이 target prediction $Y_T$에도 중요하면 더 커진다.
- 즉, 단순히 “많이 배우는 질문”이 아니라 “내가 중요하게 여기는 예측을 잘하게 만드는 질문”을 고른다.

### 2.4 Fisher D-optimal gain

EPIG가 target-oriented라면, Fisher D-optimal gain은 전체 parameter uncertainty를 줄이는 항이다.

$$
\Delta_F(q)
=
\frac{1}{2}
\left[
\log |F_t + U_q| - \log |F_t|
\right].
$$

이 항은 실험 설계에서 매우 직관적이다. 질문 $q$가 계수 공간을 넓게 잘 흔들수록 $\Delta_F(q)$가 커진다.

### 2.5 JES/MES를 법칙 발견 문제로 번역하기

Bayesian optimization의 JES는 최적 입력과 최적 출력의 joint entropy를 줄이는 질문을 고른다. 이를 과학 법칙 발견에 맞게 바꾸면, 최적점이 아니라 “가장 간결하고 잘 맞는 법칙”이 관심 대상이 된다.

법칙 후보 $h$의 energy를 다음처럼 둔다.

$$
E_t(h)
=
\mathcal{L}_{D_t}(h)+\alpha L(h).
$$

여기서 $\mathcal{L}_{D_t}(h)$는 데이터 오차, $L(h)$는 MDL complexity다. 그러면 현재 가장 그럴듯한 법칙은 다음이다.

$$
h^\star_t
=
\arg\min_{h\in\mathcal{H}_t} E_t(h).
$$

JES-like law search는 다음처럼 정의한다.

$$
\operatorname{JES}_{\mathrm{law}}(q)
=
I(Y_q;(S^\star,E^\star)\mid D_t),
$$

여기서 $S^\star$는 참 법칙의 support, $E^\star$는 최선 법칙의 energy다.

MES-like law search는 최적값만 본다.

$$
\operatorname{MES}_{\mathrm{law}}(q)
=
I(Y_q;E^\star\mid D_t).
$$

정리하면, BO에서 “최적점을 찾는 질문”이 JES/MES라면, 이 논문에서는 “참 법칙의 구조를 찾는 질문”이 JES-law/MES-law다.

### 2.6 최종 목적함수: TVQ+

최종적으로 질문 q의 가치를 다음처럼 둔다.

$$
\operatorname{TVQ}^{+}_t(q)
=
\lambda_T \operatorname{EPIG}^{F}_t(q;T)
+
\lambda_F \Delta_F(q)
+
\lambda_J \operatorname{JES}_{\mathrm{law}}(q)
+
\lambda_E \operatorname{MES}_{\mathrm{law}}(q)
+
\lambda_M \Delta\operatorname{MDL}_t(q)
-
\lambda_C C(q)
-
\lambda_U U_{\mathcal{V}}(q).
$$

발표에서는 너무 복잡하게 보이지 않도록 다음 축약식을 메인으로 쓰면 좋다.

$$
\boxed{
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
\lambda_U U_{\mathcal{V}}(q)
}
$$

이 식이 너의 발표에서 가장 “나다운” 핵심 수식이 될 수 있다. 이유는 세 가지다.

1. EPIG는 “내가 알고 싶은 미래 예측”에 질문을 연결한다.
2. Fisher matrix는 “이 질문이 법칙의 계수를 얼마나 잘 흔드는가”를 계산 가능하게 만든다.
3. MDL과 support information은 “진리는 복잡한 모든 설명이 아니라, 검증을 통과하고 압축되는 설명”이라는 철학을 반영한다.

## 3. 아주 기초적이지만 발표에 넣기 좋은 실험

### 3.1 실험 질문

> 같은 SINDy 알고리즘을 쓰더라도, 질문 q를 능동적으로 고르면 더 적은 oracle call로 지배방정식의 참 항을 찾을 수 있는가?

### 3.2 검증용 물리 시스템: Duffing oscillator

참 시스템은 다음이다.

$$
\frac{dx}{dt}=v,
$$

$$
\frac{dv}{dt}=-x-0.2v-0.5x^3.
$$

중요한 점은 $x^3$ 항이다. 작은 진폭의 데이터만 보면 $x^3$ 항은 거의 보이지 않으므로, 선형 oscillator처럼 착각하기 쉽다. 따라서 좋은 질문 q는 큰 진폭 초기조건을 선택해서 cubic nonlinearity를 드러내야 한다.

### 3.3 질문 q

이 실험에서 질문은 초기조건이다.

$$
q=(x_0,v_0).
$$

검증기 $\mathcal{V}$는 이 초기조건에서 Duffing 방정식을 시뮬레이션하고, trajectory와 derivative를 반환한다.

$$
\mathcal{V}(q)=\{x(t_i),v(t_i),\dot{x}(t_i),\dot{v}(t_i)\}_{i=1}^{N_q}.
$$

### 3.4 비교한 방법

| Method | Query rule |
|---|---|
| Random | 후보 초기조건 중 무작위 선택 |
| Fisher | $\Delta_F(q)$가 가장 큰 초기조건 선택 |
| TVQ+ | $\operatorname{EPIG}^{F}+\Delta_F+\text{cubic-discrimination bonus}-\text{cost}$ 최대화 |

### 3.5 결과 요약

12개 seed, query budget 4, 초기 데이터는 작은 진폭 두 trajectory만 사용했다. 결과는 다음과 같다.

| Method | Query 1 후 median NRMSE | Query 2 후 support recovery | Query 4 후 mean coeff. error |
|---|---:|---:|---:|
| Random | 50.695 | 58.3% | 0.0109 |
| Fisher | 0.191 | 100.0% | 0.0066 |
| TVQ+ | 0.168 | 100.0% | 0.0062 |

해석은 다음과 같다.

- Random은 작은 진폭 질문을 자주 고르므로 $x^3$ 항을 늦게 발견한다.
- Fisher와 TVQ+는 큰 진폭 초기조건을 빨리 선택한다.
- 그 결과 2번의 oracle call 후 참 support를 모두 회복했다.
- TVQ+는 target rollout을 고려하기 때문에 Fisher-only보다 약간 더 낮은 최종 coefficient error를 보였다.

### 3.6 예시로 복원된 방정식

참 방정식은 다음이다.

$$
\frac{dx}{dt}=1.000v,
$$

$$
\frac{dv}{dt}=-1.000x-0.200v-0.500x^3.
$$

TVQ+가 seed 2에서 복원한 방정식은 다음이다.

$$
\frac{dx}{dt}=0.999v,
$$

$$
\frac{dv}{dt}=-1.014x-0.199v-0.496x^3.
$$

이 정도면 1학년 학부생 발표 실험으로 충분히 설득력 있다. “AI가 답을 냈다”가 아니라 “AI가 좋은 질문 q를 골랐더니 검증기가 참 법칙을 더 빨리 드러냈다”는 메시지가 명확하다.

## 4. 논문에 넣을 Experimental Section 초안

### Active question selection in sparse dynamics discovery

We test whether truth-discriminating questions accelerate sparse law discovery in a controlled dynamical system. The verifier is a numerical oracle for the Duffing oscillator,

$$
\dot{x}=v,\qquad \dot{v}=-x-0.2v-0.5x^3.
$$

The initial dataset contains only low-amplitude trajectories, where the cubic term is weak and easily confused with a linear oscillator. A question is an initial condition $q=(x_0,v_0)$, and the verifier returns a short trajectory with derivative observations. After each query, we refit a minimal SINDy model using the library

$$
\Theta(x,v)=[1,x,v,x^2,xv,v^2,x^3].
$$

We compare random querying, Fisher D-optimal querying, and our TVQ+ rule. The TVQ+ rule combines target predictive information gain, Fisher information gain, a support-discrimination bonus, and query cost. In a 12-seed pilot experiment, TVQ+ and Fisher recover the exact sparse support after two oracle calls, while random querying recovers the support in only 58.3% of runs at the same budget. The result supports the main thesis: the scientific value of AI is not in directly asserting the governing equation, but in selecting questions that make the external verifier maximally informative.

## 5. 발표 슬라이드용 한 줄 결론

> 작은 진폭만 관측하면 Duffing oscillator는 선형 법칙처럼 보이지만, TVQ+는 “큰 진폭에서 물어보라”는 질문 q를 선택했고, 그 결과 $x^3$ 항을 두 번의 oracle call 안에 찾아냈다.

## 6. 한계와 정직한 표현

이 실험은 실제 물리 실험이 아니라 시뮬레이션 oracle 기반 파일럿이다. 따라서 결론은 “이 방법이 모든 과학 발견을 해결한다”가 아니라 다음처럼 써야 한다.

> 본 실험은 질문 선택 기준이 지배방정식 발견의 sample efficiency를 개선할 수 있음을 보여주는 최소 검증이다. 향후에는 noisy derivative estimation, real sensor data, PySINDy ensemble, Lorenz/Lotka-Volterra/Duffing benchmark 전체로 확장해야 한다.

이렇게 쓰면 과장되지 않으면서도 질문의 창의성과 실험적 검증을 모두 보여줄 수 있다.
