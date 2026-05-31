# NASA C-MAPSS TVQ + SINDy 실행 안내

이 문서는 `adp_lab/NASA_data`에 둔 NASA Turbofan Engine Degradation Simulation Data Set으로 TVQ + SINDy 모델을 훈련하고 테스트하는 방법을 정리한다.

## 1. 기존 simulation에서 verifier는 어디 있었나?

기존 Duffing/Lorenz/Lotka 시뮬레이션에서 verifier는 별도 파일명으로 크게 드러나지 않았지만, 실제 역할은 다음 함수들이 맡고 있었다.

- `integrator.py`의 `oracle_query(system, x0, ...)`
- `active_sindy_tvq_demo.py`의 `oracle(...)`

기존 루프는 다음 구조였다.

```text
1. TVQ/Fisher/random이 후보 질문 q를 고른다.
2. verifier/oracle이 q를 실행한다.
3. verifier가 trajectory와 derivative를 반환한다.
4. 반환된 verified data만 SINDy 학습 데이터 D_t에 추가된다.
```

즉, verifier는 "정답을 아는 시스템/실험 장치/시뮬레이터"였다. AI가 답을 직접 만든 것이 아니라, AI는 질문만 고르고 verifier가 데이터를 돌려줬다.

## 2. NASA 데이터에서 verifier를 어떻게 구현했나?

C-MAPSS에서는 임의 초기조건을 새로 시뮬레이션할 수 없다. 이미 생성된 엔진 trajectory 데이터셋이 있으므로, verifier를 offline oracle로 구현했다.

구현 파일:

- `nasa_tvq_sindy.py`
- 핵심 클래스: `CMAPSSVerifier`

여기서 질문 `q`는 다음이다.

```text
q = (engine unit id, cycle window)
```

예:

```text
train_u0042_c0040
```

의미:

```text
train split의 42번 엔진에서 cycle 40을 끝점으로 하는 sensor window를 보여달라
```

verifier가 반환하는 verified answer:

- PCA latent health-state trajectory `z(t)`
- numerical derivative `dz/dt`
- 해당 window 끝점의 RUL label
- unit/cycle metadata
- accepted/rejected 로그

훈련 코드는 verifier를 호출하기 전에는 그 window를 training set에 추가하지 않는다. TVQ scoring은 unlabeled pool의 sensor-derived latent preview `z(t)`는 볼 수 있지만, RUL label과 derivative `dz/dt`는 verifier query 이후에만 training에 들어간다. 모든 query는 `verifier_log.csv`에 남는다.

## 3. TVQ + SINDy 모델 구성

전체 모델은 세 부분으로 이루어진다.

1. Sensor-to-health-state 변환
   - C-MAPSS sensor들을 normalize한다.
   - PCA로 low-dimensional latent health state `z`를 만든다.

2. SINDy dynamics
   - verified windows만 사용해 sparse dynamics를 fit한다.
   - 형태:

```text
dz/dt = Theta(z) Xi
```

3. RUL prediction head
   - window summary, SINDy predicted derivative, SINDy residual, MDL complexity를 feature로 사용한다.
   - 작은 ridge regressor가 capped RUL을 예측한다.

TVQ-SINDy는 다음 후보 window를 고를 때 아래 항들을 본다.

- Fisher EPIG: target test windows 예측에 유용한 coefficient 방향인가
- Fisher gain: SINDy coefficient 정보를 많이 주는가
- ensemble disagreement: 현재 SINDy ensemble이 그 window에서 불확실한가
- diversity: 이미 verified된 window와 다른 영역인가
- verifier risk/cost: 너무 out-of-distribution이거나 비싼 질문인가

## 4. 빠른 스모크 실행

```powershell
cd C:\adp_lab
.\.venv\Scripts\python.exe train_nasa_tvq_sindy.py --subset FD001 --rounds 1 --initial-windows 8 --query-size 4 --score-pool-size 80 --max-candidate-windows 300 --window-size 20 --stride 10 --latent-dim 3 --output nasa_tvq_sindy_smoke --policy tvq_sindy
```

테스트:

```powershell
.\.venv\Scripts\python.exe test_nasa_tvq_sindy.py --checkpoint nasa_tvq_sindy_smoke\checkpoint.json --output nasa_tvq_sindy_smoke\test_eval
```

스모크 실행에서 확인한 결과:

```text
Dataset: FD001
initial verified windows: 8
final verified windows: 12
RMSE: 약 30.51
MAE: 약 24.13
```

이 값은 작은 smoke run 결과다. 성능 주장용 수치가 아니다.

## 5. 권장 TVQ-SINDy 실행

```powershell
.\.venv\Scripts\python.exe train_nasa_tvq_sindy.py --subset FD001 --policy tvq_sindy_rul --rounds 6 --initial-windows 32 --query-size 32 --score-pool-size 1500 --max-candidate-windows 5000 --window-size 30 --stride 5 --latent-dim 3 --output nasa_tvq_sindy_rul_fd001
```

테스트:

```powershell
.\.venv\Scripts\python.exe test_nasa_tvq_sindy.py --checkpoint nasa_tvq_sindy_rul_fd001\checkpoint.json --output nasa_tvq_sindy_rul_fd001\test_eval
```

## 6. Random/Fisher baseline 비교

여러 seed를 한 번에 비교하려면:

```powershell
.\.venv\Scripts\python.exe compare_nasa_tvq_sindy.py --seeds 5 --rounds 6 --output nasa_compare_fd001
```

이미 실행한 FD001 `seed=0..4`, `rounds=6`, `224` verified windows 비교에서는 random이 가장 좋았다. 다만 RUL target proxy를 넣은 `tvq_sindy_rul`은 기존 `tvq_sindy`보다 개선되었다.

| Policy | Mean RMSE | Mean MAE | Mean NASA score |
|---|---:|---:|---:|
| random | 17.017 | 13.855 | 490.870 |
| tvq_sindy_rul | 17.943 | 14.804 | 524.410 |
| disagreement | 19.347 | 16.051 | 722.266 |
| tvq_sindy | 19.626 | 16.485 | 637.569 |
| fisher | 20.872 | 17.754 | 651.666 |

이 결과는 현재 NASA용 TVQ-SINDy-RUL acquisition이 RUL 성능과 완전히 정렬되지는 않았다는 뜻이다. 즉, RUL uncertainty와 test-distribution coverage를 넣으면 기존 SINDy-centric TVQ보다 좋아지지만, FD001의 이 예산에서는 random coverage가 여전히 더 강한 baseline이다.

Random:

```powershell
.\.venv\Scripts\python.exe train_nasa_tvq_sindy.py --subset FD001 --policy random --rounds 6 --initial-windows 32 --query-size 32 --score-pool-size 1500 --max-candidate-windows 5000 --window-size 30 --stride 5 --latent-dim 3 --output nasa_random_sindy_fd001
```

Fisher-only:

```powershell
.\.venv\Scripts\python.exe train_nasa_tvq_sindy.py --subset FD001 --policy fisher --rounds 6 --initial-windows 32 --query-size 32 --score-pool-size 1500 --max-candidate-windows 5000 --window-size 30 --stride 5 --latent-dim 3 --output nasa_fisher_sindy_fd001
```

Disagreement-only:

```powershell
.\.venv\Scripts\python.exe train_nasa_tvq_sindy.py --subset FD001 --policy disagreement --rounds 6 --initial-windows 32 --query-size 32 --score-pool-size 1500 --max-candidate-windows 5000 --window-size 30 --stride 5 --latent-dim 3 --output nasa_disagreement_sindy_fd001
```

비교할 파일:

- `history.csv`: round별 RMSE/MAE/NASA score
- `query_log.csv`: 선택된 질문과 TVQ/Fisher/uncertainty score
- `verifier_log.csv`: verifier가 실제 accepted한 질문
- `sindy_equations.txt`: 최종 sparse latent dynamics
- `test_predictions.csv`: test unit별 RUL 예측
- `summary.json`: 최종 요약

## 7. 중요한 해석

이 구현은 완전한 물리 first-principles 모델은 아니다. C-MAPSS sensor data를 PCA latent health state로 압축한 뒤, 그 latent dynamics를 SINDy로 sparse하게 근사한다.

따라서 논문적으로 정확한 표현은 다음이다.

> We implement an offline verifier-grounded TVQ-SINDy learner on C-MAPSS, where the verifier reveals selected engine degradation windows and RUL targets, SINDy models sparse latent health-state dynamics, and TVQ chooses which windows to verify next.

가장 중요한 점은 verifier 단계가 사라진 것이 아니라, `CMAPSSVerifier.query(q)`로 명시적으로 구현되었다는 것이다.
