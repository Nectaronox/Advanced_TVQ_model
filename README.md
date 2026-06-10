# Truth-Discriminating Questions / Active-SINDy-TVQ Lab

이 저장소는 "AI가 정답을 직접 주장하는 대신, 외부 검증기가 진실을 잘 드러내게 하는 질문을 고른다"는 아이디어를 실험하는 작업 공간이다.

핵심 이름은 TVQ, Truth-discriminating Value of Questions다.

## 1. 전체 아이디어

논문의 중심 주장은 다음이다.

> AI의 가장 안전한 과학적 역할은 정답 생성기가 아니라 질문 선택기다.

여기서 질문 `q`는 자연어 질문만 뜻하지 않는다. 물리 실험에서는 초기조건, 관측 시간, 측정 변수, 제어입력이 질문이 될 수 있다. 머신러닝에서는 어떤 샘플의 라벨을 물어볼지가 질문이 될 수 있다.

구조는 다음과 같다.

- `q`: AI가 고른 질문
- `V(q)`: 외부 검증기의 응답
- `D_t`: 지금까지 검증된 데이터
- `K_t`: 검증을 통과해 지식 상태에 들어간 내용
- `TVQ(q)`: 질문이 진실을 얼마나 잘 구분하게 만드는지의 점수

이 프로젝트에서는 이 아이디어를 세 층으로 구현한다.

1. Active-SINDy-TVQ 시뮬레이션
2. Lean 4 verifier soundness skeleton
3. TVQ 기반 minor AI 훈련 코드
4. NASA C-MAPSS TVQ + SINDy degradation experiment

## 2. 논문 파일

- `최종논문_Truth_Discriminating_Questions.md`: 최종 논문 초안
- `논문개선_수식수정_SINDy통합_v2.md`: SINDy/EPIG/TVQ 수식 개선본
- `paper_improvement_patch.md`: 수식과 실험 개선 메모
- `result.md`: 기존 작업 결과 요약

논문에서 가장 중요한 실험 문장은 다음이다.

> Duffing oscillator에서 낮은 진폭 데이터만 보면 cubic term이 잘 보이지 않는다. TVQ는 더 정보적인 초기조건을 골라 hidden cubic term을 random보다 빠르게 드러낸다.

## 3. Active-SINDy-TVQ 시뮬레이션

기존 시뮬레이션은 sparse dynamics discovery를 다룬다. 즉, 관측 trajectory로부터 다음 형태의 지배방정식을 찾는다.

```text
dx/dt = f(x)
```

SINDy는 후보 함수 라이브러리에서 sparse coefficient를 찾는다. TVQ는 "다음에 어떤 초기조건을 실험해야 올바른 sparse law가 빨리 드러나는가"를 고른다.

주요 파일:

- `systems.py`: Duffing, Lorenz, Lotka-Volterra 등 동역학 시스템 정의
- `integrator.py`: oracle query와 numerical integration
- `sindy_engine.py`: STLSQ, Ensemble-SINDy, support posterior, Fisher 정보
- `acquisition.py`: TVQ+, Fisher, random 등 query selection 정책
- `experiment_runner.py`: system, policy, seed, noise별 실험 실행
- `run_all_experiments.py`: 전체 실험 CLI
- `active_sindy_tvq_demo.py`: Duffing 중심 데모
- `metrics.py`: coefficient error, support recovery, rollout NRMSE
- `visualization.py`: plot/table 생성

빠른 Duffing 데모:

```powershell
.\.venv\Scripts\python.exe active_sindy_tvq_demo.py --output results_demo
```

여러 시스템 스모크 실험:

```powershell
.\.venv\Scripts\python.exe run_all_experiments.py --quick --budget 1 --output results_verify
```

논문용에 가까운 핵심 실험:

```powershell
.\.venv\Scripts\python.exe run_all_experiments.py --systems duffing lotka lorenz --policies random fisher tvq_plus --seeds 12 --budget 4 --output paper_results_core
```

## 4. Lean verifier

`TruthVerifier` 폴더는 TVQ가 무엇을 고르든 지식 상태에 들어가는 것은 verifier를 통과해야 한다는 soundness 구조를 Lean 4로 확인하는 파일럿이다.

주요 파일:

- `TruthVerifier/Basic.lean`: sound verifier와 knowledge update
- `TruthVerifier/Convergence.lean`: finite hypothesis filtering skeleton
- `TruthVerifier/Experiment.lean`: toy finite-law filtering experiment
- `TruthVerifier/ExperimentMain.lean`: Lean 실험 요약 출력 진입점
- `TruthVerifier/TVQ.lean`: TVQ selection이 soundness update와 분리되어 있음을 표현

검증:

```powershell
cd TruthVerifier
lake build
```

Lean은 "TVQ가 항상 가장 빠르다"를 증명하지 않는다. Lean이 확인하는 것은 "검증기를 통과한 것만 지식에 넣으면 soundness가 보존된다"는 구조다.

Lean 실험 실행:

```powershell
.\.venv\Scripts\python.exe run_lean_experiment.py --output lean_experiment_results
```

이 실험은 작은 후보 법칙 집합 `[linear, cubic, drag]`에서 query별 verified observation이 어떤 후보를 남기는지 Lean으로 확인한다. toy TVQ 점수가 가장 높은 `high_amplitude` query는 cubic 후보만 남기며, 결과는 `lean_experiment_results/lean_experiment_summary.csv`와 `lean_experiment_results/lean_experiment_stdout.txt`에 저장된다.

## 5. Minor AI 훈련 코드

새로 추가한 minor AI는 TVQ 아이디어를 작은 neural classifier로 옮긴 것이다.

여기서는 다음처럼 대응시킨다.

- 질문 `q`: 아직 라벨을 보지 않은 샘플
- 검증기 `V(q)`: 데이터셋이 제공하는 정답 라벨
- 지식 상태 `D_t`: 지금까지 라벨을 확인한 subset
- minor AI: verified label만 가지고 훈련되는 작은 MLP/CNN
- TVQ 점수: predictive entropy + epistemic uncertainty + class balance + diversity - cost

주요 파일:

- `minor_ai/tvq_active_learning.py`: 모델, 데이터셋, TVQ scoring, training helper
- `train_minor_ai_tvq.py`: 훈련 CLI
- `train_random_active_ai.py`: random query selection active baseline
- `train_cnn_baseline.py`: 일반 supervised CNN/MLP baseline
- `compare_minor_ai_models.py`: TVQ, random, CNN 비교 실행기
- `test_minor_ai_tvq.py`: 테스트 CLI
- `TRAIN_TEST_MINOR_AI.md`: 자세한 훈련/테스트 안내
- `README_minor_ai_tvq.md`: minor AI 간단 안내
- `requirements-minor-ai.txt`: PyTorch 설치 참고

가장 빠른 실행:

```powershell
.\.venv\Scripts\python.exe train_minor_ai_tvq.py --dataset synthetic --rounds 1 --epochs-per-round 1 --initial-per-class 3 --query-size 6 --score-pool-size 64 --mc-passes 2 --batch-size 32 --output minor_ai_results_smoke --device auto
.\.venv\Scripts\python.exe test_minor_ai_tvq.py --checkpoint minor_ai_results_smoke\checkpoint_best.pt --output minor_ai_results_smoke\test_eval --device auto
```

권장 실행:

```powershell
.\.venv\Scripts\python.exe train_minor_ai_tvq.py --dataset synthetic --policy tvq --rounds 3 --epochs-per-round 8 --initial-per-class 8 --query-size 48 --score-pool-size 2048 --mc-passes 8 --batch-size 128 --output minor_ai_results --device auto --amp
.\.venv\Scripts\python.exe test_minor_ai_tvq.py --checkpoint minor_ai_results\checkpoint_best.pt --output minor_ai_results\test_eval --device auto
```

MNIST에서 active setting으로 `868`개 정도의 라벨만 쓰고 정확도 `0.6` 근처가 나오는 것은 실행 오류라기보다 undertraining/low-label regime으로 보는 것이 맞다. 일반 CNN이 전체 MNIST 라벨을 쓰면 훨씬 높은 정확도가 나와야 정상이다. 그래서 비교는 최소 세 가지를 같이 봐야 한다.

```powershell
.\.venv\Scripts\python.exe compare_minor_ai_models.py --dataset mnist --download --rounds 6 --initial-per-class 10 --query-size 128 --epochs-per-round 10 --cnn-epochs 5 --batch-size 256 --output minor_ai_compare_mnist --device auto --amp
```

비교 대상:

- `tvq_active`: TVQ가 다음 라벨 질문을 선택
- `random_active`: random으로 다음 라벨 질문을 선택
- `cnn_full`: 전체 라벨을 쓰는 일반 supervised CNN
- `cnn_same_label_budget`: 옵션으로 추가 가능한 같은 라벨 수 CNN baseline

중요한 점은 이 minor AI가 SINDy 자체를 수행하지 않는다는 것이다. 기존 논문 시뮬레이션은 SINDy가 sparse dynamics를 fit하고 TVQ가 초기조건을 고른다. 새 minor AI는 CNN/MLP가 분류를 학습하고 TVQ가 라벨을 물어볼 샘플을 고른다. 둘은 같은 TVQ 철학을 공유하지만 같은 모델은 아니다.

## 6. NASA C-MAPSS TVQ + SINDy

`NASA_data`에 둔 NASA Turbofan Engine Degradation Simulation Data Set을 사용하는 물리 시계열 실험이다. 여기서는 질문 `q`가 엔진 cycle window이고, verifier는 그 window의 sensor trajectory, derivative, RUL truth를 열어주는 offline oracle이다.

주요 파일:

- `nasa_tvq_sindy.py`: C-MAPSS loader, verifier, SINDy, TVQ scoring, RUL regressor
- `train_nasa_tvq_sindy.py`: 훈련/active query loop
- `test_nasa_tvq_sindy.py`: checkpoint 평가
- `compare_nasa_tvq_sindy.py`: 여러 seed/policy 비교 실행기
- `NASA_TVQ_SINDY_README.md`: 자세한 실행 안내

빠른 실행:

```powershell
.\.venv\Scripts\python.exe train_nasa_tvq_sindy.py --subset FD001 --rounds 1 --initial-windows 8 --query-size 4 --score-pool-size 80 --max-candidate-windows 300 --window-size 20 --stride 10 --latent-dim 3 --output nasa_tvq_sindy_smoke --policy tvq_sindy
.\.venv\Scripts\python.exe test_nasa_tvq_sindy.py --checkpoint nasa_tvq_sindy_smoke\checkpoint.json --output nasa_tvq_sindy_smoke\test_eval
```

권장 비교:

```powershell
.\.venv\Scripts\python.exe train_nasa_tvq_sindy.py --subset FD001 --policy tvq_sindy_rul --rounds 6 --initial-windows 32 --query-size 32 --score-pool-size 1500 --max-candidate-windows 5000 --window-size 30 --stride 5 --latent-dim 3 --output nasa_tvq_sindy_rul_fd001
.\.venv\Scripts\python.exe train_nasa_tvq_sindy.py --subset FD001 --policy random --rounds 6 --initial-windows 32 --query-size 32 --score-pool-size 1500 --max-candidate-windows 5000 --window-size 30 --stride 5 --latent-dim 3 --output nasa_random_sindy_fd001
```

현재 FD001, seed 0..4, 224 verified windows 비교에서는 `tvq_sindy_rul`이 기존 `tvq_sindy`보다 좋아졌지만 random보다 약간 뒤처졌다. 이 결과는 논문에서 부정적/진단적 결과로 정직하게 보고한다.

## 7. torchvision 데이터셋은 결에 맞는가?

결론부터 말하면, 부분적으로 맞다.

맞는 이유:

- TVQ를 active learning으로 해석할 수 있다.
- 이미지 샘플 하나를 질문 `q`로 볼 수 있다.
- 라벨을 verifier 응답 `V(q)`로 볼 수 있다.
- random보다 적은 verified label로 높은 정확도에 도달하는지 비교할 수 있다.

안 맞는 부분:

- torchvision의 MNIST, FashionMNIST, CIFAR10은 이미지 분류 데이터셋이다.
- 원래 논문 중심은 sparse scientific law discovery다.
- 따라서 torchvision은 논문 본류 실험이라기보다 minor AI 훈련 파이프라인을 검증하는 무료 benchmark다.

추천 해석:

- `synthetic`: TVQ active learning 구조를 가장 빠르게 확인
- `mnist`: 무료 이미지 데이터에서 label efficiency 확인
- `fashionmnist`: MNIST보다 조금 더 어려운 분류 실험
- `cifar10`: 작은 CNN이 필요한 비전 실험
- `duffing/lorenz/lotka`: 논문 본류와 가장 잘 맞는 과학 발견 실험

## 8. 현재 검증된 실행 상태

이 작업 공간에서 확인한 상태:

- PyTorch CUDA 설치 완료
- CUDA 인식 완료
- GPU: NVIDIA GeForce RTX 5080 Laptop GPU
- synthetic minor AI 스모크 훈련 완료
- checkpoint 테스트 완료
- NASA FD001 TVQ-SINDy 스모크 훈련 완료
- NASA checkpoint 테스트 완료
- AST 문법 검증 완료

스모크 결과 예:

```text
dataset: synthetic spiral
device: cuda
initial labels: 9
final labels: 15
test_acc: 약 0.545
```

이 숫자는 매우 작은 스모크 테스트 결과다. 성능 주장을 하려면 같은 조건에서 `tvq`와 `random`을 여러 seed로 비교해야 한다.

## 9. 결과 폴더

기존 시뮬레이션 결과:

- `results_demo`
- `paper_results_demo`
- `paper_results_core`
- `results_verify`
- `final_result`

minor AI 결과:

- `minor_ai_results_smoke`
- `minor_ai_results_smoke_clean`
- 앞으로 실행하면 `minor_ai_results`, `minor_ai_results_random`, `minor_ai_results_mnist` 등이 생성된다.

NASA TVQ-SINDy 결과:

- `nasa_tvq_sindy_smoke`
- 앞으로 실행하면 `nasa_tvq_sindy_fd001`, `nasa_random_sindy_fd001` 등이 생성된다.

## 10. 다음 연구 방향

가장 자연스러운 다음 단계는 minor AI를 단순 분류기가 아니라 TVQ policy learner로 키우는 것이다.

가능한 방향:

1. Active-SINDy-TVQ가 계산한 좋은 query를 teacher signal로 삼아 neural policy를 훈련한다.
2. Duffing/Lorenz/Lotka 후보 초기조건을 이미지 샘플처럼 pool로 두고, neural policy가 다음 실험을 고르게 한다.
3. TVQ 계산 비용이 큰 경우, minor AI가 TVQ score를 근사하도록 distillation한다.
4. random, Fisher, analytic TVQ, neural-TVQ policy를 같은 budget에서 비교한다.

이 방향이 논문과 가장 잘 맞는다. torchvision은 훈련 파이프라인 검증용이고, 실제 논문 기여로 연결하려면 동역학 시뮬레이션 쪽으로 neural policy를 붙이는 것이 좋다.

## 11. 외부 참고

- PyTorch 설치: https://pytorch.org/get-started/locally/
- torchvision datasets: https://docs.pytorch.org/vision/main/datasets.html
