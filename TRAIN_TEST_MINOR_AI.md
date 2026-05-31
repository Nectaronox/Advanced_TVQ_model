# Minor AI 훈련/테스트 방법

이 문서는 TVQ 기반 minor AI를 직접 훈련하고 테스트하는 방법만 정리한 실행 안내서다.

## 1. 환경 확인

현재 프로젝트는 `C:\adp_lab` 기준으로 실행한다.

```powershell
cd C:\adp_lab
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
```

정상이라면 RTX 5080 Laptop GPU가 출력된다. PyTorch가 없다면 공식 PyTorch 설치 페이지에서 Windows, Pip, Python, CUDA 12.8 조합을 선택한다.

```powershell
.\.venv\Scripts\python.exe -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

## 2. 가장 빠른 스모크 테스트

다운로드 없이 synthetic spiral 데이터로 바로 실행할 수 있다.

```powershell
.\.venv\Scripts\python.exe train_minor_ai_tvq.py --dataset synthetic --rounds 1 --epochs-per-round 1 --initial-per-class 3 --query-size 6 --score-pool-size 64 --mc-passes 2 --batch-size 32 --output minor_ai_results_smoke --device auto
```

테스트:

```powershell
.\.venv\Scripts\python.exe test_minor_ai_tvq.py --checkpoint minor_ai_results_smoke\checkpoint_best.pt --output minor_ai_results_smoke\test_eval --device auto
```

## 3. 권장 기본 훈련

논문 아이디어를 가볍게 확인하려면 synthetic 데이터부터 시작한다.

```powershell
.\.venv\Scripts\python.exe train_minor_ai_tvq.py --dataset synthetic --policy tvq --rounds 3 --epochs-per-round 8 --initial-per-class 8 --query-size 48 --score-pool-size 2048 --mc-passes 8 --batch-size 128 --output minor_ai_results --device auto --amp
```

테스트:

```powershell
.\.venv\Scripts\python.exe test_minor_ai_tvq.py --checkpoint minor_ai_results\checkpoint_best.pt --output minor_ai_results\test_eval --device auto
```

MNIST에서 `rounds=6`, `query-size=128`, `initial-per-class=10`이면 최종 라벨 수는 868개뿐이다. 이 설정에서 정확도 `0.6`은 실행 오류라기보다 undertraining에 가깝다. MNIST 일반 CNN은 전체 60,000개 라벨을 쓰면 훨씬 높은 정확도가 나와야 하므로, TVQ 실험은 "적은 verified label로 얼마나 빨리 올라가느냐"를 봐야 한다.

MNIST에서 더 그럴듯한 active learning 실험을 하려면 라운드당 epoch를 늘린다.

```powershell
.\.venv\Scripts\python.exe train_minor_ai_tvq.py --dataset mnist --download --policy tvq --rounds 6 --initial-per-class 10 --query-size 128 --score-pool-size 4096 --mc-passes 8 --epochs-per-round 10 --batch-size 256 --dropout 0.10 --output minor_ai_results_mnist_tvq --device auto --amp
```

결과 파일:

- `minor_ai_results\active_history.csv`: 라운드별 정확도, 라벨 수, loss
- `minor_ai_results\query_log.csv`: TVQ가 선택한 질문 샘플과 점수 항목
- `minor_ai_results\active_history.png`: active learning 진행 그래프
- `minor_ai_results\checkpoint_best.pt`: 가장 좋은 checkpoint
- `minor_ai_results\test_eval\test_metrics.json`: 최종 테스트 지표
- `minor_ai_results\test_eval\test_predictions.csv`: 샘플 예측 결과

## 4. Random baseline과 비교

TVQ가 정말 라벨 효율이 좋은지 보려면 같은 조건에서 random 정책과 비교한다.

```powershell
.\.venv\Scripts\python.exe train_minor_ai_tvq.py --dataset synthetic --policy random --rounds 3 --epochs-per-round 8 --initial-per-class 8 --query-size 48 --batch-size 128 --output minor_ai_results_random --device auto --amp
```

또는 random 전용 wrapper를 쓴다.

```powershell
.\.venv\Scripts\python.exe train_random_active_ai.py --dataset mnist --download --rounds 6 --initial-per-class 10 --query-size 128 --epochs-per-round 10 --batch-size 256 --output minor_ai_results_mnist_random --device auto --amp
```

비교할 핵심 지표는 같은 verified label 수에서의 `test_acc`다.

```powershell
Get-Content minor_ai_results\active_history.csv
Get-Content minor_ai_results_random\active_history.csv
```

## 5. 일반 CNN baseline

일반 CNN baseline은 active question selection을 하지 않고, 주어진 라벨을 전부 사용한다. MNIST에서 이 baseline이 훨씬 높게 나와야 정상이다.

전체 MNIST 라벨 사용:

```powershell
.\.venv\Scripts\python.exe train_cnn_baseline.py --dataset mnist --download --epochs 5 --batch-size 256 --output minor_ai_results_mnist_cnn_full --device auto --amp
.\.venv\Scripts\python.exe test_minor_ai_tvq.py --checkpoint minor_ai_results_mnist_cnn_full\checkpoint_best.pt --output minor_ai_results_mnist_cnn_full\test_eval --device auto
```

TVQ와 같은 라벨 예산만 쓰는 CNN baseline:

```powershell
.\.venv\Scripts\python.exe train_cnn_baseline.py --dataset mnist --download --label-limit 868 --epochs 70 --batch-size 256 --output minor_ai_results_mnist_cnn_868 --device auto --amp
```

이 비교의 의미는 다르다.

- `cnn_full`: 전체 라벨을 쓰는 일반 supervised upper baseline
- `cnn_868`: active learning과 같은 라벨 수를 쓰는 supervised subset baseline
- `tvq_active`: 어떤 라벨을 물어볼지 TVQ가 고르는 active model
- `random_active`: 어떤 라벨을 물어볼지 random으로 고르는 active model

## 6. 세 모델 한 번에 비교

다음 명령은 TVQ active, random active, full CNN을 순서대로 돌리고 `comparison_summary.csv`를 만든다.

```powershell
.\.venv\Scripts\python.exe compare_minor_ai_models.py --dataset mnist --download --rounds 6 --initial-per-class 10 --query-size 128 --epochs-per-round 10 --cnn-epochs 5 --batch-size 256 --output minor_ai_compare_mnist --device auto --amp
```

같은 라벨 예산 CNN까지 추가하려면:

```powershell
.\.venv\Scripts\python.exe compare_minor_ai_models.py --dataset mnist --download --rounds 6 --initial-per-class 10 --query-size 128 --epochs-per-round 10 --cnn-epochs 5 --cnn-same-label-budget --batch-size 256 --output minor_ai_compare_mnist --device auto --amp
```

## 7. 무료 torchvision 데이터셋 사용

`torchvision` 데이터셋은 모델의 최종 과학 발견 능력을 증명하는 데이터가 아니라, TVQ active learning 루프가 실제 이미지 분류 문제에서도 작동하는지 확인하는 무료 벤치마크다.

MNIST:

```powershell
.\.venv\Scripts\python.exe train_minor_ai_tvq.py --dataset mnist --download --policy tvq --rounds 6 --initial-per-class 10 --query-size 128 --score-pool-size 4096 --mc-passes 8 --epochs-per-round 3 --batch-size 256 --output minor_ai_results_mnist --device auto --amp
```

FashionMNIST:

```powershell
.\.venv\Scripts\python.exe train_minor_ai_tvq.py --dataset fashionmnist --download --policy tvq --rounds 6 --initial-per-class 10 --query-size 128 --score-pool-size 4096 --mc-passes 8 --epochs-per-round 3 --batch-size 256 --output minor_ai_results_fashion --device auto --amp
```

CIFAR10:

```powershell
.\.venv\Scripts\python.exe train_minor_ai_tvq.py --dataset cifar10 --download --policy tvq --rounds 8 --initial-per-class 20 --query-size 256 --score-pool-size 8192 --mc-passes 8 --epochs-per-round 5 --batch-size 256 --output minor_ai_results_cifar10 --device auto --amp
```

## 8. torchvision 데이터셋이 결에 맞는가?

부분적으로 맞다.

맞는 부분:

- TVQ를 "어떤 질문을 검증기에게 던질까"로 해석할 수 있다.
- 이미지 샘플 하나가 질문 `q`가 된다.
- 정답 라벨이 verifier 응답 `V(q)`가 된다.
- TVQ가 random보다 적은 라벨로 높은 정확도에 도달하는지 실험할 수 있다.

다만 완전히 같은 결은 아니다.

- 원래 논문/시뮬레이션의 중심은 sparse scientific law discovery다.
- 기존 Active-SINDy-TVQ에서 질문은 초기조건, 관측 구간, 실험 조건이다.
- torchvision은 물리 법칙 발견이 아니라 supervised classification이다.

따라서 torchvision은 "minor AI 훈련 파이프라인 검증용 무료 데이터셋"으로는 좋다. 논문 본류에 가장 잘 맞는 데이터는 여전히 Duffing, Lorenz, Lotka-Volterra 같은 동역학 시뮬레이션 데이터다.

## 9. 주요 옵션

- `--dataset`: `synthetic`, `mnist`, `fashionmnist`, `cifar10`
- `--policy`: `tvq`, `entropy`, `bald`, `random`
- `--rounds`: active query 라운드 수
- `--initial-per-class`: 클래스별 초기 verified label 수
- `--query-size`: 라운드마다 새로 검증할 샘플 수
- `--score-pool-size`: TVQ 점수를 계산할 후보 샘플 수
- `--mc-passes`: MC-dropout uncertainty 계산 횟수
- `--epochs-per-round`: 라운드마다 학습 epoch 수
- `--amp`: CUDA mixed precision 사용
- `--output`: 결과 저장 폴더

## 10. 이 모델이 SINDy를 수행하는가?

아니다. `train_minor_ai_tvq.py`의 minor AI는 SINDy를 최소화하지 않는다.

현재 구조:

- 기존 논문 시뮬레이션: SINDy가 sparse dynamics를 fit하고 TVQ가 다음 초기조건을 고른다.
- 새 minor AI: CNN/MLP가 분류를 학습하고 TVQ가 다음 라벨 질문 샘플을 고른다.

즉, minor AI는 SINDy 논문 아이디어를 그대로 수행하는 모델이 아니라, TVQ 철학을 "라벨을 어떤 순서로 검증할까" 문제로 옮긴 실험이다. SINDy와 neural AI를 진짜로 합치려면, Active-SINDy-TVQ가 계산한 query 선택을 neural policy가 모방하거나 근사하도록 훈련하는 다음 단계가 필요하다.

## 11. 추천 실험 순서

1. `synthetic`으로 TVQ와 random을 비교한다.
2. `mnist`로 무료 이미지 데이터셋에서도 라벨 효율 차이가 나는지 본다.
3. `fashionmnist`로 조금 더 어려운 분류 문제를 본다.
4. `cifar10`으로 CNN이 필요한 작은 비전 문제를 본다.
5. 논문 본류로 돌아가려면 SINDy 시뮬레이션의 후보 질문 선택을 neural policy가 배우는 방향으로 확장한다.
