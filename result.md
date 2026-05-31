# 작업 결과 정리

작성일: 2026-05-25

## 읽은 문서

- `논문개선_수식수정_SINDy통합_v2.md`
  - 핵심 방향은 AI를 정답 생성기가 아니라 외부 검증기가 진실을 잘 드러내게 하는 질문 선택기로 두는 것이다.
  - SINDy 기반 Active-SINDy-TVQ를 중심 실험축으로 삼고, EPIG/MDL/support gain/cost/verifier risk를 결합하는 구조를 확인했다.
- `paper_improvement_patch.md`
  - Fisher-form EPIG, Fisher D-optimal gain, JES/MES-law 해석, TVQ+ 목적함수, Duffing oscillator 파일럿 실험 결과를 확인했다.
  - 코드 개선은 이 문서의 의도인 “좋은 초기조건 질문으로 희소 지배방정식을 더 빨리 찾기”에 맞춰 진행했다.

## 바로잡은 오류

- `active_sindy_tvq_demo.py`
  - 기본 출력 경로가 Windows에서 권한 오류를 내는 `/mnt/data`로 되어 있던 문제를 `results_demo`로 수정했다.
  - `--output` CLI 옵션을 추가해 결과 저장 위치를 명시할 수 있게 했다.
  - STLSQ 선형해법에 `np.linalg.solve` 실패 시 `np.linalg.lstsq` fallback을 추가했다.

- `TruthVerifier`
  - `lakefile.lean`의 Lean 모듈 루트가 실제 파일 배치와 맞지 않아 `lake build`가 모듈을 찾지 못하던 문제를 수정했다.
  - Lean 4.8에서 맞지 않는 induction alternative 이름을 고쳤다.
  - `Convergence.lean`의 미선언 타입 변수와 없는 리스트 길이 정리를 직접 증명하는 방식으로 수정했다.
  - `TVQ.lean`에서 Mathlib 없는 환경에서 깨지던 `ℝ`, `linarith`, `axiom` 의존을 제거하고 dependency-free 정수 score skeleton으로 바꿨다.

- `sindy_engine.py`
  - `stlsq` 입력 검증을 추가했다.
  - 특이하거나 나쁜 조건의 선형시스템에서 실패하지 않도록 regularized solve fallback을 추가했다.

- `integrator.py`
  - 초기 상태 차원, `T`, `dt` 입력 검증을 추가했다.
  - 한 줄 조건문을 정리해 유지보수성을 높였다.

- `acquisition.py`
  - TVQ+ 점수 계산 중 후보마다 실제 oracle을 미리 호출하던 부분을 제거했다.
  - 현재 SINDy 모델이 고진폭 후보에서 발산할 때 후보를 버리지 않고 local library probe로 Fisher 정보를 계산하도록 개선했다.
  - support entropy baseline도 oracle 선조회 대신 현재 모델 기반 예측 derivative를 사용하도록 정리했다.

- `experiment_runner.py`
  - 2차원 전용이던 query 로그를 `q0`, `q1`, `q2`, `q_norm`, `q_dim` 형태로 확장했다.
  - Lorenz 같은 3차원 시스템에서도 선택된 질문 크기를 올바르게 분석할 수 있게 했다.

- `validate_claims.py`
  - query-to-recovery 검증을 `system/noise/policy/seed` 단위로 계산하도록 정리했다.
  - TVQ+ vs Fisher coefficient error 검증을 독립 t-test가 아니라 seed-paired t-test로 수정했다.
  - `q_norm`이 있으면 이를 사용해 query amplitude를 계산하도록 개선했다.

## 검증 결과

- Python syntax no-write 검증:
  - `py -B -c "... ast.parse ..."`
  - 결과: `ast syntax ok: 10 files`

- Python import 검증:
  - `py -B -c "import acquisition, active_sindy_tvq_demo, ..."`
  - 결과: `python imports ok`

- Duffing 데모 실행:
  - `py active_sindy_tvq_demo.py --output results_demo`
  - 결과: CSV, plot, recovered equation report 생성 성공.
  - 12 seed 데모에서 TVQ는 query 2 이후 support recovery 100%를 달성했다.

- 통합 실험 스모크:
  - `py run_all_experiments.py --quick --budget 1 --output results_verify`
  - 결과: Duffing, Lotka-Volterra, Lorenz 3개 시스템에서 실행/그림/LaTeX table/validation 생성 성공.

- Lean 빌드:
  - `lake build`
  - 결과: `Build completed successfully.`
  - 참고: Lake의 빌드 캐시 atomic rename은 샌드박스 내부에서 권한 오류가 나서 승인된 escalated 실행으로 검증했다.

## 생성된 주요 결과 폴더

- `results_demo`
- `results_verify`

## 남은 참고 사항

- `compileall`은 코드 문제가 아니라 이 환경의 `__pycache__` atomic rename 권한 문제로 실패했다. 그래서 파일을 쓰지 않는 AST parse와 import 검증으로 Python 문법/로드 검증을 수행했다.
- `results_verify`는 빠른 smoke run이라 통계적 유의성 확인용이 아니다. 논문 수치 확인은 문서처럼 seed 수와 budget을 늘린 실행으로 보는 것이 맞다.
