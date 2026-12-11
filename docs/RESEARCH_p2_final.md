# 2번 HAR 마감 전 최종 연구 (2026-12-11 저녁, RULES.md 준수)

## 방법
- 모든 비교: 바깥 `KFold(10, shuffle=True, random_state=42)` 와 `random_state=0` 두 가지, 지표는 7,352개 중 **오답 수**
- 스태킹 비교는 `docs/stack_cache` 와 같은 누수 없는 캐시 방식: 바깥 fold 의 학습 부분 안에서 `KFold(5, shuffle=True, random_state=42)` out-of-fold 예측 → `LogisticRegression(C=1)` 메타,
  학습 부분 전체로 다시 학습해 시험 부분 예측 (= `StackingClassifier(cv=KFold5)` 와 같은 절차)
- 캐시 검증: 현재 제출 조합(SVC C30 g0.02 + LGBM 잎15) 이 두 시드 모두 **26** → 노트북 결과(0.99646, 오답 26)와 일치
- 허용 모델만 (SVC, LGBM, ExtraTrees), PCA·증강·KNN 없음, 행 제거 없음

## 1) gamma 를 키운 SVC (가까운 이웃 활용 가설) — 단독, 시드 42
| 설정 | 오답 |
|---|---|
| SVC C30 g0.02 (현재) | 51 |
| SVC C30 g0.035 | 49 |
| SVC C30 g0.05 / C100 g0.05 | 48 / 48 |
| SVC C100 g0.1 / C1000 g0.1 | 95 / 95 |
| SVC C100 g0.2 | 438 |
| ExtraTrees 1000 (sqrt) | 84 |
→ gamma 0.1 이상은 크게 나빠짐. 가설 기각. ExtraTrees 도 약함 (이전 +et 스태킹도 미채택).

## 2) 새 방법: 자세 특성 가중 SVC (행 단위, 누수 없음)
오답 대부분이 SITTING↔STANDING 이라, 몸 기울기를 나타내는 중력 방향 특성 12개
(`tGravityAcc-mean/max/min()-X·Y·Z`, `angle(X·Y·Z,gravityMean)`) 에 고정 배수 k 를 곱한 뒤 SVC.
열 이름으로 정한 상수 곱셈이라 다른 행·전체 통계를 쓰지 않음. k 는 Grid Search 로 선택.

### 단독 SVC 오답 (시드42 / 시드0)
| 설정 | 시드42 | 시드0 |
|---|---|---|
| SVC C30 g0.02 (현재) | 51 | 51 |
| SVC C30 g0.05 | 48 | 42 |
| 가중 k2, g0.02 / k3, g0.02 | 50 / 47 | – / 46 |
| 가중 k2, g0.05 | 40 | 44 |
| 가중 k3, g0.05 / k3 C100 / k3 g0.035 | 39 / 39 / 38 | – |
| 가중 k4, g0.05 | 33 | 38 |
| 가중 k6, g0.05 | 38 | 40 |
| 가중 k8, g0.05 | 38 | 38 |
| 가중 k12, g0.05 | 32 | – |
| 중력 12개만 쓴 SVC (C100 g20) | 596 | – |

### 스태킹 (최종 LogisticRegression, cv=KFold5 셔플) 오답
| 기본 모델 | 시드42 | 시드0 | 판정 |
|---|---|---|---|
| LGBM 단독 | 34 | 35 | |
| **SVC + LGBM (현재 제출)** | **26** | **26** | 기준 |
| 가중SVC k4 + LGBM | 24 | 30 | 탈락 |
| 가중SVC k8 + LGBM | 27 | 27 | 탈락 |
| 가중SVC k12 + LGBM | 25 | 24 | (개선이지만 아래가 더 좋음) |
| SVC + 가중SVC k4 + LGBM | 26 | 26 | 탈락 |
| SVC + 가중SVC k8 + LGBM | 27 | 23 | 탈락 |
| **SVC + 가중SVC k12 + LGBM** | **22** | **21** | **채택** (두 시드 모두 -4·-5) |
| SVC + 중력SVC + LGBM | 24 | 23 | 개선이지만 채택안보다 나쁨 |
| 가중SVC k12 + 중력SVC + LGBM | 24 | 26 | 탈락 |
| SVC + 가중SVC k12 + 중력SVC + LGBM | 21 | 22 | 채택안과 같은 수준 → 단순한 쪽 유지 |

주의: k 에 따른 스태킹 결과가 단조롭지 않아(k4·k8 은 개선 없음) 우연 요소가 섞여 있을 수 있음. 다만 규칙(두 시드 모두 오답 감소)을 만족한 설정은 k12 조합.

## 노트북 반영
- 셀 6 (Grid Search): 기존 SVC Grid 그대로 + 가중 SVC Grid (`Pipeline(FunctionTransformer(gravity_weight), SVC(C=30, gamma=0.05))`, k ∈ {1, 4, 8, 12}, cv=kf)
- 셀 7 (최종 Stacking): 기본 모델에 `("svc_grav", grid_search_w.best_estimator_)` 추가
- 예상: 시드42 오답 22 → 10-fold 평균 약 0.99701 (이전 0.99646)

## 노트북 실행 결과 (2026-12-11 21:52 완료, 약 58분)
- 가중 SVC Grid: k1 0.9935 / k4 0.9955 / k8 0.9948 / **k12 0.9956** → k12 선택
- 최종 Stacking(SVC + 가중SVC k12 + LGBM) 10-fold: [0.99864, 0.99728, 0.99592, 0.99048, 0.99592, 0.99864, 0.99728, 1.0, 0.99864, 0.99728]
- **10-fold 평균 0.99701 (오답 22, 이전 0.99646 / 오답 26)** — 캐시 예측과 정확히 일치
- 오차 행렬: SITTING→STANDING 8, STANDING→SITTING 11 (이전 10 / 14)
