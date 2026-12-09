# sEMG·보행 데이터 기반 Heel-rise 사전 예측과 맞춤형 FES 자극 시점 제공

> 뇌졸중 후 족하수 환자를 위한 보행 의도 예측 · 특징 조합 Ablation과 SHAP 분석

의료AI현장중심실무 1조(두근두근∞봄). 준영님 파이프라인([jun0604/medical_ai_lecture](https://github.com/jun0604/medical_ai_lecture))을 기반으로 (1) 기존 결과를 재현하고, (2) 특징 조합을 선택할 수 있게 하고 sEMG 특징을 추가했으며, (3) 8개 특징 조합 × 7개 모델 비교와 SHAP 분석을 수행한 저장소입니다.

## 개요

건강인 60명의 sEMG(전경골근 TA, 비복근 GAS)와 뒤꿈치 마커 Z 좌표로 모델을 학습하고, 뇌졸중 환자 50명에게 **모델 재학습 없이** 적용합니다. 기준 이벤트(HR)는 입각기 중 발목 최대 배측굴곡 시점입니다. 환자마다 세션 1은 EMG 정규화와 임계값 보정에, 세션 2 이후는 독립 평가에 사용합니다.

이 저장소에서 추가한 것:

- **재현**: 준영님 README의 LDA/LightGBM 결과(Full24–PCA16)를 별도 Windows PC에서 소수점까지 동일하게 재현
- **특징 조합 선택**: 환경변수 `FES_FEATURE_SET`으로 사용할 특징을 선택 (`feature_sets.py`). 설정하지 않으면 원본과 동일하게 동작
- **추가 sEMG 특징 14개** (팀원 제안): TA·GAS 각각 SubRMSRatio, AR(4) 계수, Hjorth 이동도·복잡도
- **8개 특징 조합 × 7개 모델 비교**: LDA, Logistic Regression, RBF-SVM, LightGBM, TabPack, TabM, EDL-MLP (PCA 미적용)
- **SHAP 분석**: 모든 조합·모델에 대해 특징 기여도 계산 (`shap_analysis.py`)
- **Windows 오류 수정**: CPU 추론시간 측정 시 `CUDA_VISIBLE_DEVICES=''`가 Windows에서 변수를 지워버리는 문제를 `'-1'`로 수정

`FES_FEATURE_SET`을 지정하지 않으면(기본값 `full24`) 원본 24개 특징 파이프라인과 결과가 같습니다(일부 피험자로 원본 코드와 비교 확인).

## 폴더 구조

```text
.
├── data/
│   ├── 50_StrokePiG/                     # 뇌졸중 C3D (미포함)
│   └── 138_Healthy/138_HealthyPiG_10.05/ # 건강인 C3D (미포함)
├── preprocessing_healthy.py
├── preprocessing_stroke.py
├── feature_extraction_healthy.py         # 추가 sEMG 특징 14개 계산 (선택 시에만 사용)
├── feature_extraction_stroke.py
├── training_healthy.py                   # FES_FEATURE_SET으로 특징 선택
├── evaluation_stroke.py                  # Windows CPU 측정 오류 수정
├── feature_sets.py                       # 특징 조합 정의 + 추가 sEMG 특징
├── shap_analysis.py                      # 고정된 건강인 모델의 SHAP 분석
├── run_test.ps1                          # 재현 실행 (LDA + LightGBM, PCA16)
├── run_ablation.ps1 / run_ablation.py    # 1차 비교 (Z 유무 / 추가 특징)
├── run_ablation8.py                      # 8개 조합 × 7개 모델 + SHAP (단계별 실행)
├── collect_results.py / collect_results8.py
├── results/
│   ├── 01_reproduction_pca16/            # 재현 결과
│   ├── 02_ablation_z_kimin/              # 1차 비교 결과
│   └── 03_ablation8_7models/             # 성능, 추론·선행시간, SHAP 표와 그림
├── requirement.txt
└── README.md
```

원본 C3D, 중간 파일(`.npz`, 윈도우별 CSV), 학습된 모델은 포함하지 않았습니다.

## 처리 파이프라인

```mermaid
flowchart TD
    H[건강인 C3D] --> HP[건강인 전처리]
    HP --> HF[특징 추출: 24개 + 추가 14개]
    HF --> FS{FES_FEATURE_SET}
    FS --> HT[건강인 LOSO + 전체 학습]
    S[뇌졸중 C3D] --> SP[환자별 전처리]
    HT --> SF[고정 파라미터로 뇌졸중 특징 추출]
    SP --> SF
    SF --> EV[고정 모델로 평가]
    EV --> C[세션 1 임계값 보정]
    C --> T[세션 2 이후 평가]
    EV --> L[CPU 추론시간]
    HT --> SH[SHAP 분석]
```

전처리, 라벨, 기본 24개 특징, 학습 방식, 자극 판정 규칙은 원본 파이프라인과 같습니다.

| 구간 | HR 기준 판정 시점 | 라벨 |
|---|---|---|
| 조기 | [-300, -200) ms | 0 |
| 정시 | [-200, -100) ms | 1 |
| 지연 | [-100, 0) ms | -1 (학습 제외, 자극 판정 평가에만 사용) |

**자극 판정 규칙**: 각 구간(100 ms, 윈도우 약 10개) 안에서 양성 확률이 임계값 이상인 윈도우를 셉니다. 조기 → 정시 → 지연 순서로, 개수가 처음 6개에 도달한 구간에서 6번째 윈도우 시점에 자극이 나간 것으로 판정합니다. 연속일 필요는 없고, 개수는 구간이 바뀌면 초기화됩니다. 어느 구간도 6개에 도달하지 못하면 미검출(Missed)입니다.

## 특징 조합

| 그룹 | 특징 | 개수 | Z 사용 |
|---|---|---:|:---:|
| TA | RMS_TA, WL_TA, RMS_Slope_TA | 3 | |
| GAS | RMS_GAS, WL_GAS, RMS_Slope_GAS | 3 | |
| 협응 | CoactivationDifference_TA_GAS | 1 | |
| Z | Velocity_Slope, CurrentHeight, CurrentJerk, CurrentAcceleration | 4 | ✓ |
| NKPR | NKPR, Absolute_NKPR, NKPR_Slope (30 ms 전 TA/GAS RMS로 예측한 뒤꿈치 Z 속도와 실제 속도의 차이) | 3 | ✓ |
| PPTS | PPTS_Early, PPTS_Approaching, PPTS_TargetA, PPTS_TargetB, PPTS_TargetDistance_Slope (TA·GAS·협응·Z로 만든 템플릿까지의 거리) | 5 | ✓ |
| NST | NST_Magnitude, NST_Angle, NST_Speed, NST_AngularVelocity, NST_Curvature | 5 | |
| 추가 (선택) | TA·GAS 각각 SubRMSRatio, AR1–AR4, HjorthMob, HjorthComp | 14 | |

`FES_FEATURE_SET` 값:

| 값 | 구성 | 개수 |
|---|---|---:|
| `c1_z4` | Z | 4 |
| `c2_emg12` | TA + GAS + 협응 + NST | 12 |
| `c3_base11` | TA + GAS + 협응 + Z | 11 |
| `c4_base_nkpr14` | Baseline + NKPR | 14 |
| `c5_base_ppts16` | Baseline + PPTS | 16 |
| `c6_base_nst16` | Baseline + NST | 16 |
| `c7_z_fusion12` | Z + NKPR + PPTS | 12 |
| `c8_full24` / `full24` | 전체 24개 (기본값) | 24 |
| `full24_kimin`, `emg12_kimin`, `emg12`, `z12` | 1차 비교용 (추가 특징 포함/제외) | – |

100 ms 윈도우에서 SubRMSRatio는 마지막 25 ms와 처음 75 ms를 비교합니다(200 ms 윈도우 기준 50/150 ms와 같은 비율).

## 결과

공통: 건강인 LOSO(60 fold) → 60명 전체 학습 → 뇌졸중 50명 평가. 별도 표기가 없으면 PCA 미적용. 단위 %.

### 1. 재현 (Full24–PCA16, LDA / LightGBM)

| 지표 | 이번 실행 | 준영님 README |
|---|---|---|
| 건강인 LOSO BAcc | 73.18 / 80.94 | 73.18 / 80.94 |
| 뇌졸중 BAcc (보정) | 59.59 / 74.83 | 59.59 / 74.83 |
| 뇌졸중 정시 자극률 (보정) | 34.8 / 72.7 | 34.85 / 72.67 |

### 2. 특징 조합 비교 — LightGBM (뇌졸중, 세션 1 보정)

| 특징 조합 (특징 수) | 건강인 BAcc | 건강인 F1 | 뇌졸중 BAcc | 뇌졸중 F1 | 정시 | 조기(False) | 지연(Late) | 미검출(Missed) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. Z만 (4) | 71.0 | 72.2 | 62.7 | 60.3 | 40.0 | 27.4 | 26.9 | 5.7 |
| 2. EMG만 (12) | 70.1 | 73.2 | 62.0 | 62.0 | 33.4 | 35.7 | 17.3 | 13.6 |
| 3. Baseline (11) | 72.2 | 73.7 | 62.7 | 60.6 | 36.6 | 26.3 | 28.5 | 8.6 |
| 4. Baseline + NKPR (14) | 86.3 | 87.3 | 82.1 | 82.9 | 88.6 | 1.4 | 8.9 | 1.0 |
| 5. Baseline + PPTS (16) | 82.2 | 84.1 | 74.7 | 77.8 | 88.5 | 1.0 | 9.6 | 0.9 |
| 6. Baseline + NST (16) | 74.6 | 76.4 | 65.0 | 64.1 | 41.6 | 26.9 | 25.4 | 6.1 |
| 7. Z + NKPR + PPTS (12) | 86.6 | 87.6 | 81.7 | 82.5 | 86.9 | 0.8 | 10.9 | 1.4 |
| 8. Full (제안) (24) | 86.7 | 87.8 | 81.7 | 82.7 | 88.6 | 0.9 | 9.0 | 1.5 |

### 3. 모델별 뇌졸중 정시 자극률 (보정)

| 특징 조합 | LDA | LogisticRegression | RBF-SVM | LightGBM | TabPack | TabM | EDL-MLP |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1. Z만 (4) | 40.6 | **43.2** | 38.1 | 40.0 | 39.7 | 36.3 | 38.4 |
| 2. EMG만 (12) | 28.3 | 28.3 | 31.9 | 33.4 | 32.3 | **35.5** | 30.4 |
| 3. Baseline (11) | 33.3 | 33.9 | **37.5** | 36.6 | 35.8 | **37.5** | **37.5** |
| 4. Baseline + NKPR (14) | 34.2 | 35.9 | 62.3 | **88.6** | 80.9 | 85.2 | 78.8 |
| 5. Baseline + PPTS (16) | 34.2 | 34.1 | 45.5 | **88.5** | 81.0 | 87.1 | 66.6 |
| 6. Baseline + NST (16) | 34.3 | 36.8 | 36.4 | **41.6** | 34.4 | 36.9 | 35.8 |
| 7. Z + NKPR + PPTS (12) | 31.4 | 32.1 | 70.4 | 86.9 | 76.7 | **87.1** | 80.4 |
| 8. Full (제안) (24) | 32.8 | 34.0 | 62.4 | **88.6** | 81.0 | 86.6 | 79.0 |

### 4. SHAP 특징 그룹별 기여 비율 (%), Full (24)

| 모델 | NKPR | Z | PPTS | NST | TA | GAS | 협응 |
|---|---:|---:|---:|---:|---:|---:|---:|
| LightGBM | 49.7 | 19.8 | 8.6 | 5.8 | 4.7 | 8.3 | 3.0 |
| TabM | 57.7 | 17.0 | 9.9 | 3.5 | 2.2 | 8.4 | 1.3 |
| TabPack | 35.1 | 16.3 | 26.7 | 7.2 | 3.3 | 7.1 | 4.2 |
| EDL-MLP | 40.7 | 16.9 | 12.4 | 10.2 | 6.5 | 7.0 | 6.3 |
| RBF-SVM | 33.7 | 18.6 | 15.3 | 9.5 | 9.3 | 9.1 | 4.6 |
| LDA | 24.1 | 25.1 | 26.3 | 8.6 | 5.2 | 6.5 | 4.1 |
| LogisticRegression | 13.6 | 19.3 | 51.4 | 5.4 | 3.2 | 4.6 | 2.5 |

LDA·Logistic Regression·LightGBM은 정확 계산(균형 표본 2,000 윈도우, log-odds), TabPack·TabM·EDL-MLP·RBF-SVM은 Permutation 근사(500 윈도우, 확률)입니다. 모델끼리는 절대값이 아니라 비율로 비교합니다.

### 5. 추론시간과 선행시간, Full (24)

| 모델 | CPU 추론시간 평균 (ms) | P95 (ms) | 선행시간, 보정 (ms) | 선행시간, 0.5 고정 (ms) |
|---|---:|---:|---:|---:|
| LDA | 0.042 | 0.062 | 128 ± 48 | 71 ± 38 |
| LogisticRegression | 0.039 | 0.046 | 129 ± 46 | 70 ± 36 |
| RBF-SVM | 0.399 | 0.468 | 133 ± 37 | 115 ± 38 |
| LightGBM | 0.185 | 0.218 | 136 ± 17 | 108 ± 31 |
| TabPack | 0.215 | 0.244 | 135 ± 23 | 114 ± 30 |
| TabM | 0.114 | 0.139 | 136 ± 17 | 105 ± 34 |
| EDL-MLP | 0.150 | 0.177 | 133 ± 27 | 118 ± 33 |

추론시간: CPU 1스레드, 배치 1, 워밍업 100회 + 1,000회 측정, `predict_proba()`만 측정(전처리·특징 계산 미포함). 선행시간: HR보다 자극이 앞선 시간, 환자 평균 ± 환자 간 표준편차, 미검출 걸음 제외.

### 핵심 결과

- **NKPR 또는 PPTS가 들어간 조합(4·5·7·8)**에서 뇌졸중 정시 자극률이 33~42% → 87~89%로 오르고 조기 자극은 1.4% 이하입니다(LightGBM). Z만, EMG만, 또는 둘을 단순히 합친 조합은 33~42%에 머뭅니다.
- **LightGBM이 가장 높고(88.6%), 다음은 TabM(85~87%)**입니다. 선형 모델(LDA, LR)은 모든 조합에서 43% 이하입니다.
- PoC 목표(조기 ≤ 10%, 미검출 ≤ 20%)는 4·5·7·8번 조합의 비선형 모델에서 충족합니다.
- SHAP: 비선형 모델은 NKPR 비중이 가장 크고(LightGBM 50%, TabM 58%), 선형 모델은 PPTS 비중이 가장 큽니다.

### 주의사항

NKPR은 30 ms 전 RMS가, NKPR_Slope는 이전 NKPR 값이 필요해서 각 걸음의 앞쪽 윈도우는 값이 비어 있고 중앙값으로 채워집니다. SHAP 표본에서 NKPR_Slope가 빈 윈도우가 46%였고, 그중 정답이 1인 비율은 12%뿐이었습니다(값이 있는 윈도우는 약 84%). 따라서 "값이 비어 있다"는 것 자체가 HR 기준 윈도우 위치 정보로 쓰였을 가능성이 있습니다. 실시간에서는 신호가 이어져 이런 결측이 생기지 않으므로, 연속 신호에서 래그 특징을 다시 계산하거나 결측 윈도우를 제외하고 재평가할 필요가 있습니다.

## 설치

Python 3.11과 CUDA용 PyTorch(`torch==2.7.1`, TabPack은 2.7.1 이상 필요)를 사용합니다. 나머지 패키지는 `requirement.txt`를 따르며(`python==` 줄 제외), SHAP 분석에는 `shap==0.46.0`이 추가로 필요합니다.

```bash
conda create -n fes python=3.11 -y
conda activate fes
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu126
pip install numpy==1.26.4 scipy==1.13.1 pandas==2.2.3 ezc3d==1.6.3 tabm==0.0.3 matplotlib==3.9.2 lightgbm==4.5.0 scikit-learn==1.5.2 "tabpackage[sklearn]==0.0.1" pytabkit==1.8.0 threadpoolctl==3.6.0 joblib shap==0.46.0
```

## 실행

실행 스크립트에는 실험한 Windows PC의 데이터·결과 경로(`C:\raw_data\...`)가 들어 있습니다. 각 스크립트 맨 위 경로를 수정하거나, 준영님 저장소의 개별 명령어를 `--root`만 바꿔서 실행하면 됩니다. 앞 단계 결과를 다음 단계가 사용하므로 순서대로 실행합니다.

```bash
# 1. 재현 (LDA + LightGBM, PCA16)          -> run_test.ps1      (약 15분)
# 2. 1차 비교 (Z 유무 / 추가 특징)          -> run_ablation.py   (약 15분)
# 3. 8개 조합 × 7개 모델 + SHAP            -> run_ablation8.py  (약 18시간, 중단 후 재실행 시 끝난 부분은 건너뜀)
```

특정 조합 하나만 돌릴 때는 환경변수를 먼저 지정하고 원래 명령어를 실행합니다.

```bash
FES_FEATURE_SET=c4_base_nkpr14 python training_healthy.py --root healthy_features_full38_z50 --out models_c4 --pca-components 0 --expected-subjects 60 --device cuda --models LightGBM
```

이 버전으로 특징 추출을 한 번 다시 실행해야 추가 특징 열이 생깁니다. 특징이 16개 미만인 조합은 `--pca-components 0`이 필요합니다.

## 참고

- HR 기준 오프라인 평가이며, 실제 실시간 자극 검증은 아닙니다.
- 결과는 고정 시드로 한 번 실행한 값입니다. LDA·LR·SVM·LightGBM은 재실행 시 동일하고, 신경망 계열(TabPack·TabM·EDL-MLP)과 Permutation SHAP은 소수점 수준에서 달라질 수 있습니다.
- 원본 코드: 김준영 ([jun0604/medical_ai_lecture](https://github.com/jun0604/medical_ai_lecture)). 특징 조합 선택, 추가 특징, Ablation, SHAP, Windows 수정: 강태우.

