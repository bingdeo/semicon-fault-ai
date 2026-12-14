# SECOM 반도체 공정 불량 검출 벤치마크

반도체 공정의 센서 측정값으로 불량 가능성이 높은 제품을 먼저 찾아내는 프로젝트입니다. 공개 SECOM 데이터를 사용해 **XGBoost, 로지스틱 회귀, TabPFN**을 같은 데이터 분할에서 비교했습니다. TabPFN은 표 형태의 데이터를 처리하도록 사전학습된 모델이며, 예측할 때 이 프로젝트의 학습 사례를 참고합니다.

보고 싶은 것은 세 가지입니다. **불량 라벨이 적을 때 어느 모델이 더 잘 찾는가? 센서값이 빠지거나 흔들리면 얼마나 성능이 떨어지는가? 같은 점검 업무를 처리하는 데 얼마나 많은 시간과 메모리가 드는가?**

이 질문을 다룬 0~6단계 실험을 완료했습니다. 전체 학습 데이터에서는 XGBoost가 테스트 AP와 점검 대상 선별에서 앞섰고, 학습 불량이 12건 또는 31건일 때는 TabPFN이 더 높은 평균 AP를 기록했습니다. 도입 판단과 제약은 [로컬 최종 보고서](reports/adoption_decision.md)에 정리했습니다.

## 데이터와 평가 방법

[UCI SECOM](https://archive.ics.uci.edu/dataset/179/secom)은 공정 관측 1,567건과 불량 104건(6.64%)을 제공합니다. 원본 측정 파일을 읽으면 익명 센서 열은 590개입니다. 별도 라벨 파일에 품질 검사 결과와 시각이 있고, 코드에서는 원본 `-1`(정상)을 `0`, `1`(불량)을 `1`로 매핑합니다. 시각은 분할 점검에 활용했고 모델 입력에는 넣지 않았습니다. [데이터 명세와 파일 해시](data/data_manifest.json)

| 분할 | 전체 | 불량 | 용도 |
|---|---:|---:|---|
| 학습 | 940 | 62 | 전처리 적합과 모델 학습 또는 TabPFN에 제공할 참고 사례 |
| 검증 | 313 | 21 | 모델 설정 비교와 불량 경고를 낼 점수 기준 선택 |
| 테스트 | 314 | 21 | 모델 성능과 점검 예산별 검출 수 비교 |

모델마다 [고정 분할 CSV](data/splits/secom_stratified_seed42_v1.csv)의 같은 행을 사용합니다. 센서 열 제거, 결측 대치, 표준화, 지도 기반 센서 선택은 해당 학습 데이터나 교차검증의 학습 폴드에서만 적합합니다. TabPFN과 XGBoost에는 같은 원본 센서 정보가 제공되며, 모델별 결측 처리와 전처리 방식에는 차이가 있습니다.

1차 지표는 **AP(Average Precision)**입니다. 여러 판정 기준에 걸쳐 불량 제품이 점수 순위의 상단에 얼마나 잘 모이는지 요약합니다. 이 저장소에서 `PR-AUC`로 표기한 지표는 scikit-learn의 AP 계산값입니다. 불량이 21건인 테스트셋에서는 모든 제품에 같은 점수를 주는 Dummy의 AP가 약 0.067입니다. 실제 점검 부담을 비교할 때는 **불량 검출 수, 정상 오경보 수, 위험도 상위 26건에서 잡은 불량 수**를 함께 봅니다. 26건은 기존 XGBoost가 검증에서 정한 기준을 테스트에 적용했을 때 경고한 건수입니다.

## 진행한 실험

| 실험 | 실제로 한 일 | 결과 위치 |
|---|---|---|
| A-E1 기본 성능 | Dummy, 로지스틱 회귀, XGBoost를 구축하고 TabPFN v2 CPU와 3.5-Fast GPU를 같은 분할에서 평가 | [평가표](results/evaluation_summary.csv) · [PR 곡선](results/figures/pr_curve_test.png) |
| A-E1 추가 비교 | ExtraTrees와 앙상블, LightGBM, 센서 변수 선택, 결측 패턴, 공개 사례를 참고한 Random Forest를 검증 | [추가 실험](results/tuning/) |
| A-E2 저데이터 | 학습셋을 20%·50%·100%로 줄이고 검증·테스트셋은 고정. 20%와 50%는 모델마다 같은 샘플을 5회 사용 | [저데이터·강건성 통합표](results/robustness/comparison_summary.csv) |
| A-E3 강건성 | 테스트에서 관측된 센서값의 5%·15%·30%를 추가로 가리거나, 학습 센서 표준편차의 0.05배·0.10배 노이즈를 추가 | [반복별 AP 비교](results/robustness/paired_ap.csv) |
| A-E4 비용 | 단건·32건·314건 배치를 워밍업 3회 후 10회 반복해 추론 시간과 메모리를 측정 | [벤치마크 통합표](results/benchmark/comparison_summary.csv) |

## 핵심 결과

| 모델 | 전체 학습 기준 테스트 AP | 판정 기준에서 불량 검출 | 정상 오경보 | 상위 26건의 불량 검출 |
|---|---:|---:|---:|---:|
| 로지스틱 회귀 | 0.168 | 8/21 | 54건 | 5건 |
| **XGBoost** | **0.305** | 8/21 | **18건** | **8건** |
| TabPFN 3.5-Fast · Colab GPU | 0.262 | 8/21 | 36건 | 6건 |

- **라벨이 적을 때**는 TabPFN이 앞섰습니다. 불량 학습 사례가 12건일 때 평균 AP는 **0.191 대 0.068**, 31건일 때는 **0.255 대 0.170**으로 두 조건 모두 다섯 번의 짝지은 비교에서 XGBoost보다 높았습니다. 12건 조건의 상위 26건 검출은 **평균 5.6건 대 4.6건**이었습니다. 모델 설정은 전체 데이터 실험에서 정한 값을 고정했습니다.
- **센서값을 30% 추가로 가렸을 때** 평균 AP 하락은 TabPFN 0.031, XGBoost 0.091이었습니다. 이 조건의 AP는 TabPFN이 높았고, 상위 26건의 불량 검출은 XGBoost가 평균 5.8건, TabPFN이 5.2건이었습니다. 두 노이즈 조건 모두 XGBoost의 절대 AP가 높았습니다.
- **같은 Colab 세션의 314건 배치**에서 XGBoost CPU의 추론 중앙값은 **29.1ms**, TabPFN의 Tesla T4 GPU 추론은 **4.80초**였습니다. TabPFN의 GPU 최대 할당량은 약 **6.87 GiB**였습니다. 이 수치는 해당 하드웨어와 추론 설정에서 측정한 값입니다.

**고정 무작위 분할에서는 XGBoost를 기본 비교 모델로 유지하고, TabPFN은 라벨 확보 초기의 비상용 비교 후보로 둡니다.** 이 분할에서 두 모델 모두 검증에서 정한 경고 기준으로 테스트 불량 21건 중 13건을 놓쳤습니다. 아래 시간순 평가에서는 기준 모델의 성능이 더 낮아졌으므로, 생산라인의 자동 합격 판정은 보류합니다.

## 처음 실행하기

Python 3.10 이상이 필요합니다. 아래 명령은 Windows PowerShell에서 저장소 루트를 기준으로 실행합니다. 가상환경의 Python 경로를 직접 사용하므로 PowerShell에서 활성화 스크립트를 실행할 필요가 없습니다.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[baseline,dev]"
.\.venv\Scripts\python.exe -m src.data --config configs/base.yaml --download --validate
.\.venv\Scripts\python.exe -m src.train --config configs/experiments/baseline.yaml
.\.venv\Scripts\python.exe -m src.evaluate --config configs/experiments/baseline.yaml --split test
.\.venv\Scripts\python.exe -m pytest tests -q
```

`src.data`는 공개 원본을 `data/raw/`에 내려받아 데이터 구조를 검증합니다. `src.train`은 저장된 고정 분할을 읽어 기준 모델을 학습하고 예측 CSV를 저장합니다. `src.evaluate`는 저장된 예측으로 지표를 다시 계산하고 PR 곡선과 혼동행렬을 생성합니다. 원본을 이미 갖고 있다면 `--download`를 빼고 검증할 수 있습니다. [수동 다운로드 안내](scripts/download_instructions.md)

### 추가 실험과 Colab

- **LightGBM과 센서 선택**을 다시 실행하려면 `.[comparison,dev]`를 설치하고 `python -m src.compare --config configs/experiments/model_comparison.yaml`을 실행합니다. `--verify-features`를 붙이면 로지스틱 회귀의 센서 선택과 부스팅 모델의 결측 패턴 검증을 실행합니다. Random Forest 비교는 `python -m src.reference_benchmark --config configs/experiments/model_comparison.yaml`입니다. 각 명령의 `python`은 위에서 만든 가상환경의 Python을 사용합니다.
- **TabPFN GPU**는 기준 모델 학습 후 `python scripts/package_tabpfn_colab.py`로 만든 `results/colab/secom_tabpfn_colab.zip`을 사용합니다. Colab에서 해당 단계의 [기본 성능](scripts/tabpfn_colab.ipynb), [저데이터·강건성](scripts/robustness_colab.ipynb), [비용 측정](scripts/benchmark_colab.ipynb) 노트북을 열고 GPU 런타임을 선택한 뒤 ZIP을 올립니다. 3.5-Fast는 공식 가중치 이용 조건 동의와 Colab 보안 비밀 `TABPFN_TOKEN` 등록이 필요합니다. [Prior Labs 가중치 접근 안내](https://github.com/PriorLabs/TabPFN#installation--setup) · [3.5 계열 가중치 라이선스](https://huggingface.co/Prior-Labs/tabpfn_3_5/blob/main/LICENSE)
- **로컬에서 4·5단계만 실행**하려면 `python -m src.robustness --model xgboost`와 `python -m src.benchmark --model xgboost --environment local`을 사용합니다. XGBoost 벤치마크는 위 패키징 명령이 내보낸 고정 가중치를 사용합니다. Colab 결과 ZIP은 `src.import_tabpfn`, `src.robustness_review`, `src.benchmark_review` 모듈에 경로를 전달하면 검산 후 로컬 결과에 합칠 수 있습니다.

## 저장소를 읽는 순서

```text
configs/                공통 설정과 실험별 설정
data/splits/            재사용하는 고정 학습·검증·테스트 분할
src/
  data.py, splits.py    원본 로딩, 라벨 검증, 분할 관리
  train.py              기준 모델 학습과 예측 저장
  tabpfn_eval.py        TabPFN 실행과 예측 저장
  evaluate.py           저장된 예측에서 지표·그래프 재생성
  robustness.py         저데이터와 센서 교란 실험
  benchmark.py          추론 시간·메모리 측정
scripts/                Colab 노트북과 실행용 ZIP 패키징
tests/                  데이터 정렬, 누수 방지, 지표 및 전처리 검증
results/                예측 CSV, 비교표, 반복별 측정값, 그래프
reports/                로컬 분석 보고서와 최종 도입 판단
```

결과부터 확인하려면 [테스트 평가표](results/evaluation_summary.csv) → [반복별 AP](results/robustness/paired_ap.csv) → [비용 비교표](results/benchmark/comparison_summary.csv) 순서로 보면 됩니다. 로컬 보고서, 원본 데이터, 모델 체크포인트와 인증 토큰은 공유 자료에서 제외합니다.

## 리뷰 지적을 반영한 추가 검증

**시간순 평가.** 앞선 생산 기록 940건(불량 76건)으로 학습하고, 그다음 313건(11건)에서 모델 설정과 경고 기준을 정한 후 마지막 314건(17건)을 테스트했습니다. 같은 시각의 관측값은 한 분할에만 들어가도록 했습니다.

| 모델 | 시간순 테스트 AP | 경고 기준에서 불량 검출 | 정상 오경보 | 상위 26건의 불량 검출 |
|---|---:|---:|---:|---:|
| Dummy | 0.054 | 17/17 | 297건 | — |
| 로지스틱 회귀 | 0.078 | 5/17 | 92건 | 2건 |
| XGBoost | 0.070 | 0/17 | 2건 | 1건 |
| TabPFN 3.5-Fast · Colab GPU | 0.068 | 10/17 | 154건 | 2건 |

TabPFN은 자체 판정 기준으로 불량 10건을 잡았지만, 전체 314건 중 164건에 경고를 냈습니다. 26건만 점검하면 불량 검출은 모든 학습 모델에서 1~2건이었으므로, 이 평가에서는 세 모델 모두 제한된 점검 예산에서 성능이 낮았습니다. 기존 무작위 분할과 테스트 제품 및 불량률이 다르고, 같은 공개 데이터의 추가 시간순 평가이므로 독립 생산라인의 외부 검증 결과로 해석하지 않습니다. [시간순 분할](data/splits/secom_chronological_v1.manifest.json) · [시간순 비교표](results/reviewer/chronological/comparison_summary.csv) · [Colab 노트북](scripts/reviewer_colab.ipynb)

**저데이터 재튜닝.** 이전 실험과 같은 20%·50% 학습 샘플을 다섯 번씩 재사용했습니다. 각 샘플 안의 3-fold 교차검증으로 XGBoost 13개, 로지스틱 회귀 16개 후보를 비교하고, 별도 검증셋은 경고 기준 선택에만 사용했습니다. XGBoost의 고정·재튜닝 비교는 두 조건 모두 1스레드로 재학습해 맞췄습니다. 아래 고정 점수는 기존 8스레드 점수와 일부 다릅니다.

| 학습 불량 | XGBoost 고정 → 재튜닝 평균 AP | 로지스틱 고정 → 재튜닝 평균 AP | TabPFN 평균 AP | TabPFN − 재튜닝 XGBoost AP의 95% 구간 |
|---|---:|---:|---:|---:|
| 12건 | 0.072 → 0.149 | 0.067 → 0.116 | 0.191 | −0.018 ~ +0.112 |
| 31건 | 0.172 → 0.217 | 0.067 → 0.148 | 0.255 | −0.030 ~ +0.114 |

TabPFN의 평균 AP는 여전히 높았지만 두 차이 구간 모두 0을 포함했습니다. 각 테스트 재표본을 다섯 학습 반복과 모든 비교 모델에 공통으로 적용했습니다. 이 구간은 같은 테스트 표본의 불확실성을 반영하며, 생산 기간의 변동까지 반영하지는 않습니다. [점검 예산 10·26·50건 비교](results/reviewer/low_data_retuned/comparison_summary.csv) · [짝지은 재표본추출 결과](results/reviewer/low_data_retuned/paired_bootstrap.csv)

```powershell
.\.venv\Scripts\python.exe -m src.splits --config configs/experiments/reviewer.yaml --save-splits
.\.venv\Scripts\python.exe -m src.reviewer_validation --analysis chronological
.\.venv\Scripts\python.exe -m src.reviewer_summary --chronological-zip .\secom_chronological_results.zip
.\.venv\Scripts\python.exe -m src.reviewer_validation --analysis retune
.\.venv\Scripts\python.exe -m src.reviewer_summary
```

## 논문 리뷰어가 지적할 만한 점과 개선 방향

1. **테스트셋이 작고, 실험을 발전시키는 동안 같은 테스트셋을 여러 번 봤습니다.** 불량이 21건이라 한 건 차이가 재현율 약 4.76%p이고, 저데이터 5회 반복도 동일 테스트 제품을 공유합니다. 결과를 이미 확인한 분할은 탐색용으로 명시하고, 최종 프로토콜을 먼저 고정한 뒤 별도의 새 테스트셋에서 검증해야 합니다. 모델 간 차이는 동일 제품을 짝지은 신뢰구간과 함께 보고하는 편이 좋습니다.
2. **시간순 평가에서 성능이 낮았고, 시간 창이 하나뿐입니다.** 공개 SECOM 안에서 과거로 학습해 이후 구간을 예측했을 때 세 모델 모두 AP 0.08 미만이었습니다. 여러 생산 시점을 순차적으로 평가하고, 장비·로트 식별자가 있는 데이터에서는 그룹 분할과 외부 검증을 수행해야 합니다. 공개 SECOM의 익명 센서만으로 불량 원인을 확인하기는 어렵습니다.
3. **저데이터에서 일부 기준 모델이 사실상 동일한 점수만 냈습니다.** 전체 데이터의 하이퍼파라미터를 고정했을 때 관찰된 결과이므로, TabPFN의 우위를 모든 소량 학습 설정에 일반화하기 어렵습니다. 각 학습 크기 안에서 XGBoost의 `min_child_weight`, 로지스틱 회귀의 정규화 등을 재튜닝하고, 모델별 탐색 예산을 공개한 뒤 고정 설정과 재튜닝 결과를 나란히 비교할 필요가 있습니다. TabPFN이 사전학습으로 얻은 정보와 현재 실험의 학습 라벨이 별개라는 점도 명시해야 합니다.
4. **무작위 결측과 가우시안 노이즈는 장비 고장의 일부만 흉내 냅니다.** 센서 채널 전체가 특정 시간 동안 끊기는 경우, 여러 센서가 같이 빠지는 경우, 값이 서서히 치우치는 경우를 추가해 실제 결측 구조에 가까운 평가를 해야 합니다. 교란은 측정값만 바뀌고 실제 불량 라벨은 그대로라고 가정했습니다.
5. **상위 26건과 F1 최대화 기준은 현장 비용을 직접 반영하지 않습니다.** 상위 26건은 기존 모델의 경고 수에서 정한 탐색적 예산입니다. 현장에서는 점검 가능한 제품 수, 불량 한 건을 놓치는 비용, 정상 제품을 추가 검사하는 비용을 먼저 정하고 여러 점검 한도에서 검출 수와 오경보를 비교해야 합니다. 점수를 불량 확률로 쓸 경우에는 별도 데이터에서 확률 보정도 검증할 필요가 있습니다.
6. **비용 비교는 특정 Colab 세션과 실행 설정의 결과입니다.** CPU XGBoost와 T4 GPU TabPFN은 실제 운용 조합을 비교한 것으로, 같은 하드웨어에서 모델 자체의 효율을 분리한 실험은 아닙니다. 여러 세션에서 반복 수를 늘리고 동시 요청, 모델 로딩, 대기열, TabPFN 캐시 사용 여부를 따로 측정하면 운영 판단에 더 적합합니다. 실제 생산 적용에서는 모델 가중치와 출력의 상용 사용 조건도 확인해야 합니다.
