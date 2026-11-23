# Montgomery CXR Lung Segmentation

### 고전 영상처리와 딥러닝 기반 흉부 X선 폐 영역 분할 및 성능 비교

컴퓨터비전 미니 프로젝트 | Python · OpenCV · PyTorch · Flask

## 1. 프로젝트 소개

본 프로젝트는 흉부 X선(Chest X-ray) 영상에서 좌우 폐 영역을 자동으로 분할하고, 고전 영상처리 방법과 딥러닝 기반 분할 모델의 성능을 비교하는 것을 목표로 합니다.

미국 국립의학도서관(NLM)에서 제공하는 **Montgomery County Chest X-ray Dataset**을 사용하며, 동일한 데이터 분할과 평가 기준을 적용하여 세 가지 접근법을 비교합니다.

### 비교 대상

| 방법 | 주요 기술 | 구현 상태 |
|---|---|---|
| Classical | CLAHE + Otsu + Connected Components | 개발 예정 |
| U-Net | Encoder–Decoder 기반 영상 분할 | 개발 예정 |
| FCN | Fully Convolutional Network | 개발 예정 |

### 주요 목표

- 고전 영상처리와 딥러닝 모델의 폐 영역 분할 성능 비교
- 동일한 테스트 데이터에서 Dice 및 IoU 평가
- 모델별 처리 시간과 파라미터 수 분석
- 성공 및 실패 사례의 정성적 비교
- 성능 개선 실험과 개선 전후 결과 분석
- Flask 기반 결과 시각화 대시보드 구현

최종적으로 모델의 성능 수치뿐 아니라 **어떤 영상에서 분할이 실패하는지, 실패 원인은 무엇인지, 개선 방법은 효과적인지**를 분석합니다.

---

## 2. 프로젝트 진행 현황

| 작업 | 상태 |
|---|---|
| 원본 데이터셋 확보 | 완료 |
| 원본 영상·마스크 대응 검사 | 완료 |
| 좌우 폐 마스크 병합 | 완료 |
| 256×256 Letterbox 전처리 | 완료 |
| Train / Validation / Test 분할 | 완료 |
| 환자 단위 데이터 누수 수정 | 완료 |
| 전처리 재현성 검증 | 완료 |
| 최종 데이터 무결성 검사 | 완료 |
| 고전 영상처리 모델 | 예정 |
| U-Net 학습 및 평가 | 예정 |
| FCN 학습 및 평가 | 예정 |
| 공통 Dice·IoU 평가 코드 | 예정 |
| Flask 비교 대시보드 | 예정 |

**현재 검증 결과**

- 전체 영상: 138장
- 전처리 이미지·마스크: 138쌍
- 최종 자동 검증 오류: 0건
- 임상 판독문에서 확인한 환자 누수: 0개 그룹
- 기존 전처리 결과와 재생성 결과: 픽셀 단위 일치

위 결과는 실제 로컬 Windows 환경에서 실행한 데이터 검증 결과입니다. 모델 학습 및 성능 평가 결과를 의미하지 않습니다.

---

## 3. 데이터셋

### Montgomery County Chest X-ray Dataset

미국 국립의학도서관(NLM)의 흉부 X선 데이터셋을 사용합니다.

- 원본 흉부 X선 영상: 138장
- 좌측 폐 정답 마스크: 138장
- 우측 폐 정답 마스크: 138장
- 임상 판독문: 138개

**공식 출처**

- [NLM Tuberculosis Chest X-ray Datasets](https://lhncbc.nlm.nih.gov/LHC-publications/pubs/TuberculosisChestXrayDatasets.html)
- [Montgomery County CXR Dataset 파일 목록](https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Montgomery-County-CXR-Set/MontgomerySet/index.html)

### 데이터 업로드 금지

수업 프로젝트 안내에 따라 **데이터 자체는 GitHub에 업로드하지 않습니다.**

다음 파일은 Git으로 관리하지 않습니다.

- 원본 흉부 X선 영상
- 원본 좌우 폐 마스크
- 전처리된 영상과 마스크
- 예측 마스크와 의료영상 미리보기
- 원본 임상 판독문
- 기타 데이터셋에서 생성된 이미지 파일

팀원은 공식 제공처에서 데이터를 개별적으로 다운로드해야 합니다.

GitHub에는 소스코드, 문서, 환경 설정 및 고정 분할 목록을 보관합니다.

---

## 4. 프로젝트 디렉터리 구조

```text
lung-segmentation/
│
├── .github/
│   └── pull_request_template.md
│
├── classical/
│   └── README.md
│
├── models/
│   ├── unet/
│   │   └── README.md
│   └── fcn/
│       └── README.md
│
├── preprocessing/
│   └── README.md
│
├── evaluation/
│   └── README.md
│
├── dashboard/
│   └── README.md
│
├── results/
│   └── README.md
│
├── data/
│   ├── README.md
│   │
│   ├── MontgomerySet/          # 직접 다운로드, Git 제외
│   │   ├── CXR_png/
│   │   ├── ManualMask/
│   │   │   ├── leftMask/
│   │   │   └── rightMask/
│   │   └── ClinicalReadings/
│   │
│   ├── processed/              # 전처리 후 생성, Git 제외
│   │   ├── train/
│   │   │   ├── images/
│   │   │   └── masks/
│   │   ├── val/
│   │   │   ├── images/
│   │   │   └── masks/
│   │   └── test/
│   │       ├── images/
│   │       └── masks/
│   │
│   └── splits/
│       ├── train.txt
│       ├── val.txt
│       ├── test.txt
│       └── split_manifest.csv
│
├── docs/
│   ├── TEAM_COLLABORATION_GUIDE.md
│   ├── collaboration.md
│   └── data-contract.md
│
├── requirements/
│   ├── classical.txt
│   ├── dashboard.txt
│   └── deep-learning.txt
│
├── prepare_dataset.py
├── verify_dataset.py
├── verify_final_dataset.py
├── requirements.txt
├── .gitignore
└── README.md
```

`data/MontgomerySet`과 `data/processed`는 GitHub에 포함되지 않으며, 직접 준비하거나 프로그램으로 생성합니다.

모델별 폴더는 공동 개발을 위한 기본 구조입니다. 현재 README만 존재하는 폴더는 기능 구현 완료를 의미하지 않습니다.

---

## 5. 개발 환경 준비

### Git 저장소 복제

```powershell
git clone https://github.com/deay0311/lung-segmentation.git
cd lung-segmentation
```

Private 저장소인 경우 GitHub 접근 권한이 있어야 합니다.

### Python 환경

Python과 pip가 설치된 환경에서 다음 명령어를 실행합니다.

```powershell
python -m pip install -r requirements.txt
```

데이터 전처리에는 다음 라이브러리를 사용합니다.

- NumPy
- OpenCV

딥러닝 모델과 대시보드에 필요한 추가 패키지는 담당 영역별 의존성 파일을 참고합니다.

```text
requirements/classical.txt
requirements/deep-learning.txt
requirements/dashboard.txt
```

Windows에서 Python 또는 Conda 환경을 여러 개 사용하는 경우, 실제 패키지가 설치된 인터프리터를 사용해야 합니다.

---

## 6. 원본 데이터 다운로드 및 배치

공식 데이터셋을 다운로드한 뒤 압축을 해제하고, 다음 구조에 맞춰 배치합니다.

```text
data/
└── MontgomerySet/
    ├── CXR_png/
    │   ├── MCUCXR_0001_0.png
    │   └── ...
    │
    ├── ManualMask/
    │   ├── leftMask/
    │   └── rightMask/
    │
    └── ClinicalReadings/
```

확인 사항:

1. `CXR_png`에 PNG 영상 138장이 있는지 확인합니다.
2. `leftMask`와 `rightMask`에 각각 138장이 있는지 확인합니다.
3. 원본과 좌우 마스크의 파일명이 일치해야 합니다.
4. `MontgomerySet` 폴더가 중복으로 중첩되지 않도록 합니다.

**중요:** 실제 마스크 폴더 이름은 `leftMask`, `rightMask`입니다.

---

## 7. 이미지 전처리 방법

### 전처리 목표

모든 영상과 정답 마스크를 동일한 규격으로 변환해 공정한 모델 비교가 가능하도록 합니다.

| 항목 | 규격 |
|---|---|
| 입력 | 원본 흉부 X선 PNG |
| 출력 크기 | 256×256 |
| 영상 채널 | Grayscale |
| 크기 조절 | 종횡비 유지 Letterbox |
| 영상 축소 보간 | INTER_AREA |
| 영상 확대 보간 | INTER_LINEAR |
| 마스크 보간 | INTER_NEAREST |
| Padding | 검은색(0), 중앙 정렬 |
| 마스크 픽셀값 | 배경 0 / 폐 255 |
| 저장 형식 | PNG |

### 전처리 과정

**1. 원본 영상 읽기**

원본 X선을 단일 채널 Grayscale 영상으로 불러옵니다.

**2. 좌우 폐 마스크 병합**

동일한 영상에 대응하는 좌측 폐 마스크와 우측 폐 마스크를 논리 OR 연산으로 병합합니다.

**3. Letterbox 리사이즈**

원본 영상의 가로세로 비율을 유지한 상태로 256×256에 맞게 축소하거나 확대합니다.

남는 공간에는 검은색 여백을 추가합니다.

영상과 마스크는 동일한 크기 조절 및 Padding을 적용하며, 마스크에는 최근접 이웃 보간법을 사용합니다.

**4. 확정 분할 적용**

`data/splits`의 파일명 목록을 읽어 Train, Validation, Test로 저장합니다.

새로운 무작위 분할은 수행하지 않습니다.

**5. 저장**

```text
data/processed/
├── train/
│   ├── images/
│   └── masks/
├── val/
│   ├── images/
│   └── masks/
└── test/
    ├── images/
    └── masks/
```

### 전처리 실행

프로젝트 최상위 폴더에서 실행합니다.

```powershell
python prepare_dataset.py
```

이 명령어는 원본 데이터와 확정 분할 목록을 사용해 전처리 파일을 생성합니다.

이미 `data/processed`가 존재하는 경우에는 기존 데이터를 덮어쓰지 않고 다음 명령어로 비교합니다.

```powershell
python prepare_dataset.py --check-existing
```

**기존 로컬 환경 검증 결과**

```text
[준비] train: 96쌍
[준비] val: 21쌍
[준비] test: 21쌍

[PASS] 현재 data/processed 138쌍과 고정 분할 기반
재현 결과가 픽셀 단위로 동일합니다.
```

### 모델 학습 시 정규화

디스크에 저장하는 전처리 영상은 8비트 PNG 형식을 유지합니다.

모델 학습 시에는 데이터를 불러오는 단계에서 다음과 같이 변환합니다.

- 입력 영상: 픽셀값을 255로 나누어 0~1로 변환
- 정답 마스크: 0/255를 0/1로 변환

저장된 파일 자체의 픽셀값은 변경하지 않습니다.

---

## 8. 데이터 분할 및 환자 누수 방지

### 최종 데이터 분할

| 구분 | 데이터 수 | 비율 | 용도 |
|---|---:|---:|---|
| Train | 96장 | 69.57% | 모델 학습 |
| Validation | 21장 | 15.22% | 모델 및 파라미터 선택 |
| Test | 21장 | 15.22% | 최종 성능 비교 |
| **합계** | **138장** | **100%** | |

모든 팀원은 `data/splits`의 확정 목록을 사용해야 합니다.

**분할 목록을 새로 생성하거나 테스트 영상을 학습 데이터로 이동하는 것은 금지합니다.**

### 환자 누수 문제와 해결

초기 파일 단위 무작위 분할 과정에서 동일 환자의 영상이 Train과 Test에 동시에 포함되는 문제가 발견되었습니다.

임상 판독문을 통해 확인된 동일 환자 관계를 그룹화하고, 동일 환자가 하나의 분할에만 포함되도록 수정했습니다.

| 환자 그룹 | 영상 | 최종 분할 |
|---|---|---|
| 1 | MCUCXR_0113_1, MCUCXR_0117_1 | Test |
| 2 | MCUCXR_0162_1, MCUCXR_0166_1, MCUCXR_0170_1 | Train |

수정 과정에서 영상 2장의 배치를 변경했으며, 기존 96/21/21 분할 개수를 유지했습니다.

**검증 결과**

- 임상 판독문: 138개
- 확인된 환자 그룹: 135개
- 판독문에서 확인한 연결 관계: 4건
- 확인된 분할 간 환자 누수: 0개 그룹

본 검증은 임상 판독문에서 확인 가능한 환자 관계에 기반하며, 명시되지 않은 환자 관계까지 완전히 배제하는 것은 아닙니다.

---

## 9. 최종 데이터셋 검증

원본 데이터와 전처리 결과를 준비한 후 다음 명령어를 실행합니다.

```powershell
python verify_final_dataset.py
```

검증 대상:

- 고정 분할 목록의 파일 수 및 중복 여부
- 원본과 전처리 영상의 파일명 대응
- 영상·마스크의 256×256 형식
- 정답 마스크의 이진 픽셀값
- 원본 좌우 마스크 기반 병합 결과
- 전처리 결과의 일치 여부
- 임상 판독문에서 확인된 환자 관계
- Train/Validation/Test 간 환자 누수

검증 프로그램은 데이터를 수정하지 않습니다.

### 실제 로컬 검증 기록

```text
=== Montgomery CXR 최종 데이터 검증 (읽기 전용) ===

[분할] train: 96/96장
[분할] val: 21/21장
[분할] test: 21/21장

[영상 검사] 읽기·형식 검사 완료: 138/138쌍
[환자 검사] 판독문 138개 / 연결 4건 / 그룹 135개

동일 환자 그룹:
MCUCXR_0113_1, MCUCXR_0117_1 -> test

동일 환자 그룹:
MCUCXR_0162_1, MCUCXR_0166_1, MCUCXR_0170_1 -> train

[환자 검사] 확인된 누수 그룹: 0

========== 최종 검증 결과 ==========
오류: 0건
[PASS] 확인 가능한 자동 검증 항목 모두 통과
```

**참고:** 현재 `verify_final_dataset.py`는 원본 좌우 폐 마스크를 직접 사용하므로 이전 개발 과정에서 생성했던 `Montgomery_Validation/merged_masks` 폴더가 필요하지 않습니다.

---

## 10. 팀원별 역할

| 담당 | 주요 업무 |
|---|---|
| A — 데이터·평가·시각화 | 데이터 전처리 및 검증, 공통 평가 코드, Flask 대시보드 |
| B — Classical | CLAHE + Otsu + 연결 요소 분석 |
| C — U-Net | U-Net 학습·검증·추론·개선 |
| D — FCN | FCN 학습·검증·추론·개선 |

### 공통 개발 규칙

세 모델은 동일한 테스트 세트 21장을 사용해야 합니다.

각 담당자는 다음 자료를 준비합니다.

- 재현 가능한 소스코드 및 실행 명령
- 실제 사용한 파라미터와 실험 설정
- 최종 테스트 21장의 예측 마스크
- 성능 및 처리 시간 기록
- 성공·실패 사례와 원인 분석
- 개선 시도 및 개선 전후 결과

상세한 제출 규칙과 역할별 체크리스트는 다음 문서를 참고합니다.

[팀 협업 규약 — TEAM_COLLABORATION_GUIDE.md](docs/TEAM_COLLABORATION_GUIDE.md)

---

## 11. 예측 마스크 출력 규격

모든 모델 담당자는 공통 평가 프로그램이 읽을 수 있도록 예측 결과를 같은 형식으로 저장합니다.

```text
results/
├── classical/
│   └── predictions/
├── unet/
│   └── predictions/
└── fcn/
    └── predictions/
```

### 저장 규칙

| 항목 | 요구사항 |
|---|---|
| 파일 수 | Test 21장 |
| 파일명 | `data/splits/test.txt`와 동일 |
| 출력 크기 | 256×256 |
| 채널 | 단일 채널 |
| 형식 | PNG |
| 배경 | 0 |
| 예측 폐 영역 | 255 |

출력 파일명은 원본 테스트 영상과 정확히 일치해야 합니다.

확률맵이나 컬러 오버레이는 최종 예측 마스크 파일과 구분해서 저장합니다.

**예측 마스크 이미지도 GitHub에 올리지 않습니다.**

---

## 12. 성능 평가 계획

### 정량적 평가

다음 지표를 사용해 세 방법의 결과를 비교할 예정입니다.

| 지표 | 설명 |
|---|---|
| Dice | 예측 영역과 정답 영역의 겹침 정도 |
| IoU | 교집합과 합집합을 이용한 분할 정확도 |
| 처리 시간 | 이미지당 분할·추론에 걸린 시간 |
| 파라미터 수 | 딥러닝 모델의 학습 가능한 파라미터 규모 |

Dice와 IoU는 동일한 정답 마스크와 테스트 영상을 기준으로 계산합니다.

처리 시간은 측정 장치, 반복 횟수, 전처리 및 파일 입출력 포함 여부를 명시합니다.

### 정성적 평가

원본 X선, 정답 마스크, 각 모델의 예측 결과를 나란히 비교하고 오류 영역을 분석합니다.

특히 다음을 확인할 예정입니다.

- 폐 경계의 누락 또는 과다 분할
- 주변 조직의 잘못된 포함
- 병변 및 명암 변화에 따른 분할 오류
- 모델 간 동일 영상에서의 성능 차이

성공 사례와 실패 사례를 구분하여 개선 가능한 원인을 분석합니다.

**실제 모델 성능값은 아직 산출되지 않았으며, 구현·평가 완료 후 추가합니다.**

---

## 13. GitHub 협업 방법

본 프로젝트는 공동 개발을 위해 GitHub를 사용합니다.

### 기본 협업 원칙

1. `main` 브랜치는 통합 및 검증된 코드를 유지합니다.
2. 팀원은 담당 기능에 맞는 별도 브랜치에서 개발하는 것을 권장합니다.
3. 개발 완료 후 Pull Request를 생성하여 변경 사항을 공유합니다.
4. 기존 공통 데이터 분할 목록은 임의로 수정하지 않습니다.
5. 다른 담당자의 코드나 공통 인터페이스를 변경할 때는 사전에 협의합니다.
6. 실험 결과 및 오류 해결 내역을 가능한 한 기록합니다.

권장 브랜치 이름:

```text
main
feature/classical-baseline
feature/unet-training
feature/fcn-training
feature/evaluation-dashboard
```

GitHub Pull Request 작성 시 `.github/pull_request_template.md`를 활용합니다.

### 의료영상 보호

`.gitignore`를 이용해 원본 및 생성 이미지, 모델 가중치와 개발 환경 파일을 Git 추적 대상에서 제외합니다.

**Private 저장소라도 의료영상 데이터는 업로드하지 않습니다.**

---

## 14. 향후 개발 계획

### Phase 1. 데이터 준비 및 검증 — 완료

- 원본 영상과 마스크 확보
- 좌우 폐 마스크 병합
- Letterbox 256×256 전처리
- 환자 단위 누수 수정
- 96/21/21 고정 분할
- 데이터 재현성 및 무결성 검증

### Phase 2. 모델별 독립 개발 — 예정

- 고전 영상처리 기반 분할 구현
- U-Net 학습 및 예측
- FCN 학습 및 예측

### Phase 3. 공통 평가 — 예정

- Dice·IoU 계산 모듈
- 모델별 성능 CSV 생성
- 처리 시간 및 파라미터 수 비교
- 오류 지도 생성

### Phase 4. 시각화 및 개선 실험 — 예정

- Flask 대시보드 구축
- 모델별 예측 및 정답 비교
- 성공·실패 사례 분석
- 모델 개선 전후 결과 비교

### Phase 5. 보고서 및 발표 — 예정

- 실험 결과 통합
- 데이터 누수 방지 및 실험 설계 설명
- 모델 비교와 실패 원인 분석
- 성능 개선 시도와 한계 정리
- 발표자료 및 최종 보고서 작성

---

## 15. 참고자료

- [U.S. National Library of Medicine — Tuberculosis Chest X-ray Datasets](https://lhncbc.nlm.nih.gov/LHC-publications/pubs/TuberculosisChestXrayDatasets.html)
- [PyTorch 공식 문서](https://docs.pytorch.org/docs/stable/index.html)
- [OpenCV 공식 문서](https://docs.opencv.org/4.x/)
- [Flask 공식 문서](https://flask.palletsprojects.com/)
- [GitHub 협업 문서](https://docs.github.com/en/pull-requests)

본 프로젝트는 대학 컴퓨터비전 수업의 교육·연구 목적 미니 프로젝트입니다.

의료영상 분할 결과는 실제 임상 진단 목적으로 검증된 것이 아닙니다.
