## 데이터셋 설치 및 재현 (Montgomery County CXR)

> **중요:** 교수님 안내에 따라 의료영상 데이터 자체(원본 X선, 좌우 마스크, 전처리 영상, 예측 PNG 및 미리보기)를 GitHub에 올리지 않습니다. 저장소에는 코드·문서와 고정 분할 목록만 관리합니다.

### 1. 데이터셋과 공식 출처

- 데이터셋: **Montgomery County Chest X-ray Dataset**, 총 **138장**
- 공식 데이터 안내: https://lhncbc.nlm.nih.gov/LHC-publications/pubs/TuberculosisChestXrayDatasets.html
- 공식 파일 목록: https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Montgomery-County-CXR-Set/MontgomerySet/index.html
- 공식 ReadMe: https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Montgomery-County-CXR-Set/MontgomerySet/NLM-MontgomeryCXRSet-ReadMe.pdf

각 팀원이 공식 출처에서 데이터셋을 내려받고 압축을 풀어 아래 경로에 배치합니다. **프로젝트 폴더를 기준으로 실행합니다.**

```text
lung-segmentation/
├── prepare_dataset.py
├── verify_dataset.py
├── verify_final_dataset.py
├── data/
│   ├── MontgomerySet/                   # 다운로드 후 직접 배치, Git 제외
│   │   ├── CXR_png/                     # 원본 X선 138장
│   │   ├── ManualMask/
│   │   │   ├── leftMask/                # 좌측 폐 마스크 138장
│   │   │   └── rightMask/               # 우측 폐 마스크 138장
│   │   └── ClinicalReadings/            # 임상 판독문 138개
│   ├── splits/                          # Git에 포함: 확정 분할 목록
│   │   ├── train.txt
│   │   ├── val.txt
│   │   ├── test.txt
│   │   └── split_manifest.csv
│   ├── processed/                       # 실행 후 생성, Git 제외
│   │   ├── train/{images,masks}/
│   │   ├── val/{images,masks}/
│   │   └── test/{images,masks}/
│   └── Montgomery_Validation/           # 과거 검증 과정 생성물, Git 제외
└── docs/
    └── TEAM_COLLABORATION_GUIDE.md
```

**폴더 이름 주의:** 실제 이 프로젝트의 폴더명은 `leftMask`, `rightMask`입니다. 압축파일 내부에서 `MontgomerySet` 디렉터리가 한 단계 더 중첩되지 않도록 확인하세요.

### 2. Python 환경 준비

프로젝트 루트에서 다음 명령어를 실행합니다.

```powershell
python -m pip install -r requirements.txt
```

최소한 `numpy`, `opencv-python`이 필요합니다. PyTorch 등 모델별 패키지는 해당 담당자의 의존성 파일을 따릅니다. Windows에서 여러 Python이 설치되어 있다면 `python` 대신 사용할 가상환경/Conda의 Python 실행 파일을 지정하세요.

### 3. 확정된 데이터 분할 (임의 변경 금지)

| 세트 | 영상 수 | 용도 |
|---|---:|---|
| Train | 96장 | 모델 학습 |
| Validation | 21장 | 파라미터·체크포인트 선택 |
| Test | 21장 | 최종 비교 평가 |
| **합계** | **138장** | |

`data/splits/*.txt`와 `split_manifest.csv`가 **확정된 기준**입니다. `prepare_dataset.py`는 이 목록을 읽기만 하고 새로 무작위 분할하지 않습니다.

임상 판독문에서 확인한 동일 환자 영상의 분할은 다음과 같습니다.
- `MCUCXR_0113_1`, `MCUCXR_0117_1` → Test
- `MCUCXR_0162_1`, `MCUCXR_0166_1`, `MCUCXR_0170_1` → Train

최종 데이터 검증 당시 **138쌍 검사, 오류 0건, 확인된 환자 누수 그룹 0개**였습니다. 단, 판독문에 기록되지 않은 환자 관계는 검증할 수 없습니다.

### 4. 원본 이미지 전처리

다음 순서로 처리합니다.

1. 원본 X선을 **단일 채널 Grayscale**로 읽습니다.
2. 좌측·우측 폐 마스크를 논리 OR로 병합합니다.
3. 영상의 **종횡비를 유지하면서 256×256 Letterbox**로 변환합니다.
   - 축소 영상: `cv2.INTER_AREA` (확대 시 `cv2.INTER_LINEAR`)
   - 마스크: `cv2.INTER_NEAREST`
   - 남는 영역: 검은색(0) Padding을 중앙 기준으로 배치
4. 확정된 `splits` 목록에 따라 `data/processed/{train,val,test}/{images,masks}`에 저장합니다.
5. 저장 영상은 **8비트 Grayscale PNG**, 마스크는 **0(배경)/255(폐) 이진 PNG**입니다.

**새 PC에서 처음 생성할 때:** `data/processed/`가 아직 없어야 합니다.

```powershell
python prepare_dataset.py
```

**이미 생성된 데이터를 덮어쓰지 않고 픽셀 단위로 재검증할 때:**

```powershell
python prepare_dataset.py --check-existing
```

**기존 결과를 보존하고 별도 폴더에 재생성할 때:**

```powershell
python prepare_dataset.py --output data/processed_rebuilt
```

이 프로그램은 기존 `processed`를 자동 덮어쓰지 않습니다. 같은 파일을 다른 분할에 배치하거나 테스트 세트를 재추첨하지 않습니다.

**모델에서 배열로 로딩할 때:** 입력 영상을 `255`로 나눠 0~1로 정규화하고 정답 마스크도 0/1로 변환합니다. **디스크에 저장된 PNG 픽셀값 자체는 변경하지 않습니다.**

### 5. 데이터 검증

기존 개발 PC에서 완료한 검증:

```powershell
python prepare_dataset.py --check-existing
python verify_final_dataset.py
```

기존 결과: `[PASS]`, 138쌍, 확인된 환자 누수 0건.

**최종 검증 프로그램 개선 완료:** `verify_final_dataset.py`는 `data/MontgomerySet/ManualMask/leftMask`와 `rightMask`를 직접 읽어 내부에서 마스크를 병합한 후 256×256 Letterbox 결과를 픽셀 단위로 비교합니다. **`data/Montgomery_Validation/merged_masks` 폴더는 더 이상 필요하지 않습니다.**

따라서 새 팀원은 `MontgomerySet` 원본, Git에 저장된 `splits`, Python 의존성만 갖추면 다음과 같이 재현·검증할 수 있습니다.

```powershell
python prepare_dataset.py
python prepare_dataset.py --check-existing
python verify_final_dataset.py
```

검증은 전처리 영상/마스크 138쌍, 원본 좌우 마스크, 분할 TXT/CSV 대응 및 판독문 기반 동일 환자 누수 여부를 확인합니다. **임시 합성 데이터로 정상 통과와 마스크 손상 탐지를 테스트했으며, 새 팀원의 실제 PC에서의 재현 성공은 별도 확인이 필요합니다.**

### 6. 세 모델 공통 실험 및 제출 규격

| 담당 | 구현 | 인계 항목 |
|---|---|---|
| A — 데이터·평가·Flask | 분할 검증, Dice·IoU, 비교 화면 | 공통 평가 코드, 비교표, 오류 분석 |
| B — 고전 영상처리 | CLAHE → Otsu → 연결 요소 분석 | 코드·실행 명령·선택한 파라미터·Test 21장 예측 |
| C — U-Net | 학습·검증·추론 | 코드·학습 로그·학습 설정·Test 21장 예측 |
| D — FCN | 학습·검증·추론 | 코드·학습 로그·학습 설정·Test 21장 예측 |

- 세 방법 모두 **같은 Test 21장**을 평가하며, 테스트 정답을 파라미터 튜닝에 쓰지 않습니다.
- 모든 예측은 `MCUCXR_XXXX_X.png` 형식의 원래 파일명, **256×256 단일 채널 PNG**, **픽셀값 0/255**로 통일합니다.
- 예측 마스크는 로컬의 `results/{classical,unet,fcn}/predictions/`에 생성하고 **GitHub에 올리지 않습니다**.
- 실험 기록에는 **Dice, IoU, 이미지당 처리 시간(측정 조건 포함)**, 딥러닝 모델의 **파라미터 수**, 성공·실패 원인, 개선 전후 결과, 사용한 라이브러리·외부 코드 및 출처를 남깁니다.
- 상세 제출 체크리스트와 Git 협업 규칙: [`docs/TEAM_COLLABORATION_GUIDE.md`](docs/TEAM_COLLABORATION_GUIDE.md)

### 7. GitHub 업로드 주의사항

수업 안내: **“데이터 자체는 GitHub에 올리지 말고, README에 다운로드 경로와 폴더 구조만 적습니다.”**

- **업로드:** `.py`, `README.md`, `.gitignore`, `docs/*.md`, 의존성 설정 파일, `data/splits/*.txt`, `data/splits/*.csv` (환자 정보 등 민감 내용이 없는지 확인)
- **업로드 금지:** `data/MontgomerySet/`, `data/processed/`, `data/Montgomery_Validation/`, 임상 판독문, 원본·전처리·정답·예측·미리보기 **이미지 파일**.
- 커밋 전 `git status --short --untracked-files=all`로 변경 파일을 확인합니다.
- `.gitignore`는 이미 추적되는 파일을 자동으로 제거하지 않으므로, 의료영상이 한 번이라도 추적되었다면 별도의 추적 해제 및 커밋 이력 확인이 필요합니다.

### 8. 현재 완료 상태 및 예정 작업

**확인된 완료:** 원본/마스크 138장 검증, 좌우 마스크 병합, Letterbox 256×256, 96/21/21 확정 분할, 임상 판독문 기반 환자 누수 수정, 기존 Windows 환경 최종 검증 PASS, `prepare_dataset.py --check-existing` 정상 작동 확인.

**예정:** 신규 PC에서 재현 명령 실측 확인 → 팀원별 모델 구현 및 Test 예측 결과 인계 → 공통 Dice·IoU 평가 → Flask 시각화·오류 분석 → 개선 실험 및 발표·보고서.

> 이 문서는 기존 루트 `README.md`에 **추가/병합할 본문**입니다. 기존 README 원본은 현재 제공되지 않아 원래 섹션·설명을 삭제하거나 덮어쓰지 않았습니다.
