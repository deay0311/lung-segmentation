# Classical Lung Segmentation

Montgomery Chest X-ray 데이터셋의 OpenCV 기반 폐 영역 분할 모델입니다.

## 1. 구성 파일
- `baseline.py`: Classical Baseline
- `improved_v3.py`: Improved V3
- `README.md`: 실행 방법 및 알고리즘 설명

## 2. 실행 환경
- Python 3.9 이상 권장
- NumPy
- OpenCV-Python

설치: `pip install numpy opencv-python`

## 3. 데이터 규격
- 입력 크기: 256 x 256
- 입력 형식: Grayscale
- Train: 96개
- Validation: 21개
- Test: 21개
- 공식 목록: `data/splits/{train,val,test}.txt`
- 입력 경로: `data/processed/{split}/images/`

## 4. Baseline 알고리즘
처리 순서: CLAHE -> Gaussian Blur -> Otsu Inverse -> ROI -> Opening -> Closing -> Connected Components

| 항목 | 설정 |
|---|---|
| CLAHE clipLimit | 2.0 |
| CLAHE tileGridSize | (8, 8) |
| Gaussian Blur | (5, 5) |
| ROI x | 8~92% |
| ROI y | 8~95% |
| Opening | Ellipse (3, 3) |
| Closing | Ellipse (7, 7) |
| Component 면적 | 0.5~35% |

## 5. Improved V3 알고리즘
처리 순서: CLAHE -> Gaussian Blur -> Otsu Inverse -> Foreground Mask -> Opening -> Closing -> Connected Components -> 좌우 중심 좌표 필터링

| 항목 | 설정 |
|---|---|
| CLAHE clipLimit | 2.0 |
| CLAHE tileGridSize | (8, 8) |
| Gaussian Blur | (5, 5) |
| Foreground Mask | original image > 5 |
| Opening / Closing | 3 x 3 ones |
| 왼쪽 중심 x | 45~130 |
| 오른쪽 중심 x | 135~220 |

## 6. 실행 방법
프로젝트 루트에서 다음 명령으로 데이터를 준비하고 검증합니다.

`python prepare_dataset.py`

`python verify_final_dataset.py`

Baseline Validation:

`python models/classical/baseline.py --split val`

Improved V3 Validation:

`python models/classical/improved_v3.py --split val`

공식 Test 예측은 담당자가 실행합니다.

`python models/classical/improved_v3.py --split test`

기본 분할은 val이며 train, val, test를 지정할 수 있습니다.
입출력 경로는 --input-dir 및 --output-dir 옵션으로 변경할 수 있습니다.

## 7. 출력 규격
| 분할 | 기본 출력 경로 |
|---|---|
| Train | results/classical/train_predictions/ |
| Validation | results/classical/val_predictions/ |
| Test | results/classical/predictions/ |

- 크기: 256 x 256
- 자료형: uint8
- 배경: 0
- 분할 영역: 255
- 형식: PNG
- 원본 파일명 유지
- 처리 시간은 마스크 생성 시간이며 파일 읽기/저장 시간은 제외

## 8. 기존 실험 Validation 결과
다음은 이전 실험 분할의 참고 기록이며 공식 프로젝트 분할 결과가 아닙니다.

| 모델 | IoU | Dice |
|---|---:|---:|
| Baseline | 0.504803 | 0.606015 |
| Improved V2 | 0.652500 | 0.775000 |
| Improved V3 | **0.683095** | **0.805920** |

Improved V3 Precision: 0.879367

Improved V3 Recall: 0.757514

Baseline과 V3는 각각 21개 이미지의 이전 Validation 기록입니다. V2 수치는 기존 실험 기록을 바탕으로 기재했으며 원본 CSV를 이번에 재확인하지 않았습니다.

이전 Validation에서 V3가 가장 높은 IoU와 Dice를 기록하여 최종 후보로 선택되었습니다. 공식 분할에서 같은 성능을 보장하지 않습니다.

공식 Test 평가 결과는 아직 포함하지 않았습니다.

## 9. 검증 범위
- Python 문법 검사 통과
- 가상 256 x 256 이미지 실행 검사 통과
- 출력 크기, 자료형, 픽셀값 형식 검사 통과
- 실제 의료영상 재평가 및 공식 Test 평가는 미실시

## 10. 데이터 관리
GitHub에는 코드와 문서만 업로드합니다.
- 원본 및 전처리 의료영상 업로드 금지
- Ground Truth 및 Prediction 마스크 업로드 금지
- 모델 가중치 및 대용량 실험 산출물 업로드 금지

## 11. AI 도구 사용
ChatGPT를 코드 작성 및 문서 정리에 보조 도구로 활용했습니다. 생성된 코드는 문법 검사와 가상 입력을 이용한 기본 실행 검사를 수행했습니다.
