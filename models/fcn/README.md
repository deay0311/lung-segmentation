# FCN

D 담당. PyTorch 기반 FCN 학습 및 추론 코드를 둡니다. [입출력 규격](../../docs/data-contract.md)

Montgomery CXR 데이터셋(256×256, Train 96 / Val 21 / Test 21)에서 사전학습 FCN-ResNet50을 학습·평가한다.
데이터 분할은 `data/splits`의 고정 목록을 사용하며, Test 세트는 학습·모델 선택에 사용하지 않는다.

## 환경

- Python, PyTorch, torchvision, NumPy, Pillow (`requirements/deep-learning.txt` 참고)
- 최초 실행 시 torchvision 사전학습 가중치(`fcn_resnet50_coco`)를 자동 다운로드하므로 인터넷 연결이 필요하다.
- 실험 환경: NVIDIA GeForce RTX 4070 SUPER (CUDA)

## 사전 조건

`data/processed/{train,val,test}/{images,masks}`가 준비되어 있어야 한다. (`python prepare_dataset.py`, 루트 README 참고)

## 실행 방법

프로젝트 최상위 폴더에서 실행한다.

```bash
# baseline
python models/fcn/run_fcn.py --tag baseline
python models/fcn/run_fcn.py --tag baseline_s43 --seed 43
python models/fcn/run_fcn.py --tag baseline_s44 --seed 44

# 개선 실험: 데이터 증강
python models/fcn/run_fcn.py --tag aug --aug
python models/fcn/run_fcn.py --tag aug_s43 --aug --seed 43
python models/fcn/run_fcn.py --tag aug_s44 --aug --seed 44

# 개선 실험: BCE + Dice loss
python models/fcn/run_fcn.py --tag dice --dice-loss
python models/fcn/run_fcn.py --tag dice_s43 --dice-loss --seed 43
python models/fcn/run_fcn.py --tag dice_s44 --dice-loss --seed 44
```

## 옵션

| 옵션 | 기본값 | 설명 |
| --- | --- | --- |
| `--tag` | baseline | 결과 저장 폴더 이름 (`results/fcn/<tag>/`) |
| `--seed` | 42 | 랜덤 시드 |
| `--epochs` | 50 | 학습 Epoch 수 |
| `--batch-size` | 8 | 배치 크기 |
| `--lr` | 1e-4 | 학습률 (Adam) |
| `--aug` | 꺼짐 | 학습 데이터 증강 (±10° 회전, 밝기·대비 0.9~1.1배, 각 50%) |
| `--dice-loss` | 꺼짐 | 손실을 0.5·BCE + 0.5·Dice loss로 변경 |
| `--imagenet-norm` | 꺼짐 | 모델 앞단에 ImageNet 정규화 적용 (실험에서는 사용하지 않음) |
| `--overwrite` | 꺼짐 | 같은 `--tag`의 기존 결과(예측 PNG 등) 덮어쓰기 허용. 없으면 기존 결과가 있을 때 학습 전에 중단한다. |
| `--submit` | 꺼짐 | 이 옵션을 줄 때만 해당 결과를 팀 공통 경로 `results/fcn/predictions/`로 복사한다. (예측 21장이 모두 있을 때만 갱신) |

## 학습 설정 (공통)

- 모델: torchvision `fcn_resnet50` (사전학습) + 출력층 1채널 교체
- 손실: BCEWithLogitsLoss (보조 분류기 가중치 0.4), 옵티마이저: Adam
- 입력: 256×256, 0~1 스케일 후 3채널 복제
- 모델 선택: Val Dice가 가장 높은 Epoch의 체크포인트
- 좌우 반전은 흉부 X선의 해부학적 비대칭(심장 위치) 때문에 증강에서 제외

## 구현 상세

- 구현: torchvision `fcn_resnet50` (ResNet-50 백본), COCO의 VOC 20개 전경 범주와 배경을 대상으로 학습된 가중치로 초기화하고, 주·보조 헤드의 마지막 층을 각각 1채널로 교체해 폐 분할에 미세조정
- 출력 해상도: 모델 내부에서 bilinear 보간으로 입력 크기(256×256)에 맞춘다.
- 이진 마스크는 sigmoid 확률 0.5 이상을 폐(255)로 변환한다. 아래 학습 실험과 공식 공통 평가에 0.5를 사용했다.
- 학습 시작 전에 `data/processed`의 Train/Val/Test가 `data/splits`의 고정 목록(96/21/21)과 정확히 일치하는지, 분할 간 겹침이 없는지 검사한다. 어긋나면 학습하지 않고 중단한다.
- 모델 선택(체크포인트, 개선 방법)은 Validation Dice로 했고, Test는 최종 평가에만 사용했다.
- 같은 시드라도 GPU 연산 특성상 결과가 소폭 달라질 수 있어 시드 3개의 평균으로 비교했다.

## 출력

`results/fcn/<tag>/`

- `predictions/` : Test 21장 예측 마스크 (256×256, PNG, 배경 0 / 폐 255)
- `fcn_metrics.json` : 설정, Epoch별 학습 기록(history), Test Dice·IoU, 추론 시간, 파라미터 수
- `fcn_per_image.csv` : Test 이미지별 Dice·IoU
- `best_fcn.pth` : 최고 Val Dice 체크포인트

팀 공통 제출 경로 `results/fcn/predictions/`에는 최종으로 정해진 결과만 둔다. (`--submit` 또는 수동 복사). `--submit`을 주지 않으면 이 경로는 바뀌지 않는다.

## 측정 기준

- **추론 시간:** batch 1, 모델 forward + sigmoid + 이진 마스크 생성(threshold 0.5) 기준 (파일 입출력·전처리·GPU 전송·모델 로딩 제외). GPU 워밍업 10회 후 Test 21장을 1장씩 측정한 평균. 장치: NVIDIA GeForce RTX 4070 SUPER
- **파라미터 수:** 추론 시 사용하지 않는 보조 분류기(aux head)를 제외한 값

## 결과 (설정당 시드 42·43·44, 실행당 Test 21장)

| 설정 | 최고 Val Dice | Test Dice | Test IoU |
| --- | ---: | ---: | ---: |
| Baseline | 0.971910 ± 0.000665 | 0.977140 ± 0.000252 | 0.955410 ± 0.000503 |
| Augmentation | 0.973346 ± 0.000468 | 0.978043 ± 0.000170 | 0.957103 ± 0.000326 |
| BCE+Dice | 0.971486 ± 0.000264 | 0.977505 ± 0.000037 | 0.956101 ± 0.000086 |

표는 설정별 평균 ± 시드 간 표본표준편차입니다. 이미지별 CSV의 실행 평균을 반올림 전에 집계했고 최고 Val Dice는 JSON을 사용했습니다. 증강은 세 시드 모두에서 가장 높은 Val·Test Dice를 기록했습니다. Baseline 대비 평균 Test Dice는 증강 **+0.000903**(약 +0.0903%p), BCE+Dice **+0.000365**(약 +0.0365%p)입니다. 관측된 시드 간 표준편차는 BCE+Dice가 가장 작았습니다.

담당자는 기존 Baseline 시드 42 결과 폴더 유실로 해당 실행만 동일 조건에서 재학습했다고 밝혔습니다. 기존 시드 43·44와 재학습한 42를 사용해 집계를 갱신했습니다. 유실 전 원본은 미확보입니다.

9개 실행의 공식 Test 21장 목록, 최고 Validation 점수와 선택 epoch, 이미지별 CSV 집계와 JSON을 대조했습니다. 당시 분할 검증 기록은 Baseline 42와 Augmentation 42에 있습니다. 나머지 7건의 당시 Train·Validation 입력 직접 증빙, 통계적 유의성 및 외부 일반화는 미확인입니다.

## 공식 공통 평가와 임계값 추가 실험

| 기록 | Test Dice | Test IoU | 조건 |
| --- | ---: | ---: | --- |
| 공식 공통 평가 | 0.977850 | 0.956733 | 기존 Augmentation, 시드 42, epoch 44, 0.50 |
| 별도 3시드 비교 | 0.978043 | 0.957103 | Augmentation 설정 평균 |
| 별도 CPU 임계값 실험 | 약 0.977976 | 약 0.956967 | 기존 체크포인트, Validation 선정 0.55 |

별도 CPU 실험은 FP 1,107픽셀 감소, FN 1,072픽셀 증가 및 **PASS_WITH_WARNING**을 기록했습니다. 공식 대표 체크포인트와 임계값은 유지됩니다. [공통 평가 출처](../../docs/evaluation-provenance.md)

별도 작업 복사본에서 재현하려면 공식 전처리 데이터와 `results/evaluation/fcn_threshold/`의 `best_fcn.pth`, `fcn_metrics.json`, `fcn_per_image.csv`를 준비하고 루트에서 `python models/fcn/evaluate_thresholds.py`를 실행합니다. 스크립트는 고정 경로 `threshold_experiment/`에 기록하며 이미 폴더가 있으면 중단합니다. 저장된 실험은 [대시보드](../../dashboard/README.md)에서 조회할 수 있습니다.

## 출처와 AI 사용

- `run_fcn.py`는 torchvision의 FCN-ResNet50에 `FCN_ResNet50_Weights.DEFAULT`를 지정하고 주·보조 출력 헤드를 단일 채널로 교체합니다. DEFAULT는 COCO 부분집합으로 학습한 `COCO_WITH_VOC_LABELS_V1`입니다. 저장된 학습 설정에는 증강, seed 42, 50 epochs 및 best epoch 44가 기록되어 있습니다. 실제 학습 환경 버전과 당시 upstream 파일 해시, 체크포인트 재배포 조건은 미확인입니다. [torchvision 공식 가중치 문서](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.segmentation.fcn_resnet50.html) · [제3자 고지 초안](../../THIRD_PARTY_NOTICES.md)
- `evaluate_thresholds.py`는 임계값 추가 실험에서 `weights=None, weights_backbone=None`으로 구조를 만들고 로컬 체크포인트를 로드합니다. 공식 Test 임계값은 0.50이며, 별도 CPU 실험의 Validation 선정값 0.55는 `PASS_WITH_WARNING`으로 기록했습니다. [공통 평가 출처 요약](../../docs/evaluation-provenance.md)
- 담당자 고지에 따르면 Gemini는 학습 스크립트 초안, Claude는 코드 검토·개선 제안, 분할 검증, 결과 덮어쓰기 방지와 시연 코드 작성 보조에 사용했습니다. [담당별 AI 고지](../../THIRD_PARTY_NOTICES.md#생성형-ai-활용-고지)
