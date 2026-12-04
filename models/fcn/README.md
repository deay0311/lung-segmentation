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

- 구현: torchvision `fcn_resnet50` (ResNet-50 백본), COCO(VOC 21클래스) 사전학습 가중치 사용
- 출력 해상도: 모델 내부에서 bilinear 보간으로 입력 크기(256×256)에 맞춘다.
- 이진 마스크: sigmoid 후 임계값 0.5 이상을 폐(255)로 변환한다. 임계값은 기본값 0.5로 고정했고 튜닝하지 않았다.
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

## 결과 (시드 3개 평균, Test 21장)

| 실험 | Val Dice | Test Dice | Test IoU |
| :--- | :---: | :---: | :---: |
| `baseline` | 0.9719 | 0.9771 | 0.9554 |
| `aug` | **0.9733** | **0.9780** | **0.9571** |
| `dice` | 0.9715 | 0.9775 | 0.9561 |

- 파라미터 수: 32,946,753 (aux head 제외), 추론 시간 약 6~7 ms/장 (RTX 4070 SUPER, 시드 9회 평균 6.4 ms)
- 증강(aug)이 Val·Test 모두에서 가장 높고 시드 간 변동도 가장 작았다 (Test Dice +0.0009 vs baseline). 다만 차이는 작다.
- Dice loss는 Test Dice +0.0004로 차이가 매우 작고 Val Dice는 baseline보다 낮아, 효과가 뚜렷하다고 보기 어렵다.
- baseline이 이미 높아 개선 폭은 작고, Test가 21장이라 차이는 참고용이다.

> 이 결과는 학습 목적의 실험이며 진단 성능을 의미하지 않는다.

## 출처와 AI 사용

- 사전학습 가중치: torchvision `FCN_ResNet50_Weights`
- 코드 작성·검토 보조: Gemini (학습 스크립트 초안), Claude (검토·개선 제안·문서 정리)