# U-Net

C 담당. PyTorch 기반 U-Net 학습 및 추론 코드를 둡니다. [입출력 규격](../../docs/data-contract.md)

# U-Net 기반 흉부 X-ray 폐 영역 분할

## 프로젝트 개요

본 프로젝트는 Montgomery County Chest X-ray Dataset을 이용하여 흉부 X-ray 영상에서 좌우 폐 영역을 자동으로 분할하는 것을 목표로 한다.

본 프로젝트에서는 PyTorch 기반 U-Net 모델을 구현하고 학습하여 폐 영역을 예측한다. 또한 기본 손실 함수와 개선된 손실 함수를 적용한 두 가지 실험을 진행하고, Dice Score와 IoU를 이용하여 성능을 비교하였다.

### 담당 영역
- C 파트: U-Net 기반 폐 영역 분할
- 데이터셋: Montgomery County Chest X-ray Dataset
- 프레임워크: PyTorch
- 실행 환경: CPU (i5-7500)

## 실행 방법

모든 명령은 프로젝트 최상위 폴더인 `lung-segmentation/`에서 실행한다.

### 라이브러리 설치

프로젝트에 필요한 라이브러리를 설치한다.

```powershell
py -m pip install -r requirements.txt
```

### 기본 U-Net 학습 및 예측

```powershell
py -m models.unet.unet_train
```

실행 과정:
1. Train, Validation, Test 데이터 로딩
2. 기본 U-Net 모델 생성
3. Train 데이터 학습
4. Validation Dice 기준 최고 성능 모델 저장
5. 저장된 모델을 이용한 Test 데이터 예측
6. 예측 마스크 저장

### 개선 U-Net 학습 및 예측

```powershell
py -m models.unet.unet_train_improved
```

실행 과정:
1. Train, Validation, Test 데이터 로딩
2. BCE Loss와 Dice Loss를 결합한 손실 함수 적용
3. 개선 U-Net 모델 학습
4. Validation Dice 기준 최고 성능 모델 저장
5. 저장된 모델을 이용한 Test 데이터 예측
6. 예측 마스크 저장

### 추론 시간 측정

개선 U-Net 학습이 완료된 후 실행한다.

```powershell
py -m models.unet.measure_inference
```

Test 이미지 21장을 대상으로 추론 시간을 측정한다.

- 첫 번째 이미지는 워밍업에 사용하며 측정에서 제외한다.
- 각 이미지의 모델 추론 시간을 측정한다.
- 이미지별 추론 시간, 평균 추론 시간, 총 추론 시간을 출력한다.

### 사전 확인 사항

- `data/splits/`에 Train, Validation, Test 목록 파일이 있어야 한다.
- 전처리된 이미지와 마스크가 각 데이터 분할 폴더에 존재해야 한다.
- 학습이 완료되면 `checkpoints/` 폴더와 모델 체크포인트가 자동 생성된다.
- 예측 마스크는 `results/unet/predictions/`에 저장하도록 설정해야 한다.

## U-Net 모델 구조

기본 U-Net 구조를 사용하여 폐 영역 분할 모델을 구현하였다.

### 모델 구성
- 입력 채널: 1
- 출력 채널: 1
- 입력 크기: 256×256
- Encoder: 64, 128, 256, 512 채널
- Bottleneck: 1024 채널
- Decoder: Transposed Convolution 및 Skip Connection
- Convolution 블록: Conv2d + BatchNorm + ReLU
- 출력: 폐 영역에 대한 픽셀별 예측값(Logits)

모델의 출력에 Sigmoid를 적용하고 임계값 0.5를 기준으로 폐 영역과 배경을 구분하였다.

### 모델 파라미터 수

31,042,369개

## 기본 실험 (Baseline)

기본 실험에서는 BCEWithLogitsLoss를 손실 함수로 사용하였다.

| 항목 | 설정 |
|---|---|
| Loss Function | BCEWithLogitsLoss |
| Optimizer | Adam |
| Learning Rate | 0.0001 |
| Batch Size | 1 |
| Epochs | 50 |
| Threshold | 0.5 |
| Device | CPU |
| 모델 선택 기준 | Validation Dice |

### 학습 결과
- 최고 Validation Dice: 0.9718
- 최고 성능 체크포인트: Epoch 36
- 체크포인트 경로: `checkpoints/best_unet.pth`

예측 결과는 다음 경로에 저장하였다.

```text
results/
└── unet/
    └── predictions/
```

## 개선 실험 (Improvement Experiment)

기본 실험에서 사용한 BCEWithLogitsLoss에 Dice Loss를 결합하여 개선 실험을 진행하였다.

픽셀 단위 분류 오차를 계산하는 BCE Loss와 실제 폐 영역의 겹침 정도를 반영하는 Dice Loss를 함께 사용하였다.

### 개선된 손실 함수

```python
def dice_loss(logits, targets, smooth=1.0):
    probabilities = torch.sigmoid(logits)

    probabilities = probabilities.view(-1)
    targets = targets.view(-1)

    intersection = (probabilities * targets).sum()

    dice = (2.0 * intersection +
```
## 학습 결과 분석

Validation Dice 비교

기존 U-Net (BCE)

0.9718

Epoch 36

개선 U-Net (BCE + Dice)

0.9731

Epoch 39~40

Validation Dice 향상
+0.0013

비교 항목	                    |기존 모델	|개선 모델
Loss	                    |BCE	|BCE + Dice
Epoch	                    |50 	|50
Batch Size	        |1	            |1
Learning Rate	        |0.0001	|0.0001
최고 Validation Dice       |0.9718	|0.9731
최고 Epoch	        |36	            |39~40

## 출처와 AI 사용

ChatGPT: 모델 구현 초안 작성 및 코드 검토, 모델 학습 결과 정리 및 비교, 문서 초안 작성 
