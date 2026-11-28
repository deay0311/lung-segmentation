# 공통 평가 및 오류 지도

저장소 루트에서 실행합니다. 실행에는 `requirements.txt`의 NumPy와 OpenCV가 필요하며, 테스트에는 pytest가 추가로 필요합니다.

```powershell
python -m pip install -r requirements.txt
python -m pip install pytest
python -m pytest tests/ -v
```

## 모델 평가

```powershell
python -m evaluation.evaluate --model unet --pred-dir results/unet/predictions --gt-dir data/processed/test/masks --image-dir data/processed/test/images --split-file data/splits/test.txt --output-dir results/evaluation/unet
```

`--model`은 `classical`, `unet`, `fcn` 중 하나입니다. `--pred-dir`과 `--output-dir`을 생략하면 각각 `results/<model>/predictions`와 `results/evaluation/<model>`을 사용합니다.

기본값은 Montgomery의 테스트 21장입니다. 다른 데이터셋에는 입력 경로와 `--expected-count`, `--dataset`, `--split`을 지정합니다. `--alpha`는 오버레이에서 오류 색상의 혼합 비율이며 기본값은 0.45, 허용 범위는 0~1입니다.

- 목록은 UTF-8 텍스트이며 한 줄에 경로 없는 PNG 파일명 하나를 적습니다. 세 입력 디렉터리에서 대소문자까지 동일한 파일을 읽습니다. 평가는 목록 순서를 따릅니다.
- X선과 마스크는 256×256 단일 채널 uint8 PNG입니다. 정답 및 예측 마스크는 배경 0과 폐 영역 255를 사용합니다. 확률맵의 이진화는 모델 단계에서 수행합니다.
- 전체 입력 검증을 통과한 후 결과를 임시 위치에 작성하고 모든 파일이 저장되면 지정한 출력 경로에 게시합니다. 기존 출력 디렉터리가 있으면 종료합니다. 재평가 시 새 출력 경로를 지정하세요.

## 결과 파일

| 파일 | 내용 |
|---|---|
| `per_image_metrics.csv` | `filename,model,dice,iou,tp,fp,fn,tn,total_pixels` |
| `summary.json` | 모델·데이터셋·분할, 이미지 수, 이미지별 점수 통계, 픽셀 합계, 전체 픽셀 기준 점수와 평가 규약 |
| `classification_maps/<filename>` | TP 녹색, FP 빨간색, FN 파란색, TN 검은색 |
| `error_maps/<filename>` | FP 빨간색, FN 파란색, 나머지는 검은색 |
| `overlays/<filename>` | FP와 FN 위치에만 오류 색상을 혼합한 X선 |

Dice는 `2TP / (2TP + FP + FN)`, IoU는 `TP / (TP + FP + FN)`입니다. 정답과 예측 모두 폐 영역이 비어 있으면 두 점수는 1.0입니다. 한쪽만 비어 있으면 두 점수는 0.0입니다.

모델 비교에는 이미지별 평균 Dice와 IoU를 사용합니다. 표준편차는 모집단 기준입니다. Pixel-pooled 점수는 전체 이미지의 TP·FP·FN을 합산한 뒤 계산합니다.

## 세 모델 비교

```powershell
python -m evaluation.evaluate compare --evaluation-dir results/evaluation
```

지정한 경로 아래에 `classical`, `unet`, `fcn` 평가 결과가 필요합니다. 세 결과의 파일 목록 순서, 데이터셋, 분할, 지표 규약이 일치하면 `model_comparison.csv`를 생성하거나 교체합니다. 검증에 실패하면 이전 비교 파일을 보존합니다.
