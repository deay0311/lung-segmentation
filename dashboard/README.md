# 폐 영역 분할 비교 대시보드

Montgomery 테스트 영상, 정답 마스크, Classical·U-Net·FCN의 평가 결과를 조회하는 로컬 Flask 대시보드입니다.

## 실행

저장소 루트에서 실행합니다.

```powershell
python -m pip install -r requirements/dashboard.txt
python -m dashboard.app
```

브라우저에서 [http://127.0.0.1:5000](http://127.0.0.1:5000)을 엽니다. 포트는 `--port 5001`처럼 변경할 수 있습니다. 서버는 루프백 주소에 바인딩되며 디버거는 기본 실행에서 꺼져 있습니다.

## 실제 모델 결과 연결

1. 예측 마스크를 `results/<model>/predictions/`에 저장합니다. 테스트 목록과 동일한 파일명으로 256×256, 8비트 단일 채널 0/255 PNG를 준비합니다.
2. `python -m evaluation.evaluate --model <model>`을 실행합니다. 기본 결과는 `results/evaluation/<model>/`에 생성됩니다.
3. Flask를 재시작합니다. CSV와 JSON은 시작할 때 검증해서 읽습니다. 테스트 파일명, 데이터셋, 분할, 지표 규약이 일치하는 평가만 모델 요약과 비교에 포함합니다.

원본과 정답은 모델 예측이 없어도 조회할 수 있습니다. 평가가 누락된 모델에는 빈 상태가 표시됩니다. `results/evaluation/sanity_check/`의 결과는 모델 비교에서 제외합니다.

## 기능과 파일

- 모델별 결과 없음·준비 완료·오류 상태와 평균 Dice·IoU, 표준편차, 평가 건수, 0~1 비교 그래프
- 영상·모델 선택, 이전·다음 탐색, 원본·정답·예측 마스크와 전체 분류 지도 조회 및 확대
- 저장된 예측 마스크와 FP/FN 오류 지도를 사용한 실시간 오버레이. 불투명도는 0~100%, 초기값은 50%입니다.
- 같은 테스트 목록에서 평가된 두 모델의 한 영상 비교
- 파일명·Dice·IoU 정렬과 Dice 또는 IoU 하위 5장의 점수, FP·FN 픽셀 수 비교
- `/api/status`, `/api/models`, `/api/summary`, `/api/images`, `/api/images/<filename>/metrics`, `/api/image/<kind>/<filename>` 조회 API

`app.py`는 Flask 팩토리와 라우트, `config.py`는 서버 측 데이터셋 경로 기본값, `data_loader.py`는 평가 파일 검증과 이미지 경로 확인을 담당합니다. 추후 다른 데이터셋을 연결할 때 팩토리에 테스트 목록, 이미지·마스크 및 결과 경로와 데이터셋 메타데이터를 지정할 수 있습니다.

화면은 로컬 CSS와 JavaScript를 사용합니다. 오버레이 불투명도 변경과 이미지 확대에는 브라우저 JavaScript가 필요합니다.

## FCN 추가 실험

Flask를 실행한 뒤 [FCN 추가 실험](http://127.0.0.1:5000/threshold)을 엽니다. 공식 비교의 FCN은 기존 0.500 결과를 사용합니다. 추가 실험은 Validation에서 고른 임계값과 0.500을 Test에서 비교합니다. Validation 슬라이더는 탐색용이며 Test 결과를 변경하지 않습니다.

기본 경로는 `results/evaluation/fcn_threshold/threshold_experiment/`입니다. 같은 실행의 `summary.json`, `validation_thresholds.csv`, `validation_per_image.csv`, `test_comparison.csv`, `test_per_image.csv`를 둡니다. `overlays/`의 비교 PNG와 상위 폴더의 `fcn_metrics.json`은 각각 선택 사항입니다. 파일을 연결하거나 수정한 뒤에는 Flask를 재시작합니다. 누락이나 오류가 표시되면 다섯 필수 파일이 같은 실행에서 만들어졌는지, 고정 Validation/Test 목록 및 지표와 일치하는지 확인합니다.

팩토리 설정에서 `FCN_THRESHOLD_DIR`, `FCN_TRAINING_METRICS`, `VAL_SPLIT_FILE`, `VAL_EXPECTED_COUNT`, `TRAIN_EXPECTED_COUNT`를 바꿀 수 있습니다. API는 `GET /api/threshold`와 `GET /api/threshold/overlay/<filename>`입니다. 저장된 Test 파일명의 512×256 오버레이만 제공됩니다.

검증 기준은 집계 점수 절대 오차 `1e-6`, 픽셀 합계 정확 일치입니다. Dice 변화의 절댓값이 `1e-12` 이하이면 동일로 분류합니다. 임계값 선택은 Validation 평균 Dice 최댓값, 0.500과의 거리, 낮은 임계값 순입니다. 재현성 상태와 허용치는 실험 기록에서 확인하며, 이 검증만으로 체크포인트나 원본 데이터의 출처를 보증할 수 없습니다.

공식 FCN 평가가 없다면 예측이 준비된 상태에서 `python -m evaluation.evaluate --model fcn`을 실행할 수 있습니다. 공식 결과 디렉터리가 이미 있으면 해당 결과를 보존하세요.

## 테스트

```powershell
python -m pip install pytest
python -m pytest tests/ -v
```

대시보드 테스트는 합성 PNG와 공통 평가 모듈이 생성한 임시 결과로 동작합니다.
