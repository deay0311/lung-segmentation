# 흉부 X선 폐 영역 분할

Montgomery CXR 흉부 X선에서 폐 영역을 분할하는 Classical, U-Net, FCN을 같은 입력과 평가 기준으로 비교한 컴퓨터비전 프로젝트입니다.

## 연구 흐름과 데이터

NLM Montgomery County CXR 영상과 좌우 폐 마스크를 대응시킨 뒤 합집합을 정답으로 만듭니다. 영상과 마스크를 종횡비 보존 및 중앙 패딩으로 256 × 256에 맞춥니다. 마스크는 최근접 보간과 이진화로 0/255를 유지합니다.

공식 분할은 Train 96, Validation 21, Test 21입니다. 초기 분할의 알려진 환자 중복을 수정했습니다. 최종 검증에서 확인된 135개 그룹 중 분할 간 중복은 0건입니다. 판독문으로 확인할 수 없는 관계는 검증 범위 밖입니다. 데이터는 사용 조건에 따라 로컬에서 준비합니다. [데이터 준비](data/README.md) · [공식 출처와 인용](REFERENCES.md)

## 모델과 선정 기준

| 모델 | 구현 및 선정 |
| --- | --- |
| Classical | CLAHE, Gaussian blur, 역 Otsu와 연결요소를 사용합니다. Baseline의 고정 사각형 ROI를 V3에서 입력 밝기 >5인 후보 영역으로 바꿨습니다. 타원 3 × 3 opening 및 7 × 7 closing에서 정방형 3 × 3 opening·closing으로 바꿨으며, 면적 범위 대신 중심 x 좌표 구간별 최대 요소를 선택합니다. 공통 Validation Dice 0.462501 → 0.757402. 개별 수정 효과는 미검증입니다. |
| U-Net | Baseline은 BCEWithLogitsLoss, Improved는 BCE+Dice입니다. Adam, 배치 1, 학습률 0.0001, 최대 50 Epoch 설정이며 실행별 최고 Validation 체크포인트는 36과 40 Epoch입니다. 공통 Validation에서 Baseline을 공식 대표로 선정했습니다. 과거 학습 입력 직접 증빙은 미확보입니다. |
| FCN | torchvision FCN-ResNet50 DEFAULT (COCO_WITH_VOC_LABELS_V1)를 사용했습니다. 공식 Augmentation 단일 실행은 seed 42, Adam, 배치 8, 학습률 0.0001, BCEWithLogitsLoss, 최대 50 Epoch이고 최고 Validation은 44 Epoch입니다. 공식 추론 임계값은 0.50입니다. |

각 학습 실행의 최고 Validation 체크포인트 선정과 공통 Validation의 후보 모델 비교는 별개입니다. 50 Epoch 상한의 최적성은 검증하지 않았습니다. Classical에는 Epoch가 적용되지 않습니다.

FCN은 Train에서 50% 확률로 영상과 정답을 −10°~+10° 범위에서 같은 각도로 회전합니다. 별도의 50% 확률로 영상 밝기와 대비를 각각 0.9~1.1 범위에서 조정합니다. 좌우 반전은 적용하지 않았습니다. 시드 42·43·44의 별도 반복 학습 평균 Test Dice는 Baseline 0.977140, Augmentation 0.978043, BCE+Dice 0.977505입니다.

## 공식 Test 및 별도 실험

Test 지표는 동일한 21장에서 영상별 Dice와 IoU를 계산한 뒤 평균합니다. 아래 CPU 시간은 별도 실행의 평균으로, 단일 스레드·배치 1에서 워밍업을 제외하고 21장 × 10회 측정했습니다.

| 공식 대표 | Dice | IoU | 별도 CPU ms/장 |
| --- | ---: | ---: | ---: |
| Classical Improved V3 | 0.800017 | 0.669781 | 0.755 |
| U-Net Baseline | 0.976696 | 0.954551 | 1007.937 |
| FCN Augmentation, 0.50 | 0.977850 | 0.956733 | 673.326 |

별도 CPU 임계값 실험은 Validation으로 0.55를 정한 뒤 Test에서 0.50과 비교했습니다. 선택 임계값의 Test Dice는 약 0.977976, FP는 1,107픽셀 감소하고 FN은 1,072픽셀 증가했습니다. 참조 최대 편차 약 0.000218로 **PASS_WITH_WARNING**을 유지합니다. 단일 데이터셋과 작은 Test 표본으로 일반화·임상 효과 또는 모델 간 통계적 유의성을 판단하지 않았습니다. [평가 근거](docs/evaluation-provenance.md)

## 설치와 재현

프로젝트 루트에서 실행합니다. 수업 연구 데이터와 승인된 체크포인트, 로컬 분할 목록은 별도로 준비합니다. 아래 실행 절차는 연구용 독립 작업 폴더를 전제로 합니다.

```powershell
python -m pip install -r requirements.txt -r requirements/dashboard.txt -r requirements/deep-learning.txt
python -m pip install pytest
python -m pytest tests -q
python -m dashboard.app
```

- [데이터 준비](data/README.md)의 로컬 입력을 제공한 뒤 `python prepare_dataset.py` 및 `python verify_final_dataset.py`를 실행할 수 있습니다.
- Classical은 `python -m models.classical.baseline --help` 및 `python -m models.classical.improved_v3 --help`를 사용합니다. 출력은 별도의 새 경로를 지정합니다.
- U-Net 학습 진입점은 `python -m models.unet.unet_train --run-dir <새_외부_경로>`, `python -m models.unet.unet_train_improved --run-dir <새_외부_경로>`입니다. 추론은 `python -m models.unet.run_inference --help`에서 로컬 체크포인트와 출력 경로를 지정합니다.
- FCN은 `python -m models.fcn.run_fcn --help`, 별도 임계값 실험은 `python -m models.fcn.evaluate_thresholds --help`를 사용합니다. 임계값 실험에는 승인된 로컬 체크포인트와 참조 평가 파일이 필요합니다.
- 공통 평가에는 `python -m evaluation.evaluate --help`를 사용합니다. Windows 공통 CPU 벤치마크는 `python benchmarks/benchmark_runtime.py --help`를 사용합니다. 벤치마크 실행에는 승인된 체크포인트와 정합성 확인용 로컬 증빙·공식 결과가 필요합니다. 이 통합 검증에서는 실제 처리시간을 다시 측정하지 않았습니다.

## Flask 대시보드

로컬 [대시보드](http://127.0.0.1:5000)는 저장된 원본, 정답, 예측과 평가를 읽어 표시합니다. `/threshold`는 별도 FCN 실험 결과를 조회합니다. 데이터와 결과를 연결하지 않은 환경에서는 빈 상태가 표시됩니다. 픽셀 분류 지도는 TP 초록, FP 빨강, FN 파랑, TN 검정입니다. 빨강은 과분할, 파랑은 누락을 나타냅니다. [데이터 연결과 API](dashboard/README.md)

## 담당 및 출처

윤대환은 데이터·평가·통합, 전수환은 Classical, 박성민은 U-Net, 김하늘은 FCN을 담당했습니다. 사용한 논문과 라이브러리, 팀원별 생성형 AI 활용 고지는 아래 문서에 있습니다. 프로젝트 및 제3자 자산의 일반 재배포 권한은 별도 확인이 필요합니다. [참고문헌](REFERENCES.md) · [제3자 및 AI 고지](THIRD_PARTY_NOTICES.md)
