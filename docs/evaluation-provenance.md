# Montgomery CXR 공통 평가 출처 요약

NLM/NIH Montgomery CXR 영상과 좌우 폐 마스크를 사용했습니다. 프로젝트의 고정 분할은 Train 96장, Validation 21장, Test 21장입니다. 영상과 마스크는 256×256으로 전처리했습니다. 공통 평가기는 영상별 폐 영역 Dice와 IoU를 계산하고 평균을 보고합니다. [데이터 이용 조건과 방법론](../REFERENCES.md)

## 공식 Test

| 모델 | 영상 수 | 평균 Dice | 평균 IoU |
| --- | ---: | ---: | ---: |
| Classical Improved V3 | 21 | 0.800017 | 0.669781 |
| U-Net baseline | 21 | 0.976696 | 0.954551 |
| FCN Augmentation (시드 42, epoch 44, 0.50) | 21 | 0.977850 | 0.956733 |

Validation 비교로 Classical Improved V3와 U-Net baseline을 선택했습니다. U-Net 제출 Train·Validation 목록은 고정 분할과 일치하며 분할 간 영상 교집합은 0건입니다. 학습 당시 실제로 읽은 입력과 제출 체크포인트를 연결하는 직접 증빙은 확보하지 못했습니다. Classical baseline의 Test는 미실행이며 V2 소스는 미확보입니다. FCN은 기존 Augmentation 시드 42의 최고 Validation 체크포인트(epoch 44)를 유지하며 공식 임계값은 0.50입니다.

## FCN 학습 설정의 별도 3시드 비교

Baseline·Augmentation·BCE+Dice의 시드 42·43·44 기록에서 공식 Test 21장 목록, 최고 Validation Dice와 epoch, 영상별 CSV와 JSON 집계를 대조했습니다. 증강 평균 Test Dice는 0.978043이며 공식 단일 실행과 구분합니다. 당시 분할 검증 기록은 Baseline 42 및 Augmentation 42에 있고, 나머지 7건의 당시 Train·Validation 입력 직접 증빙은 미확보입니다. 담당자에 따르면 폴더 유실로 Baseline 시드 42만 동일 조건으로 재학습했으며 43·44는 유지했습니다. 유실 전 기록은 미확보입니다. [설정별 전체 집계](../models/fcn/README.md)

## 별도 공통 CPU 벤치마크

공식 점수와 다른 실행에서 Intel Core Ultra 5 115U, CPU 스레드 1개, batch 1, 공식 Test 21장, 워밍업 제외 및 10회 반복 조건으로 측정했습니다. 메모리에 미리 읽은 X선부터 이진 마스크까지의 평균은 Classical 0.755, U-Net 1,007.937, FCN 673.326 ms/장입니다. 공식 마스크와의 비교에서 FCN은 총 39픽셀 차이가 있었고 원인은 미확인입니다.

## FCN CPU 임계값 추가 실험

별도 CPU 실행에서 Validation으로 0.55를 선택했습니다. 같은 실행의 Test에서 0.50은 Dice 0.977846 및 IoU 0.956725, 0.55는 Dice 0.977976 및 IoU 0.956967입니다. FP는 1,107픽셀 감소하고 FN은 1,072픽셀 증가했습니다. 재현 판정은 **PASS_WITH_WARNING**입니다. 최대 참조 편차는 약 0.000218로 엄격 허용치 0.0001을 초과하고 완화 허용치 0.0005 이내입니다. 편차 원인은 미확인입니다. 공식 Test 표에는 0.50 공식 집계가 유지됩니다.

Test 규모는 모델당 21장입니다. 수치는 이 분할의 폐 영역 분할 성능입니다. 통계적 유의성, 외부 데이터 일반화, 임상 효능은 검증하지 않았습니다.
