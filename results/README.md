# 로컬 실험 결과

방법별 예측, 평가 지표, 오류 지도 및 체크포인트를 여기에 로컬로 저장합니다. 대표 Test 결과는 `<model>/predictions/`와 `evaluation/<model>/`, Classical·U-Net 후보 결과는 `integration/official-20261203/`, FCN 임계값 추가 실험은 `evaluation/fcn_threshold/threshold_experiment/`에 있습니다.

`integration/` 아래 JSON·CSV는 기본 Git 제외 대상이 아니므로 추가 전에 내용과 추적 상태를 확인합니다. 원본 및 생성 의료영상과 체크포인트는 저장소에 올리지 않습니다. [루트 README](../README.md)

공식 Test 집계는 모델당 21장 기준입니다. Classical Improved V3 **0.800017 / 0.669781**, U-Net Baseline **0.976696 / 0.954551**, FCN Augmentation 시드 42·epoch 44·0.50 **0.977850 / 0.956733**(Dice / IoU)입니다. 공통 CPU 평균은 별도의 실행에서 각각 0.755, 1,007.937, 673.326 ms/장으로 측정했습니다.

FCN의 증강 3시드 평균 **0.978043 / 0.957103**과 별도 CPU 0.55 **0.977976 / 0.956967**(PASS_WITH_WARNING)은 별도 기록입니다. 반복 실험 원시 ZIP과 사례별 CSV, 체크포인트 및 의료영상이 포함된 시연·발표 자료는 로컬에서만 관리합니다. [대표 선정과 출처](../docs/evaluation-provenance.md) · [FCN 반복 검산](../models/fcn/README.md)
