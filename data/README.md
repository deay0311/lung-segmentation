# 로컬 데이터 준비

Montgomery CXR 원본은 공식 배포처에서 직접 받을 수 있습니다. 데이터 이용 조건은 [참고문헌](../REFERENCES.md)에서 확인합니다. 학교 안내서는 데이터의 GitHub 업로드를 금지합니다.

- `data/MontgomerySet/`에 `CXR_png/`, `ManualMask/leftMask/`, `ManualMask/rightMask/`, `ClinicalReadings/`를 준비합니다.
- 기존 공식 목록을 사용할 권한이 확인된 환경에서 `data/splits/`에 train.txt, val.txt, test.txt, split_manifest.csv를 로컬 파일로 제공합니다. 새 분할을 공식 분할로 대체하지 않습니다.
- `data/private/patient_groups.json`에 확인된 환자 연결을 로컬에서 제공합니다. 형식은 확장자를 뺀 사례 이름의 배열을 모은 JSON 배열이며, 각 내부 배열은 같은 환자로 확인된 두 개 이상의 사례를 담습니다. 별첨의 제출 및 목록 공유 권한은 별도 확인 사항입니다.
- 독립 실험 복제본에서 `python prepare_dataset.py`로 전처리한 뒤 `python verify_final_dataset.py`로 규격, 원본 대응과 확인 가능한 그룹의 중복 여부를 검사합니다. 학습 시점의 실제 입력을 입증하는 데에는 당시 기록이 별도로 필요합니다.

준비된 산출물은 `data/processed/{train,val,test}/{images,masks}/`에 저장됩니다. 원본·목록·환자 관계·생성 산출물을 Git에 추가하지 않습니다.
