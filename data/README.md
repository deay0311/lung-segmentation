# 로컬 데이터

최종 실험은 Montgomery CXR 138장으로 진행합니다. 기존 환자 단위 분할은 Train 96장, Validation 21장, Test 21장입니다. 전처리 영상과 마스크는 256×256입니다.

- `MontgomerySet/` — 원본 영상, 좌·우 폐 마스크, 임상 판독문
- `Montgomery_Validation/` — 병합 마스크와 기존 검증 기록
- `processed/{train,val,test}/` — 각 분할의 `images/` 및 `masks/`
- `splits/` — 고정 분할 목록과 `split_manifest.csv`
- `split_backup/` — 기존 분할 백업

고정 분할 목록 세 개와 매니페스트는 이미 Git에서 추적됩니다. 새 목록에 대한 ignore 규칙은 기존 추적과 이력을 바꾸지 않습니다. 사례 파일명 목록의 공유 명시 허가가 확보되지 않아 교수님 확인 전 목록의 신규 반영이나 추적 변경을 보류합니다. 의료영상, 임상 판독문과 로컬 검증 산출물은 업로드하지 않습니다.

NLM/NIH의 Montgomery Set은 공식 다운로드에서 받아 `MontgomerySet/CXR_png/`, `MontgomerySet/ManualMask/{leftMask,rightMask}/`, `MontgomerySet/ClinicalReadings/` 구조로 로컬에 배치합니다. NLM은 연구그룹·기관 외부 공유를 삼가고 결과물에 NLM/NIH와 지정 논문을 인용할 것을 요청합니다. [공식 다운로드 및 이용 조건](../REFERENCES.md)
