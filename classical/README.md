# 고전 영상처리

B 담당. CLAHE, Otsu 임계값, 연결 요소 분석과 후처리를 구현합니다. [입출력 규격](../docs/data-contract.md)

저장소 루트에서 `python -m pip install -r requirements/classical.txt`로 의존성을 설치합니다. 공식 전처리 데이터가 준비된 상태에서 새 출력 경로를 지정해 후보 예측을 생성할 수 있습니다.

```powershell
python -m models.classical.baseline --split val --output-dir results/classical/recheck-baseline-val
python -m models.classical.improved_v3 --split val --output-dir results/classical/recheck-v3-val
python -m models.classical.improved_v3 --split test --output-dir results/classical/recheck-v3-test
```

이후 [루트 평가 절차](../README.md#12-성능-평가-및-결과-조회)에서 각 예측 폴더를 `--pred-dir`로 지정합니다. 공식 Validation으로 고른 대표는 Improved V3입니다. baseline Test는 미실행이며 V2는 소스를 확보하지 못했습니다.

## 방법과 출처

Baseline과 Improved V3는 OpenCV의 CLAHE, Gaussian blur, 역 Otsu, 형태학 연산과 연결 요소 분석을 사용합니다. V3는 전경을 제한하고 좌우 후보에서 각각 최대 연결 요소를 선택합니다. 통합 시 팀 제출본의 알고리즘을 유지하고 영상 입출력과 검증을 공통 유틸리티에 연결했습니다. Otsu와 CLAHE 원전은 방법론 참고문헌입니다. 담당자는 ChatGPT를 영상처리·두 구현의 코드 지원과 Validation 결과 해석에 사용했다고 밝혔습니다. 논문 직접 참고 및 외부 구현 재사용은 미확인입니다. [AI 활용 고지](../THIRD_PARTY_NOTICES.md#생성형-ai-활용-고지) [방법론 문헌](../REFERENCES.md#방법론-참고문헌) · [공식 평가](../docs/evaluation-provenance.md)
