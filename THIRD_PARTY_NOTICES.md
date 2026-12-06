# 제3자 고지 및 생성형 AI 활용

아래 버전은 로컬 감사 환경의 설치 메타데이터에 근거합니다. requirements는 버전을 고정하지 않습니다. 실제 과거 학습 버전은 확인 대기입니다.

| 패키지 | 관측 버전 | 라이선스와 근거 |
| --- | --- | --- |
| NumPy | 2.5.2 | BSD-3-Clause 및 구성요소별 고지. [공식 LICENSE](https://github.com/numpy/numpy/blob/main/LICENSE.txt) |
| opencv-python-headless | 5.1.0.95 | 패키징 MIT, OpenCV 본체 Apache-2.0 계열, 번들 고지 별도. 정확한 온라인 릴리스 고지는 미확인입니다. [패키징](https://github.com/opencv/opencv-python/blob/5.x/LICENSE.txt) · [번들 고지](https://github.com/opencv/opencv-python/blob/5.x/LICENSE-3RD-PARTY.txt) · [OpenCV](https://github.com/opencv/opencv/blob/4.x/LICENSE) |
| Flask | 3.1.3 | BSD-3-Clause. [LICENSE](https://github.com/pallets/flask/blob/3.1.3/LICENSE.txt) |
| Jinja2 | 3.1.6 | Flask 템플릿 의존성, BSD-3-Clause. [공식 LICENSE](https://github.com/pallets/jinja/blob/main/LICENSE.txt) |
| Werkzeug | 3.1.9 | Flask 웹 유틸리티 의존성, BSD-3-Clause. [공식 LICENSE](https://github.com/pallets/werkzeug/blob/main/LICENSE.txt) |
| torch | 2.10.0 | BSD-3-Clause 계열 및 제3자 고지. [LICENSE](https://github.com/pytorch/pytorch/blob/v2.10.0/LICENSE) · [NOTICE](https://github.com/pytorch/pytorch/blob/v2.10.0/NOTICE) |
| torchvision | 0.25.0 | 소스 BSD-3-Clause. [LICENSE](https://github.com/pytorch/vision/blob/v0.25.0/LICENSE) |
| Pillow | 12.3.0 | Pillow/PIL 동봉 문구(MIT-CMU/HPND 계열). 학습 코드가 직접 import합니다. [공식 LICENSE](https://github.com/python-pillow/Pillow/blob/main/LICENSE) |
| pytest | 9.2.0 | 테스트용. 설치본 MIT, 정확한 온라인 릴리스 고지는 미확인입니다. [공식 LICENSE](https://github.com/pytest-dev/pytest/blob/main/LICENSE) |

패키지는 import 방식으로 사용됩니다. 검토 범위에서 패키지 소스나 wheel이 포함된 근거는 발견되지 않았습니다. 배포본에 외부 소스·수정본·바이너리를 포함할 경우 해당 버전의 LICENSE, NOTICE, 저작권 및 번들 구성요소 조건을 확인합니다.

- **FCN 가중치.** torchvision DEFAULT의 실제 과거 upstream 파일 SHA-256와 제출 체크포인트 재배포 조건은 미확인입니다. 가중치 권리는 코드 라이선스와 별도로 확인합니다. [FCN 모델 문서](models/fcn/README.md)
- **외부 코드·UI 자산.** Classical의 직접 외부 구현 재사용과 대시보드 CSS·JS·SVG 등 UI 자산의 최초 출처는 미확인입니다. 외부 사용이 확인되면 파일·구간, 원본 URL, 고정 버전, 수정 범위와 필요한 고지를 추가합니다. 프로젝트 전체 라이선스는 기여 및 권리 확인 대기입니다.
- **데이터.** [Montgomery CXR 이용 조건과 인용](REFERENCES.md)

## 생성형 AI 활용 고지

| 담당 | 고지 및 기록 |
| --- | --- |
| 전처리·검증·공통 평가·통합 | ChatGPT를 과제·출처·이용 조건 확인과 팀 요청 정리에 사용했습니다. Codex를 구현 지원, 검증·평가와 CPU 벤치마크, 시각화, 영상 편집 및 문서화에 사용했습니다. |
| Classical | 담당자 고지에 따르면 ChatGPT를 CLAHE·Otsu·연결 요소 및 Baseline·Improved V3 구현 지원, Validation 결과 비교·해석에 사용했습니다. 직접 외부 구현 재사용은 미확인입니다. |
| U-Net | 담당자는 외부 구현 코드 및 생성형 AI를 사용하지 않았다고 밝혔습니다. 독립 검증은 하지 않았습니다. PyTorch·NumPy·Pillow 사용과 방법론 논문은 별도 출처입니다. |
| FCN | 담당자 고지에 따르면 Gemini는 `run_fcn.py` 초안, Claude는 코드 검토, 분할 검증, 결과 덮어쓰기 방지 관련 개선 및 `demo_inference.py` 작성 보조에 사용했습니다. 실행 결과와 팀 문서로 제안을 확인한 뒤 반영했다고 밝혔습니다. |

AI 활용 범위는 담당자 고지와 통합 작업 기록에 근거합니다. 코드의 API 호출과 실제 결과는 저장 코드 및 평가 기록으로 확인했습니다. 라이브러리 라이선스, 직접 차용 여부, 가중치와 데이터의 재배포 권한은 별개입니다.
