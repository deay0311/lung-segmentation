# U-Net

C 담당. PyTorch 기반 U-Net 모델과 추론 코드를 둡니다. 실제 baseline 및 improved 학습 스크립트는 로컬 팀 제출 자료에 있습니다. [입출력 규격](../../docs/data-contract.md)

현재 통합 코드는 제출된 체크포인트를 공식 전처리 데이터에서 재추론합니다. 저장소 루트에서 `python -m pip install -r requirements/deep-learning.txt`로 의존성을 설치합니다. 팀 제출본의 `best_unet.pth`와 `best_unet_improved.pth`를 로컬에 준비한 뒤 아래처럼 실행할 수 있습니다. 아래 PowerShell 예시는 현재 팀 제출본이 있는 Downloads를 사용합니다. 다른 승인된 로컬 폴더에 보관했다면 `$checkpointDir`를 실제 경로로 지정하세요. 저장된 결과를 시연할 때는 체크포인트를 읽지 않습니다.

```powershell
$checkpointDir = Join-Path $HOME 'Downloads'
python -m models.unet.run_inference --checkpoint (Join-Path $checkpointDir 'best_unet.pth') --split val --output-dir results/unet/recheck-baseline-val
python -m models.unet.run_inference --checkpoint (Join-Path $checkpointDir 'best_unet_improved.pth') --split val --output-dir results/unet/recheck-improved-val
```

Test 추론에는 `--split test`와 별도의 새 출력 경로를 사용합니다. 이후 [루트 평가 절차](../../README.md#12-성능-평가-및-결과-조회)에서 `--model unet`과 예측 경로를 지정합니다. 추론은 CPU에서 sigmoid 임계값 0.5를 사용합니다.

**제출 분할 목록 일치 확인 · 학습 당시 입력 직접 증빙 미확보.** 제출 `train.txt` 96장과 `val.txt` 21장은 공식 목록과 파일명 집합, 줄 순서, SHA-256까지 일치합니다. 공식 Test 21장을 포함한 분할 간 파일명 교집합은 0건입니다. 138개 영상의 판독문에서 확인 가능한 135개 환자 그룹 중 여러 분할에 걸친 그룹도 0건입니다. 집계와 한계는 [공통 평가 출처 요약](../../docs/evaluation-provenance.md)에 있습니다.

| 체크포인트 | Epoch | 당시 Validation Dice | 공식 Validation Dice | 공식 − 당시 |
| --- | ---: | ---: | ---: | ---: |
| `best_unet.pth` | 36 | 0.9718102330 | 0.9685946613 | −0.0032155718 |
| `best_unet_improved.pth` | 40 | 0.9731167186 | 0.9681946506 | −0.0049220680 |

당시 Dice는 체크포인트의 `best_dice`이며 반올림하면 학습 로그와 일치합니다. 공식 Validation과의 점수 차이 원인은 미확인입니다. 체크포인트에는 학습 목록이나 해시가 없고, 제출 ZIP에도 당시 목록이 포함되지 않았습니다.

baseline(epoch 36)은 현재 공통 평가의 공식 Validation 기준 대표입니다. 대표 선정과 공식 Test 비교의 학습 분할 독립성을 확정하려면 두 실행 각각에서 실제 사용한 Train·Validation 목록과 전처리 입력을 체크포인트에 연결하는 직접 증빙이 필요합니다.

## 방법과 출처

PyTorch로 Conv–BN–ReLU, 최대 풀링, 전치 합성곱과 skip 연결을 구성합니다. baseline 제출 학습 코드는 BCEWithLogits, improved는 BCEWithLogits와 soft Dice를 사용합니다. Ronneberger 등의 U-Net 논문은 방법론 참고문헌입니다. 담당자는 외부 구현 코드와 생성형 AI를 사용하지 않았다고 밝혔습니다. 이 진술은 독립 검증하지 않았습니다. PyTorch·NumPy·Pillow 사용은 별도로 기록했습니다. [AI 활용 고지](../../THIRD_PARTY_NOTICES.md#생성형-ai-활용-고지) [방법론 문헌](../../REFERENCES.md#방법론-참고문헌)
