# ESCNet에서 세 특징 격자의 효과

저자의 PVT-v2-B4 ESCNet 재학습 체크포인트에서 시작해, 마스크 디코더에 전달할 가장 깊은 특징 `x4`만 바꾼다. 공통 인코더, 채널 정렬층, 경계 분기는 평가 모드로 고정한다. 같은 배치에서 구한 공통 특징을 세 마스크 디코더에 전달하고 각 디코더를 독립적으로 미세조정한다. [공식 구현](https://github.com/suy9/ESCNet/tree/14d16160c23a36f29a8cf23cc193d058ddf9c810) · [COD 체크포인트](https://github.com/suy9/ESCNet/releases/tag/model)

| 조건 | 마스크 디코더가 받는 가장 깊은 특징 | 전체 파라미터 | 학습 파라미터 |
|---|---|---:|---:|
| `native` | 원본 `x4` | 68,640,556 | 4,767,955 |
| `same_grid` | 1×·1×·1× + SK | 68,693,453 | 4,820,852 |
| `pseudo_scale` | 1×·1.5×·0.5× + SK | 68,693,453 | 4,820,852 |

두 SK 조건은 같은 가중치로 초기화한다. 보조 분기에는 3×3 깊이별 합성곱과 1×1 투영을 적용한다. 격자 복원 후 채널별 SK로 결합하고, 학습 가능한 잔차 계수를 0에서 시작해 첫 예측을 공식 모델과 일치시킨다. 평가 시에는 미세조정 전 공식 체크포인트(`official`)도 한 번 측정한다.

학습은 시드 3407, 입력 416×416, 배치 4, CAMO·COD10K 학습 4,040장으로 20에폭 진행한다. 에폭 20의 모델을 CAMO·CHAMELEON·COD10K·NC4K 총 6,473장에서 평가한다. 공식 구현과 같이 마지막 마스크를 0.5에서 이진화한 뒤 정답 크기로 보간한다. 결과에는 이미지별 S·wF·MAE, 데이터셋별 지표, 데이터셋 동일 가중 평균, 학습 중복 7장을 뺀 결과가 들어간다. `pseudo_scale − native`는 전체 모듈의 변화, `pseudo_scale − same_grid`는 같은 용량과 융합에서 격자를 바꾼 변화다.

## Windows PowerShell에서 시작

```powershell
Set-Location 'C:\Users\User\OneDrive\Desktop\shMin\INS_COD-dysample5'
git switch research/convnext-dysample-sk
git pull --ff-only origin research/convnext-dysample-sk
$deploy = Join-Path (Get-Location) 'Experiments\shMin_2026-10-28\FSA-Pseudo-Scale-Study\deploy'
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned -Force
& "$deploy\start_escnet_transfer.ps1"
```

마지막 명령이 커밋된 소스를 전송하고 Ubuntu GPU 0에서 백그라운드 러너를 시작한다. 서버 로그에 공식 체크포인트 검증, 세 조건의 초기 출력 오차, 에폭별 학습 손실이 기록된다. 시작 후 PowerShell을 닫아도 서버 러너는 계속 진행된다.

```powershell
& "$deploy\start_escnet_transfer.ps1" -StatusOnly
```

중단된 실행을 같은 작업 폴더에서 재개하려면 `& "$deploy\start_escnet_transfer.ps1" -Resume`을 사용한다. 저장된 에폭과 평가 이미지부터 이어진다. 새 PowerShell 창에서는 위의 `Set-Location`, `$deploy`, 실행 정책 설정을 다시 적용한다.

서버 로그에 `No module named pip`가 기록됐다면 Windows에서 위 연구 브랜치를 `git pull --ff-only`한 뒤 `-Resume`을 실행한다. 갱신된 런처가 기존 실행 폴더를 찾아, 체크섬을 확인한 pip 휠로 ESCNet 전용 경로에 필요한 패키지를 설치한다. 학습이 시작되기 전에 멈췄던 실행은 1에폭부터 시작한다.

## 결과 받기

`Ready: True`가 표시되면 아래 명령으로 결과 압축을 로컬에 내려받고 체크섬을 확인한 뒤 GitHub 초안 릴리스에 올린다. 로컬 다운로드만 원하면 `-DownloadOnly`를 붙인다.

```powershell
& "$deploy\collect_zoom_branch_effects.ps1" -ESCNet
```
