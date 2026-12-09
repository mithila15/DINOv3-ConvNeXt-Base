# ConvNeXt 단일 seed 메인 실험

[English](DYSAMPLE-SK.md)

**seed 3407 하나로 5개 조합을 각각 150 epoch 학습한다.** 다섯 번째 후보는 같은 해상도에서 만든 두 학습 분기와 원본 특징을 SK로 결합하는 `projection__sk`다.

| 순서 | 조합 | 비교 목적 |
| --- | --- | --- |
| 1 | `single` | pseudo 분기가 없는 baseline |
| 2 | `dysample__mean` | 학습형 sampling과 균등 결합 |
| 3 | `dysample__sk` | 같은 생성기에 SK 결합을 적용한 효과 |
| 4 | `native_conv__sk` | SK를 고정한 두 생성 방식 비교 |
| 5 | `projection__sk` | 4번과 같은 convolution·SK·파라미터 수로 분기 해상도 변경의 효과를 측정 |

ConvNeXt-Tiny 마지막 stage, output stride 32, 입력 384², 48채널, batch 4,
학습률 1e-4, GT 기반 기존 loss, 4,040장 전체 학습과 최종 epoch 선택을 유지한다.
다섯 모델은 같은 사전학습 가중치와 manifest를 사용한다. 2번과 3번은 같은 DySample 생성기에서 결합 방식만 바뀐다. 3번과 4번은 생성기 구조와 확대 비율(2×, 1.5×)이 함께 달라져 생성기 전체의 효과를 비교한다. 4번과 5번은 두 projection 분기와 SK의 파라미터 수·초깃값을 맞추고, 분기를 1.5×·0.5×에서 처리하는 경우와 원래 크기에서 처리하는 경우를 비교한다.

11월 10일 ConvNeXt 실험에서 `projection+mean`은 네 데이터셋 모두 `DySample+mean`보다 Sα와 가중 F가 높았다. DySample에서 mean을 SK로 바꿨을 때도 네 곳 모두 두 지표가 개선됐다. COD10K 가중 F는 `projection+mean` 0.686464, `DySample+SK` 0.686471이었다. **이 두 관측을 바탕으로 `projection+SK`의 성능과 비용을 직접 측정한다.** [11월 10일 원본 결과 ZIP이 있는 Release](https://github.com/sh-min/INS_COD/releases/tag/untagged-5bfb26b01f302154274b)

## DySample + mean 분기 ablation

11월 20일 결과에서 네 테스트셋 Sα의 단순 평균은 `dysample__mean`이 0.83783으로 다섯 모델 중 가장 높았고, `single`은 0.83713이었다. 이 두 결과를 비교 기준으로 재사용하고 아래 두 모델을 각각 같은 ConvNeXt 사전학습 가중치에서 시작한다. [11월 20일 결과 아카이브](https://github.com/sh-min/INS_COD/releases/tag/untagged-bc2299a08d0adae15dd7)

| 새로 학습할 모델 | 평균에 들어가는 특징 세 개 |
| --- | --- |
| `dysample_no_up__mean` | 원본, 원본, 0.5× 평균 풀링 후 원래 크기로 복원한 특징 |
| `dysample_no_down__mean` | 원본, 2× DySample 후 원래 크기로 복원한 특징, 원본 |

두 조건 모두 세 입력을 1/3씩 결합한다. 확대를 끄면 그 분기의 학습형 offset도 함께 빠진다. seed 3407, 학습 4,040장, 150번째 epoch 체크포인트, 네 테스트셋 평가와 profiling은 기존 메인 실험과 같다. 각 데이터셋에서 Full과 각 제거 조건의 Sα 차이를 비교한다.

Windows PowerShell에서 이 브랜치를 pull한 저장소 루트를 기준으로 실행한다.

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned -Force
& .\Experiments\shMin_2026-10-28\FSA-Pseudo-Scale-Study\deploy\start_dysample5.ps1 -BranchAblation
```

Ubuntu의 새 작업 폴더는 `/home/master/mithila/INS_COD-dysample-ablation.*`이고, 두 조건의 리더보드는 그 아래 `results/plans/dysample-ablation/leaderboard/leaderboard.html`이다. 실행 직후 출력되는 `tail -f` 명령으로 서버 로그를 확인한다.

같은 Windows 저장소 루트에서 두 조건의 완료 여부를 확인한 뒤 결과를 수집한다.

```powershell
$collect = '.\Experiments\shMin_2026-10-28\FSA-Pseudo-Scale-Study\deploy\collect-dysample-ablation.ps1'
& $collect -StatusOnly
```

`Ready: True`가 나오면 `& $collect`를 실행한다. SHA-256 검증을 마친 결과 아카이브는 Windows 바탕 화면의 `shMin` 폴더 아래에 저장되고, 실행 커밋 `0405581`에 연결된 GitHub 초안 릴리스 주소가 출력된다.

## 확대 분기의 고정 bilinear 대조군

`bilinear_no_down__mean`은 12×12 특징 `F`를 bilinear 보간으로 24×24까지 확대하고, 같은 방식으로 12×12에 정렬해 `B`를 만든다. 두 보간 모두 `align_corners=False`다. 평균 결합의 세 입력은 `[F, B, F]`다. 기존 확대 단독 모델 `dysample_no_down__mean`과 비교하면 샘플링 위치를 학습하는 효과를, `single`과 비교하면 고정 보간 특징을 섞는 효과를 살펴볼 수 있다. [기존 확대 단독 결과](https://github.com/sh-min/INS_COD/releases/tag/untagged-c1ae4f23412746ef5578)

기존 Windows checkout에서 아래 명령을 실행하면 코드와 manifest가 Ubuntu로 전송된다. GPU 0에서 새 조건 하나를 seed 3407로 처음부터 학습한다. 사전학습 가중치, 학습 4,040장, 150 epoch, 네 테스트셋 평가와 profiling은 기존 확대 단독 실험과 같다.

```powershell
Set-Location 'C:\Users\User\OneDrive\Desktop\shMin\INS_COD-dysample5'
git switch research/convnext-dysample-sk
git pull --ff-only origin research/convnext-dysample-sk
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned -Force
& '.\Experiments\shMin_2026-10-28\FSA-Pseudo-Scale-Study\deploy\start_dysample5.ps1' -FixedBilinear
```

실행 계획에 `phase`가 `dysample-bilinear`, `run_count`가 1로 표시된다. `Started runner PID` 아래에 나온 `tail -f` 명령을 Ubuntu 터미널에서 실행하면 학습 로그를 볼 수 있다.

실험이 끝나면 같은 Windows 저장소 루트에서 결과 수집기를 실행한다.

```powershell
git pull --ff-only origin research/convnext-dysample-sk
& '.\Experiments\shMin_2026-10-28\FSA-Pseudo-Scale-Study\deploy\collect-dysample-ablation.ps1' -FixedBilinear
```

수집기는 한 조건의 학습·평가·프로파일링 완료를 확인하고 결과를 바탕 화면의 `shMin` 아래로 내려받는다. SHA-256 검증 후 학습 커밋 `128512c`에 연결된 GitHub 초안 릴리스 URL을 출력한다. 로컬 다운로드까지만 하려면 `-DownloadOnly`를 추가한다.

## 2×와 4× 확대를 함께 쓰는 실험

기존 고정 bilinear 모델은 `[F, B2, F]`를 평균했고, seed 3407에서 네 데이터셋 평균 Sα 0.83807, 가중 F 0.75301을 기록했다. 이번 `bilinear_double_up__mean`은 마지막 원본 자리에 4× 확대 경로를 넣어 `[F, B2, B4]`를 1/3씩 평균한다. B2와 B4는 같은 12×12 특징 F에서 각각 24×24와 48×48로 직접 확대한 뒤 12×12로 정렬한 결과다. 네 보간 연산 모두 고정 bilinear와 `align_corners=False`를 사용한다. [2× 단독 실험 결과](https://github.com/sh-min/INS_COD/releases/tag/untagged-07d4b52aec4833d2476b)

두 경로 모두 같은 특징의 이웃 값을 서로 다른 비율로 섞는다. 원래 격자로 정렬하면 4× 경로가 2× 경로보다 원본 값을 더 많이 보존한다. 따라서 기존 조건과의 점수 차이는 **두 번째 고정 확대·정렬 경로를 추가한 효과**로 해석한다. 백본, 파라미터 수, 학습 데이터와 seed는 동일하다.

위와 같은 Windows checkout에서 브랜치를 pull한 뒤 아래 명령으로 새 조건 한 개를 시작한다. 실행 계획에 `dysample-double-up`과 seed 3407이 표시된다.

```powershell
& '.\Experiments\shMin_2026-10-28\FSA-Pseudo-Scale-Study\deploy\start_dysample5.ps1' -DoubleUp
```

같은 저장소 루트에서 완료를 확인하고, `Ready: True`가 나오면 마지막 줄을 실행해 결과를 내려받고 GitHub 초안 릴리스에 올린다.

```powershell
$collect = '.\Experiments\shMin_2026-10-28\FSA-Pseudo-Scale-Study\deploy\collect-dysample-ablation.ps1'
& $collect -DoubleUp -StatusOnly
& $collect -DoubleUp
```

## 2×·4× 특징의 위치별 결합

`bilinear_double_up__asff_uniform`은 같은 세 특징 `[F, B2, B4]`를 사용하고 12×12 격자의 각 위치에서 세 특징의 가중치를 학습한다. 가중치는 모든 채널에 공통으로 적용된다. ASFF 방식의 마지막 1×1 합성곱 가중치와 bias를 0으로 초기화해 학습 시작 시 모든 위치에서 1/3씩 평균한다. 가중치를 예측하는 모듈이 2,547개 파라미터를 추가한다.

새 조건 하나를 시드 3407, 학습 4,040장, 150에폭으로 학습한다. 위치별 결합의 효과는 2×+4× 고정 평균(Sα 0.83756, 가중 F 0.75069)과, 4× 경로를 유지할 실익은 2× 단독(Sα 0.83807, 가중 F 0.75301)과 비교한다. 점수는 네 데이터셋의 단순 평균이다. [2×+4× 고정 평균 결과](https://github.com/sh-min/INS_COD/releases/tag/untagged-81de67cd4f6963b11186) · [2× 단독 결과](https://github.com/sh-min/INS_COD/releases/tag/untagged-07d4b52aec4833d2476b)

Windows PowerShell에서 아래 명령을 실행한다. Ubuntu에서 `dysample-spatial-fusion` 계획과 `Started runner PID`가 출력된다.

```powershell
Set-Location 'C:\Users\User\OneDrive\Desktop\shMin\INS_COD-dysample5'
git switch research/convnext-dysample-sk
git pull --ff-only origin research/convnext-dysample-sk
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned -Force
$deploy = '.\Experiments\shMin_2026-10-28\FSA-Pseudo-Scale-Study\deploy'
& "$deploy\start_dysample5.ps1" -SpatialFusion
```

같은 PowerShell에서 `& "$deploy\collect-dysample-ablation.ps1" -SpatialFusion -StatusOnly`로 완료 여부를 확인한다. `Ready: True`가 나오면 `& "$deploy\collect-dysample-ablation.ps1" -SpatialFusion`으로 결과를 내려받고 해당 학습 커밋의 GitHub 초안 릴리스에 올린다.

## Windows에서 기존 5개 조합을 전송하고 실행

`research/convnext-dysample-sk`를 pull한 Windows checkout의 **루트**에서 실행한다.

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned -Force
& .\Experiments\shMin_2026-10-28\FSA-Pseudo-Scale-Study\deploy\start_dysample5.ps1
```

전송기는 커밋의 ZIP과 SHA-256 파일을 함께 보낸다. Ubuntu는 체크섬을 확인하고 새 폴더에 코드와 full-4040 manifest를 푼 뒤 이미지와 마스크의 경로를 검사한다. 기존 환경과 가중치를 확인하고 필요하면 서버에서 내려받는다. GPU 0에서 다섯 조합의 실행을 시작하면 PID와 `tail -f` 명령이 출력된다.

## 새 checkout과 실행

서버 Ubuntu에서 메인 실험 코드를 새 디렉터리에 받는다. 이미 4개 조합을 실행 중이어도 이 checkout에서 다섯 번째만 실행할 수 있다.

```bash
git clone --branch research/convnext-dysample-sk --single-branch \
  https://github.com/sh-min/INS_COD.git /home/master/mithila/INS_COD-dysample5
```

이후 같은 서버 터미널에서 아래를 실행하면 **실제 학습 → 평가 → profiling**이 시작된다.
`EXISTING`은 확인된 11/10 서버 checkout이다. 환경과 데이터·가중치가 다른 위치라면 해당 절대 경로를 바꾼다.

```bash
REL="Experiments/shMin_2026-10-28/FSA-Pseudo-Scale-Study"
STUDY="/home/master/mithila/INS_COD-dysample5/$REL"
EXISTING="/home/master/mithila/INS_COD-github-latest/$REL"
export PY="/home/master/mithila/INS_COD/.venv/fsa-study-clean/bin/python"
export MANIFEST="$EXISTING/results/priority8-full4040-fixed-20261101_200834/manifest.json"
WEIGHTS="$EXISTING/weights/convnext_tiny-983f1562.pth"
export SEED=3407
bash "$STUDY/launch_convnext_dysample5.sh" "$WEIGHTS"
```

기존 네 조합의 실행을 이미 시작했으면 **위 블록의 마지막 줄을 아래 한 줄로 교체**한다. 이 명령은 새 폴더에 같은 조건으로 `projection__sk` 한 번만 계획하고 실행한다.

```bash
bash "$STUDY/launch_convnext_dysample5.sh" --only-new "$WEIGHTS"
```

계획만 저장하려면 가중치 경로 앞에 `--prepare-only`를 추가한다. 화면에 출력된 `Result root` 아래의 `plans/dysample5/run_all.sh` 또는 `plans/projection-sk/run_all.sh`로 저장한 계획을 실행한다.
`DEVICE=cuda:1`, `OUTPUT=/absolute/new/results`를 명시할 수 있다.
launcher는 `SEED`를 정수 하나만 받는다. 기본값도 3407이다.

## 코드 일치와 중단 후 처리

계획에 실행용 Python 파일들의 SHA-256을 저장한다. runner는 최초 실행과 각 단계 전후에
파일 추가·삭제·수정 및 기존 run의 `config.json`에 기록된 코드 차이를 검사한다.
불일치가 있으면 다음 단계로 넘어가지 않는다. 실행 중 `git pull`이나 코드 수정을 하지 않는다.
이 검사는 실행 환경·GPU 상태의 동일성이나 bitwise 재현성을 보장하지 않는다.
계획의 해시를 수동으로 갱신해 기존 결과를 섞지 않는다. 다른 코드로 실험하려면 새 결과 폴더를 쓴다.

완료한 단계는 생성된 `run_all.sh`를 다시 실행할 때 기존 검증을 통과하면 건너뛴다.
**중간 epoch의 학습 재개는 지원하지 않는다.** 부분 결과는 덮어쓰지 않고 오류로 중단한다.
부분 학습이 남았다면 그 결과를 보존하고 새 출력 경로로 다시 시작한다.
장시간 실행에는 기존에 사용하는 지속 세션을 사용한다.

## 결과 해석

메인 리더보드는 `plans/dysample5/leaderboard/leaderboard.html`에 있다. 단독 실행 결과는 `plans/projection-sk/leaderboard/leaderboard.html`에 있다.
각 모델에 대해 CAMO 250, CHAMELEON 76, COD10K 2,026, NC4K 4,121장의 21개 지표,
이미지별 CSV, threshold curves, latency·메모리·연산량을 기록한다.
주 지표는 데이터셋별 Sα(↑)다. 새 후보와 `native_conv+SK`의 차이로 특징 해상도의 효과를 보고, `DySample+SK`와는 가중 F(↑)·MAE(↓)·경계 IoU(↑) 및 같은 GPU와 batch 1에서 측정한 지연·메모리까지 비교한다.
COD10K는 표준 2,026장 점수와 학습 중복 7장을 제외한 2,019장 점수를 구분한다. 후자는 이미지별 CSV에서 재집계한다.
같은 벤치마크의 이전 결과를 보고 후보를 골랐기 때문에 이번 결과는 seed 3407에 대한 탐색적 비교로 해석한다. 단독 실행과 기존 4개를 대조할 때는 manifest·초기 가중치 해시, 학습·모델·평가 코드와 측정 환경을 확인한다.
