# DepthSAM에 pseudo-scale과 RGB 보상 적용

검증 질문은 **동일한 DepthSAM에 같은 수의 파라미터를 추가했을 때, 서로 다른 격자에서 특징을 처리하면 같은 격자에서 처리하는 것보다 좋아지는가**이다. 이전 ConvNeXt에서 가장 높았던 셀 평균 보존 RGB 보상을 두 실험군에 공통으로 붙인다. [ConvNeXt 보상 실험](ZOOM-COMPENSATION.ko.md)

## 기준 모델과 비교

기준은 CVPR 2026 DepthSAM-L이다. 저자가 공개한 표에서 512×512 입력의 weighted F는 CAMO **0.906**, COD10K **0.867**, NC4K **0.909**다. CHAMELEON은 저자 테스트 코드와 우리 평가에는 포함되지만 해당 표에는 없다. 이 숫자는 저자 보고치다. 최근 BiRefNet-V2 등은 다른 데이터셋·지표에서 더 높은 점수를 보고한다. 여기서는 표준 RGB 입력으로 실행할 수 있고 전체 COD 가중치와 저자 예측 마스크를 함께 대조할 수 있는 강한 기준을 골랐다. [DepthSAM 공식 표](https://github.com/hjy0518/DepthSAM/blob/87138fd39b4ce214b88b1c0f588884014400c39f/Images/Table1.png) · [CVPR 논문](https://openaccess.thecvf.com/content/CVPR2026/html/Han_Beyond_Appearance_Camouflaged_Object_Detection_via_Geometric_Structure_CVPR_2026_paper.html) · [BiRefNet-V2 표 IV](https://arxiv.org/html/2611.11272v1)

| 평가 항목 | 특징 처리 격자 | RGB 보상 | 파라미터 합계 | 이번에 학습하는 파라미터 |
|---|---|---|---:|---:|
| `official` | 저자 모델 그대로 | 없음 | 362,836,570 | 0 |
| `same_grid` | 32×32, 32×32, 32×32 | 셀 평균 보존 | 362,854,446 | 17,876 |
| `pseudo_scale` | 32×32, 48×48, 16×16 | 셀 평균 보존 | 362,854,446 | 17,876 |

입력 이미지는 한 번 인코딩한다. 원래의 Depth Anything V2 ViT-L 특징 피라미드 중 가장 거친 `path4`(256채널, 32×32)에 학습 가능한 두 갈래를 더하고 나머지 세 특징은 기존 디코더로 전달한다. 두 갈래는 각각 256→16→256 채널의 점별 투영이며, 마지막 층을 0으로 초기화한다. `pseudo_scale`은 원본 RGB를 확대·축소하는 대신 각 특징 격자에서 투영하고 32×32로 되돌린다. 원래 특징에 두 잔차 합의 1/3을 더하는 것은 원본·확대·축소 잔차 분기 세 개의 평균과 같다. `same_grid`는 같은 연산과 초기 가중치를 사용하되 두 투영을 모두 원래 격자에서 수행한다.

각 실험군은 원래 디코더를 이용해 전체 마스크와 두 보조 분기를 하나씩 원본으로 대체한 마스크를 얻는다. 948개 파라미터의 보상기가 입력 RGB의 세부 변화, 전체 마스크, 두 분기의 기여 지도를 읽는다. 512×512 출력에서 `path4`의 stride에 맞춘 16×16 셀별 평균이 0이 되도록 보정한 뒤 로짓에 더한다. 새 분기 두 개에 16,928개, RGB 보상에 948개가 들어간다. 단일 변형의 추론 비용은 인코더 1회와 디코더 3회이며, 전체 평가에서는 동일 이미지의 고정 인코더 특징을 세 모델이 공유한다. 별도 깊이 이미지나 교사 가중치는 입력에 필요하지 않다. [구현](../deploy/depthsam_transfer.py) · [저자 추론 코드](https://github.com/hjy0518/DepthSAM/blob/87138fd39b4ce214b88b1c0f588884014400c39f/test.py)

## 학습과 판독

- 원래 DepthSAM의 파라미터·배치 정규화 상태를 고정한다. 두 실험군의 새 층은 동일하게 초기화하고 같은 배치·증강을 사용한다. 초기 보상 전·후 로짓을 저자 forward와 비교한다.
- seed 3407, CAMO 1,000장 + COD10K 3,040장, 20 epoch, 배치 1, Adam 0.001, 최종 마스크에 weighted BCE + IoU. 마지막 epoch에서 CAMO·CHAMELEON·COD10K·NC4K 6,473장을 평가한다.
- 저자 순서대로 원본 GT 크기로 로짓을 보간한 후 sigmoid와 이미지별 min-max 정규화를 적용하고 회색조 PNG 값으로 반올림한다. 모든 비교군에 동일한 PySODMetrics를 적용한다. 주 지표는 데이터셋에 동일 가중치를 준 wF다. S, MAE, GT 양쪽 3픽셀 이내의 경계 MAE와 알려진 COD10K 학습 중복 7장을 제외한 결과도 저장한다.
- `pseudo_scale_minus_same_grid`가 격자 크기를 바꾼 효과를 판별하는 주 비교다. `pseudo_scale_minus_official`은 전체 추가 구조의 효과다. `*_before_rgb`는 함께 학습한 동일 모델에서 RGB 보상 직전의 예측을 읽은 값이다. 효과의 일반화에는 추가 시드가 필요하다. [학습·평가 코드](../deploy/run_depthsam_transfer.py)

## 공개 가중치로 확인한 범위

공식 파일 1,452,043,895바이트의 SHA-256을 `201245b075f532ff4c42a569ae97ea4616837e4fb1227b478c294dd2baf1a045`로 계산했다. [자산 명세](../deploy/depthsam_assets.json)에 고정한 버전을 사용한다. 원래 모델과 어댑터의 0 초기화 직후 로짓을 RTX 5080에서 대조했다. CAMO `camourflage_00012`, CHAMELEON `animal-1`, COD10K `COD10K-CAM-1-Aquatic-1-BatFish-2`, NC4K `1002` 모두 현재 코드의 원본·초기 어댑터 로짓 차이가 0이었다. 초기 어댑터의 8비트 PNG와 저자가 배포한 각 PNG 사이의 최대 차이는 모두 1/255였다. [저자 공개 마스크](https://drive.google.com/file/d/1uS22ezSx04LWwPEjfgP6O9Vsjg7wSwK5/view)

같은 공식 가중치, 512×512, 배치 1로 합성 학습 예제에서 두 어댑터가 각각 업데이트되며 고정 모델에는 기울기가 쌓이지 않는 것을 확인했다. 두 어댑터 체크포인트 저장·복원 및 별도 CAMO 이미지 추론까지 점검했다. 이 검사에서는 새 구조의 벤치마크 성능을 추정하지 않았다.

## Windows에서 서버 실행

이전과 같은 연구 브랜치에서 다음을 실행한다. 런처는 서버의 기존 COD 데이터셋 및 가상환경을 사용한다. 첫 실행에는 공식 Git 저장소와 약 1.45 GB의 COD 체크포인트를 내려받아 `~/mithila/.cod-dysample5/depthsam-assets`에 저장한다. Git 커밋과 가중치 SHA-256을 검증하며 이후에는 이 사본을 재사용한다. 원본 가중치의 이용 조건은 저자 저장소와 기반 Depth Anything V2 ViT-L 배포 페이지에서 확인할 수 있다. [공식 모델](https://github.com/hjy0518/DepthSAM) · [기반 ViT-L 가중치](https://huggingface.co/depth-anything/Depth-Anything-V2-Large)

```powershell
Set-Location "$env:USERPROFILE\OneDrive\Desktop\shMin\INS_COD-dysample5"
git switch research/convnext-dysample-sk
git pull --ff-only origin research/convnext-dysample-sk
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned -Force
$deploy = '.\Experiments\shMin_2026-10-28\FSA-Pseudo-Scale-Study\deploy'
& "$deploy\start_depthsam_transfer.ps1"
```

진행 확인은 같은 창에서 다음을 실행한다.

```powershell
& "$deploy\start_depthsam_transfer.ps1" -StatusOnly
```

서버의 `~/mithila/.cod-dysample5/latest-depthsam-transfer`가 이번 실행 디렉터리를 가리킨다. `run.log`에 자산 준비와 학습 로그가 기록된다. 완료 시 `runner.exit`는 0이고 `results/summary.json`에 모델별 파라미터, 전체·중복 제외 점수 및 평균 차이가 담긴다. `results/heads.pth`와 `results/per_image_metrics.csv`에는 각각 두 어댑터의 가중치와 이미지별 평가가 저장된다.

Windows PowerShell에서 아래 수집 명령을 실행하면 학습과 6,473장 평가의 완료 여부를 확인하고, 결과와 두 어댑터 가중치를 로컬에 저장한 뒤 실행 커밋을 대상으로 GitHub 초안 릴리스에 올린다. 특정 실행을 선택하려면 시작할 때 표시된 서버 경로를 `-RunDir`로 전달한다.

```powershell
git pull --ff-only origin research/convnext-dysample-sk
& "$deploy\collect_zoom_branch_effects.ps1" -DepthSAM
```

## 직접 학습·추론

Linux에서 프로젝트의 `FSA-Pseudo-Scale-Study` 폴더로 이동한 뒤 기존 study 가상환경(Python 3.11 이상, PyTorch, torchvision, timm, einops, OpenCV, PySODMetrics)을 활성화한다. 아래의 학습 명령은 새로운 결과 폴더를 만든다. 다른 경로에 있는 동일 데이터셋은 `--data-root /path/to/COD-Data`로 지정할 수 있다. 이미지와 마스크는 원래 manifest의 해시로 검사한다. 중단된 학습은 같은 경로·설정에 `--resume`을 붙여 마지막으로 저장된 epoch 다음부터 이어간다.

```bash
assets="$HOME/mithila/.cod-dysample5/depthsam-assets"
manifest=results/priority8-full4040-fixed-20261101_200834/manifest.json
python deploy/prepare_depthsam_assets.py "$assets"
python deploy/run_depthsam_transfer.py --source "$assets/DepthSAM" --checkpoint "$assets/DepthSAM.pth" \
  --manifest "$manifest" --output "$PWD/depthsam-run" --device cuda:0
```

학습한 모델로 이미지 한 장의 마스크를 저장할 수 있다. 저자 모델만 실행하려면 `--mode official`을 쓰고 `--adapters`를 생략한다. `--reference`에 저자 예측 PNG를 주면 해당 격자에서 픽셀 차이도 출력한다.

```bash
python deploy/predict_depthsam_transfer.py --source "$assets/DepthSAM" --checkpoint "$assets/DepthSAM.pth" \
  --mode pseudo_scale --adapters "$PWD/depthsam-run/heads.pth" \
  --image input.jpg --output output-mask.png --device cuda:0
```
