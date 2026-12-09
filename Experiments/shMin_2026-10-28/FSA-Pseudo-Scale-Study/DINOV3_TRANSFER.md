# DINOv3 ConvNeXt-Base encoder transfer (our FSA pseudo-scale architecture)

## Scope

This branch adds **only the DINOv3 ConvNeXt-Base encoder** to the existing study. It does not import LeanCOD's decoder or training recipe. Our single-image encoder call, final-stage feature selection, pseudo-scale generator, SK fusion, decoder, losses, dataset manifest and evaluation code remain the study implementation.

- Backbone ID: `convnext_base.dinov3_lvd1689m` (timm)
- Encoder output: final hierarchical stage, 1024 channels, stride 32
- Study setting: `feature_mode=last`, `output_stride=32`, input 384, decoder width 48
- Parameters: DINOv3 ConvNeXt-Base is approximately 88M; full detector size must be measured by the preflight script, not assumed.
- `multistage` is supported as an adapter option for diagnostics, but the planned controlled transfer uses `last`.

The DINOv3 model family and ConvNeXt-Base checkpoint are documented by [Meta's official DINOv3 repository](https://github.com/facebookresearch/dinov3) and the [timm model card](https://huggingface.co/timm/convnext_base.dinov3_lvd1689m). DINOv3 weights have their own license/access terms; obtain access and review those terms before downloading or redistributing weights. Do not commit the checkpoint to Git.

## Files changed

- `fsa_study/backbones.py`: timm feature adapter, stage metadata and strict local checkpoint loader (`.pth`/`.pt` or `.safetensors`).
- `fsa_study/model.py`: adapter construction and frozen-stem policy.
- `fsa_study/conditions.py`: stride constraint.
- `run_study.py`: CLI backbone choice.
- `preflight_dinov3.py`: shape/forward/parameter preflight; no optimizer or training.

## Server setup

Run from the existing FSA-Pseudo-Scale-Study directory on the server. Use the same Python environment as the ESCNet transfer project.

```bash
cd /home/master/mithila/INS_COD/Experiments/shMin_2026-10-28/FSA-Pseudo-Scale-Study
PY=/home/master/mithila/INS_COD/.venv/fsa-study-clean/bin/python
"$PY" -m pip show timm safetensors
```

If `safetensors` is missing, install it in that venv (no sudo):

```bash
"$PY" -m pip install 'safetensors>=0.4.5'
```

Place the locally authorized DINOv3 ConvNeXt-Base checkpoint outside the Git repository, for example under `/home/master/mithila/pretrained/`. If using a Hugging Face `.safetensors` export, confirm it is the `timm/convnext_base.dinov3_lvd1689m` checkpoint, not a classifier or a different ConvNeXt variant.

## Safe preflight (no training)

First run CPU-only, random-init architecture check:

```bash
"$PY" preflight_dinov3.py --device cpu --input-size 384 --batch-size 1
```

Then, after the local checkpoint is in place, test strict loading (still no training):

```bash
"$PY" preflight_dinov3.py --device cpu --checkpoint /home/master/mithila/pretrained/dinov3_convnext_base.safetensors --input-size 384 --batch-size 1
```

Only after both checks pass and GPU memory is confirmed available, repeat the preflight on `--device cuda`. Do not start training from this document.

## Planned experiment (not launched by this package)

Keep the comparison protocol identical to the existing experiment: same manifest/splits, seed, image size, epochs, optimizer, loss weights, batch size, validation/checkpoint rule, and evaluation scripts. Use at least a no-pseudo baseline and the selected pseudo-scale + SK condition; include the matched same-grid control if the goal is to attribute gains specifically to pseudo-scale geometry. Record the pretrained checkpoint filename, SHA256, license source, timm version and preprocessing.

Example CLI options to adapt into the existing plan after preflight (not a complete launch command):

```text
--backbone dinov3_convnext_base --feature-mode last --output-stride 32
--backbone-weights /home/master/mithila/pretrained/dinov3_convnext_base.safetensors
```

Do not compare a frozen encoder run with a fully fine-tuned encoder run without labeling the protocols separately. The existing code's stem-freeze policy is retained; document the actual trainable parameter count and freeze policy in results.
