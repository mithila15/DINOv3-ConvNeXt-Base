# DINOv3 ConvNeXt-Base transfer code for FSA pseudo-scale COD

This source bundle contains the FSA-Pseudo-Scale-Study project with the DINOv3 ConvNeXt-Base encoder adapter added, plus its required sibling `FSA-ZoomNeXt` source dependency.

Read `Experiments/shMin_2026-10-28/FSA-Pseudo-Scale-Study/DINOV3_TRANSFER.md` before running anything. The package is prepared for compatibility preflight only; it does not launch training and does not contain pretrained weights or datasets.

The adapter keeps our architecture: one encoder call, final-stage stride-32 feature, existing pseudo-scale generation, SK fusion, decoder and losses. It does not import LeanCOD's decoder.

## Git

From the root of the repository after copying these `Experiments/` paths into the existing private repository:

```bash
git status --short
git add Experiments/FSA-ZoomNeXt Experiments/shMin_2026-10-28/FSA-Pseudo-Scale-Study
git commit -m "Add DINOv3 ConvNeXt-Base encoder transfer adapter"
git push
```

Do not add datasets, model checkpoints, credentials, `.venv`, result folders, or local logs.
