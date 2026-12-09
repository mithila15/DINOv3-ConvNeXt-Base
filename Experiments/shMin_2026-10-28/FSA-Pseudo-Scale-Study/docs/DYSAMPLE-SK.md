# ConvNeXt single-seed main comparison

[한국어, including server commands](DYSAMPLE-SK.ko.md)

## DySample + mean branch ablation

In the Nov 20 results, `dysample__mean` had the highest four-dataset macro-average Sα of the five models (0.83783). The single-feature baseline scored 0.83713. Reuse those two completed runs as references. [Nov 20 results archive](https://github.com/sh-min/INS_COD/releases/tag/untagged-bc2299a08d0adae15dd7)

| New run | Three inputs to the arithmetic mean |
| --- | --- |
| `dysample_no_up__mean` | Original feature, original feature, aligned 0.5× average-pooled feature |
| `dysample_no_down__mean` | Original feature, aligned 2× DySample feature, original feature |

Each slot keeps a weight of 1/3. Removing upsampling also removes its learned offsets. Both jobs start independently from the same pretrained ConvNeXt backbone and use seed 3407, all 4,040 training pairs, the epoch-150 checkpoint, the same four tests and inference profiling. Compare each branch removal with the full model on each test dataset.

Run from the updated research checkout in Windows PowerShell.

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned -Force
& .\Experiments\shMin_2026-10-28\FSA-Pseudo-Scale-Study\deploy\start_dysample5.ps1 -BranchAblation
```

The launcher prints the log path in a fresh Ubuntu directory under `/home/master/mithila/INS_COD-dysample-ablation.*`. The two-job leaderboard is at `results/plans/dysample-ablation/leaderboard/leaderboard.html` within that directory.

Use the same Windows checkout to check both jobs and collect their results.

```powershell
$collect = '.\Experiments\shMin_2026-10-28\FSA-Pseudo-Scale-Study\deploy\collect-dysample-ablation.ps1'
& $collect -StatusOnly
```

When it reports `Ready: True`, run `& $collect`. The collector saves the SHA-256-verified archive under the desktop `shMin` folder and prints the URL of the GitHub draft release targeting training commit `0405581`.

## Fixed bilinear control for the upsampling branch

`bilinear_no_down__mean` upsamples the 12×12 feature `F` to 24×24 and aligns it back to 12×12 to produce `B`. Both operations use bilinear interpolation with `align_corners=False`. The decoder receives the mean of `[F, B, F]` as the fused feature for region gating. Compare with the completed `dysample_no_down__mean` to examine learned offsets and with `single` to examine mixing in the fixed resampled feature. [Upsampling-only results](https://github.com/sh-min/INS_COD/releases/tag/untagged-c1ae4f23412746ef5578)

Pull the research branch and run the following from its repository root in Windows PowerShell. The launcher transfers the revision and manifest to Ubuntu and starts one new seed-3407 training run from the same pretrained ConvNeXt weights. It uses the same 4,040 training images, epoch-150 checkpoint, four test datasets and inference profiling as the upsampling-only run.

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned -Force
& '.\Experiments\shMin_2026-10-28\FSA-Pseudo-Scale-Study\deploy\start_dysample5.ps1' -FixedBilinear
```

The printed plan has phase `dysample-bilinear` and one job. After `Started runner PID`, use the printed `tail -f` command on Ubuntu to follow that run.

After the run completes, collect its results from the same Windows checkout.

```powershell
git pull --ff-only origin research/convnext-dysample-sk
& '.\Experiments\shMin_2026-10-28\FSA-Pseudo-Scale-Study\deploy\collect-dysample-ablation.ps1' -FixedBilinear
```

The collector checks training, evaluation and profiling, saves the archive under the desktop `shMin` directory, verifies SHA-256 and prints the GitHub draft release URL targeting training commit `128512c`. Add `-DownloadOnly` to stop at the verified local copy.

## Two fixed upsampling branches

The 2× control averaged `[F, B2, F]` and scored 0.83807 macro Sα and 0.75301 macro weighted F at seed 3407. The new `bilinear_double_up__mean` averages `[F, B2, B4]`. Both branches start directly from the same 12×12 feature F. They expand to 24×24 and 48×48 respectively, then return to 12×12 using bilinear interpolation with `align_corners=False` throughout. The two round trips mix neighboring features in different proportions. B4 retains more of the original feature value after alignment. The comparison measures the effect of replacing the third identity slot with B4 at the same parameter count and under the same training protocol. [Completed 2× control](https://github.com/sh-min/INS_COD/releases/tag/untagged-07d4b52aec4833d2476b)

From the updated research checkout in Windows PowerShell, start the single new seed-3407 run, check its status, then collect the results when it reports `Ready: True`.

```powershell
& '.\Experiments\shMin_2026-10-28\FSA-Pseudo-Scale-Study\deploy\start_dysample5.ps1' -DoubleUp
$collect = '.\Experiments\shMin_2026-10-28\FSA-Pseudo-Scale-Study\deploy\collect-dysample-ablation.ps1'
& $collect -DoubleUp -StatusOnly
& $collect -DoubleUp
```

## Spatial fusion of the 2× and 4× views

`bilinear_double_up__asff_uniform` uses the same aligned `[F, B2, B4]` features. It learns three softmax weights per position on the 12×12 grid and shares them across channels. Zero-initializing the final 1×1 attention convolution and bias gives a uniform mean at the start of training. The weight predictor adds 2,547 parameters. The one-job phase uses seed 3407, the same 4,040 training pairs and the epoch-150 checkpoint.

Compare with the 2×+4× fixed mean to assess learned fusion (four-dataset macro Sα 0.83756, weighted F 0.75069). Compare with 2× alone to assess whether to keep the extra branch (0.83807 and 0.75301). [Fixed 2×+4× results](https://github.com/sh-min/INS_COD/releases/tag/untagged-81de67cd4f6963b11186) · [Fixed 2× results](https://github.com/sh-min/INS_COD/releases/tag/untagged-07d4b52aec4833d2476b)

From the updated research checkout in Windows PowerShell, run the following to upload and start `dysample-spatial-fusion`.

```powershell
$deploy = '.\Experiments\shMin_2026-10-28\FSA-Pseudo-Scale-Study\deploy'
& "$deploy\start_dysample5.ps1" -SpatialFusion
```

Use `& "$deploy\collect-dysample-ablation.ps1" -SpatialFusion -StatusOnly` to check progress. Once it reports `Ready: True`, use `& "$deploy\collect-dysample-ablation.ps1" -SpatialFusion` to download the verified archive and upload it to a GitHub draft release for the training revision.

## Original five models

From a Windows checkout of this branch, run the following in PowerShell at the repository root to upload the revision and start the five cases on the Ubuntu server. After the server verifies the archive and prepares the dataset paths, environment and weights, the command prints the runner PID and log path.

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned -Force
& .\Experiments\shMin_2026-10-28\FSA-Pseudo-Scale-Study\deploy\start_dysample5.ps1
```

The main experiment trains five models for 150 epochs each with seed 3407. The four controls are `single`, `dysample__mean`, `dysample__sk` and `native_conv__sk`. The fifth model, **`projection__sk`**, learns two branches at the original feature resolution and combines them with the original feature using SK.

In the Nov 10 ConvNeXt run, projection with mean fusion exceeded DySample with mean fusion on Sα and weighted F on all four datasets. Changing DySample from mean to SK raised both metrics on all four. COD10K weighted F was 0.686464 for projection+mean and 0.686471 for DySample+SK. This motivates measuring projection+SK directly. [Nov 10 results archive in the release](https://github.com/sh-min/INS_COD/releases/tag/untagged-5bfb26b01f302154274b)

Use a fresh checkout of `research/convnext-dysample-sk`, the existing full-4040
manifest and local ConvNeXt-Tiny weights. Set `PY`, `MANIFEST`, and optionally
`OUTPUT` (a new absolute directory), `DEVICE`, or a single integer `SEED`.

```bash
bash launch_convnext_dysample5.sh --prepare-only /absolute/convnext_tiny-983f1562.pth
```

Preparation writes a plan and scripts without training, evaluation or profiling.
Run the printed `plans/dysample5/run_all.sh` or omit `--prepare-only` to start all five immediately.
When the first four are already scheduled, use the new checkout and run only the added model with
`bash launch_convnext_dysample5.sh --only-new /absolute/convnext_tiny-983f1562.pth`.
This writes a separate `plans/projection-sk` plan with the same training, evaluation and profiling commands as the fifth job. The launcher accepts one seed and defaults to 3407.

Conditions: ConvNeXt-Tiny final stage, stride 32, RGB 384², 48 channels, batch 4,
150 epochs, lr 1e-4 and the existing GT losses. All five models train from the
same pretrained backbone using the same full-training manifest, with final-epoch
checkpoint selection. Old trained checkpoints are not reused. Compare uniform
fusion versus SK with DySample fixed, and compare generators with SK fixed.
DySample and native_conv differ in both generator structure and upsampling factor (2× and 1.5× respectively). The new projection+SK versus native_conv+SK pair uses identical convolution and SK parameter counts and initialization. Only native_conv resizes the features to 1.5× and 0.5× for convolution and aligns them back for fusion.

The plan pins SHA-256 hashes of the top-level Python entrypoints and the
`fsa_study` package. The runner checks them before execution and between stages,
including source identities in any existing run configurations. Changed,
added or removed sources stop the comparison. Restore the planned code or
create a fresh result directory; do not edit a plan's hashes to mix results.
This does not guarantee identical environments, GPU load, or bitwise determinism.

Verified completed stages can be skipped by rerunning `run_all.sh`. **Partial
epoch training resume is not supported.** Partial outputs are preserved and
rejected, not overwritten. Use a persistent session for long-running training;
start a new result directory if an interrupted partial run must be repeated.

The leaderboard reports all four datasets, 21 metrics, per-image CSVs, curves
and inference cost. Read per-dataset Sα first. Compare projection+SK to native_conv+SK for the resolution effect, and to DySample+SK for Sα, weighted F, MAE, boundary IoU, latency and peak memory on the same GPU at batch 1. Report the standard 2,026-image COD10K result alongside a sensitivity check on 2,019 images from the per-image CSV, excluding the seven training overlaps. The previous test results informed candidate selection, so interpret this as an exploratory comparison at seed 3407. When using the standalone job with earlier controls, check manifest and backbone hashes, training/model/evaluation sources and timing conditions across runs.
