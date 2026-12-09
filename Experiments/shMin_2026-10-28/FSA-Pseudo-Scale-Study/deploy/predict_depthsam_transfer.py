"""Predict a native-size COD mask with the official DepthSAM or a trained transfer adapter."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

STUDY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(STUDY))
from deploy.depthsam_transfer import ASSETS, MODES, DepthSAMTransfer, load_depthsam
from deploy.run_depthsam_transfer import SIZE, mask_at_gt


@torch.inference_mode()
def predict(args):
    with Image.open(args.image) as file:
        image = file.convert("RGB")
    grid = image.resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    rgb = torch.from_numpy(np.array(grid)).permute(2, 0, 1).unsqueeze(0).to(args.device, torch.float32) / 255
    host = load_depthsam(args.source, args.checkpoint, args.device).eval()
    if args.mode == "official":
        logits = host.official(rgb)
    else:
        saved = torch.load(args.adapters, map_location="cpu", weights_only=True)
        cfg = saved["config"]
        assets = json.loads(ASSETS.read_text())
        if (cfg["checkpoint_sha256"] != assets["checkpoint_sha256"] or
                cfg["official_revision"] != assets["source_revision"] or args.mode not in cfg["arms"]):
            raise ValueError("Adapter training record does not match this DepthSAM checkpoint and mode")
        model = DepthSAMTransfer(host, args.mode).to(args.device).eval()
        model.load_adapter_state_dict(saved["adapters"][args.mode])
        logits = model(rgb)["logits"]
    # Supply a reference PNG to reproduce the original GT grid even on the two
    # CHAMELEON examples whose source and annotation dimensions differ.
    reference = None
    if args.reference is not None:
        with Image.open(args.reference) as file:
            reference = np.asarray(file.convert("L"))
    shape = reference.shape if reference is not None else (image.height, image.width)
    prediction = mask_at_gt(logits, shape)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as handle:
        Image.fromarray(prediction).save(handle, format="PNG")
    report = {"mode": args.mode, "output": str(args.output), "height": shape[0], "width": shape[1]}
    if reference is not None:
        error = np.abs(prediction.astype(np.int16) - reference)
        report.update(mean_abs_byte_error=float(error.mean()), max_abs_byte_error=int(error.max()),
                      differing_pixels=int(np.count_nonzero(error)))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New grayscale PNG")
    parser.add_argument("--mode", choices=("official", *MODES), default="official")
    parser.add_argument("--adapters", type=Path, help="heads.pth from this paired experiment")
    parser.add_argument("--reference", type=Path, help="Optional published prediction PNG for comparison")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if (args.mode == "official") != (args.adapters is None):
        parser.error("Supply --adapters for the trained same_grid and pseudo_scale modes only")
    print(json.dumps(predict(args)))


if __name__ == "__main__":
    main()
