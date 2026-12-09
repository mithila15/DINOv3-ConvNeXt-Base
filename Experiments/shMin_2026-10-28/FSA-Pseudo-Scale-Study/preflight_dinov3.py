#!/usr/bin/env python3
"""Offline architecture/feature-shape preflight; performs no training."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import torch
from fsa_study.model import StudyModel

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", help="Local DINOv3 ConvNeXt-Base .pth/.pt/.safetensors; omit for random-init shape test")
    p.add_argument("--device", default="cpu", help="Use cpu first; select cuda only when GPU is available")
    p.add_argument("--input-size", type=int, default=384)
    p.add_argument("--batch-size", type=int, default=1)
    a = p.parse_args()
    if a.input_size < 64 or a.batch_size < 1:
        p.error("input-size must be >=64 and batch-size >=1")
    model = StudyModel(generator="dysample", utilizer="sk", channels=48, seed=3407,
                       backbone_weights=a.checkpoint, backbone="dinov3_convnext_base",
                       feature_mode="last", output_stride=32).to(a.device).eval()
    x = torch.zeros(a.batch_size, 3, a.input_size, a.input_size, device=a.device)
    with torch.inference_mode():
        raw = model.encoder(model.normalizer(x))
        result = model(x, return_features=True)
    report = {
        "backbone": model.backbone_name, "feature_mode": model.feature_mode,
        "input_shape": list(x.shape), "raw_feature_shapes": {k: list(v.shape) for k, v in raw.items()},
        "projected_bank_shapes": [[list(t.shape) for t in bank] for bank in result["feature_banks"]],
        "logits_shape": list(result["logits"].shape),
        "parameters_total": sum(v.numel() for v in model.parameters()),
        "parameters_trainable": sum(v.numel() for v in model.parameters() if v.requires_grad),
        "device": a.device, "checkpoint": str(Path(a.checkpoint).resolve()) if a.checkpoint else None,
        "training_started": False,
    }
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
