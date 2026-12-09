"""Locate the archived ConvNeXt OS32 RGB-pyramid teacher for zoom distillation."""

import argparse
import hashlib
from pathlib import Path
import sys


STUDY_RESULTS = Path("Experiments/shMin_2026-10-28/FSA-Pseudo-Scale-Study/results")
CHECKPOINT = Path("runs/core/image_pyramid__mean__seed3407/best.pth")
# Both archive copies have identical evaluation metrics. The values below are the
# checkpoint_sha256 recorded by both test/metrics.json and profile.json in each run.
REFERENCES = (
    ("scale-mechanism-core-os32-seed3407-20261106_161432",
     "7f179f33cfcef34c3eec7d4736d4b06fb298fcd24a7cf8c4cc2678ce40c8c9e7"),
    ("scale-mechanism-core-os32-seed3407-20261105_105415",
     "7e4161cc5c753512f07a185fccbd462a4b55bafa6ce8a50ed8232707b5e2328f"),
)
CHECKOUTS = (
    "shMin", "INS_COD", "INS_COD-github-latest",
    "INS-COD-Pseudo-Scale-Mechanism-transfer", "ConvNeXt-COD-Experiments",
)


def checkpoint_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_teacher(base, checkpoint=None):
    if checkpoint is not None:
        path = checkpoint.expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"Teacher checkpoint file missing: {path}")
        if checkpoint_digest(path) not in {digest for _, digest in REFERENCES}:
            raise ValueError(f"Teacher checkpoint SHA-256 does not match the archived reference: {path}")
        return path

    roots = [base / name for name in CHECKOUTS]
    roots.extend(sorted((base / "INS_COD-releases").glob("scale-*")))
    for run, digest in REFERENCES:
        for root in roots:
            path = root / STUDY_RESULTS / run / CHECKPOINT
            try:
                if not path.is_file():
                    continue
                if checkpoint_digest(path) == digest:
                    return path.resolve()
                print(f"Skipping historical teacher with mismatched SHA-256: {path}", file=sys.stderr)
            except OSError as exc:
                print(f"Cannot read historical teacher: {exc}", file=sys.stderr)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True, help="Ubuntu experiment parent directory")
    parser.add_argument("--checkpoint", type=Path, help="Explicit copy of an archived teacher checkpoint")
    args = parser.parse_args()
    try:
        path = resolve_teacher(args.base, args.checkpoint)
    except (ValueError, OSError) as exc:
        parser.exit(1, f"{exc}\n")
    if path is not None:
        print(path)


if __name__ == "__main__":
    main()
