"""Acquire and verify the pinned ESCNet release used by the mask-decoder transfer."""
import argparse
import fcntl
import hashlib
from pathlib import Path
import subprocess
import tempfile


SOURCE_URL = "https://github.com/suy9/ESCNet.git"
SOURCE_REVISION = "14d16160c23a36f29a8cf23cc193d058ddf9c810"
CHECKPOINT_URL = "https://github.com/suy9/ESCNet/releases/download/model/best-model-retrain"
CHECKPOINT_SHA256 = "4d2d57a61f51d70aad197270dfb68e58e739381d8122e380d7ad8659420bce1f"
CHECKPOINT_BYTES = 275112532
CHECKPOINT_NAME = "best-model-retrain.pth"


def verify_source(source):
    """Detect a changed revision or changed/extra importable model source."""
    source = Path(source).resolve(strict=True)
    git = ["git", "-C", str(source)]
    revision = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    changed = subprocess.check_output(
        [*git, "status", "--porcelain", "--untracked-files=all", "--", "models"], text=True
    )
    if revision != SOURCE_REVISION or changed:
        raise ValueError(f"ESCNet source at {source} does not match clean revision {SOURCE_REVISION}")


def verify_checkpoint(path):
    path = Path(path)
    if path.stat().st_size != CHECKPOINT_BYTES:
        raise ValueError(f"Wrong size for the official ESCNet checkpoint: {path}")
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != CHECKPOINT_SHA256:
        raise ValueError(f"Wrong SHA-256 for the official ESCNet checkpoint: {path}")


def prepare(cache):
    cache = Path(cache).expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    source, checkpoint = cache / "ESCNet", cache / CHECKPOINT_NAME
    with (cache / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not source.exists():
            with tempfile.TemporaryDirectory(dir=cache) as temp:
                checkout = Path(temp) / "ESCNet"
                subprocess.run(["git", "init", "-q", str(checkout)], check=True)
                git = ["git", "-C", str(checkout)]
                subprocess.run([*git, "fetch", "-q", "--depth=1", SOURCE_URL, SOURCE_REVISION], check=True)
                subprocess.run([*git, "checkout", "-q", "--detach", "FETCH_HEAD"], check=True)
                verify_source(checkout)
                checkout.rename(source)
        verify_source(source)
        try:
            verify_checkpoint(checkpoint)
        except (FileNotFoundError, ValueError):
            # Retain any previously downloaded file until its replacement is verified.
            with tempfile.TemporaryDirectory(dir=cache) as temp:
                download = Path(temp) / CHECKPOINT_NAME
                print(f"Downloading the {CHECKPOINT_BYTES:,}-byte ESCNet COD checkpoint", flush=True)
                subprocess.run(["curl", "--fail", "--location", "--retry", "4",
                                "--output", str(download), CHECKPOINT_URL], check=True)
                verify_checkpoint(download)
                download.replace(checkpoint)
    print(f"Verified ESCNet {SOURCE_REVISION} and checkpoint {CHECKPOINT_SHA256}", flush=True)
    return source, checkpoint


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    prepare(parser.parse_args().cache)
