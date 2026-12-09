"""Cache the official DepthSAM checkout and COD weights for a transfer run."""
import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile


def prepare(cache):
    assets = json.loads(Path(__file__).with_name("depthsam_assets.json").read_text())
    cache.mkdir(parents=True, exist_ok=True)
    with (cache / ".prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        source = cache / "DepthSAM"
        if not source.exists():
            with tempfile.TemporaryDirectory(dir=cache) as temp:
                checkout = Path(temp) / "source"
                subprocess.run(["git", "init", "-q", str(checkout)], check=True)
                subprocess.run(["git", "-C", str(checkout), "fetch", "-q", "--depth=1",
                                assets["source_url"], assets["source_revision"]], check=True)
                subprocess.run(["git", "-C", str(checkout), "checkout", "-q", "--detach", "FETCH_HEAD"], check=True)
                checkout.rename(source)
        revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
        if revision != assets["source_revision"]:
            raise ValueError(f"Unexpected official source revision in {source}")
        final = cache / "DepthSAM.pth"
        partial = final.with_suffix(".pth.part")
        candidate = final if final.is_file() else partial
        # aria2 can preallocate the full length of a partially received file.
        if not final.is_file() and (not partial.exists() or partial.stat().st_size < assets["checkpoint_bytes"]
                                    or Path(str(partial) + ".aria2").exists()):
            print(f"Downloading the official {assets['checkpoint_bytes']:,}-byte COD checkpoint to {partial}", flush=True)
            if shutil.which("aria2c"):
                command = ["aria2c", "--auto-file-renaming=false", "--continue=true",
                           "--file-allocation=none", "--split=8", "--max-connection-per-server=8",
                           "--dir", str(cache), "--out", partial.name, assets["checkpoint_url"]]
            else:
                command = ["curl", "--fail", "--location", "--retry", "4", "--continue-at", "-",
                           "--output", str(partial), assets["checkpoint_url"]]
            subprocess.run(command, check=True)
        with candidate.open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        if candidate.stat().st_size != assets["checkpoint_bytes"] or actual != assets["checkpoint_sha256"]:
            if candidate == partial:
                saved = partial.with_name(partial.name + "." + actual[:12])
                partial.replace(saved)
                print(f"Saved mismatching download at {saved}", flush=True)
            raise ValueError(f"Unexpected DepthSAM checkpoint size or SHA-256: {actual}")
        if candidate == partial:
            partial.replace(final)
        print(f"Verified DepthSAM {revision} and checkpoint {actual}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    prepare(parser.parse_args().cache.expanduser().resolve())
