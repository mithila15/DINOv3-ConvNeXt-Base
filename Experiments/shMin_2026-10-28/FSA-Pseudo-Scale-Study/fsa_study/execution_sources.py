"""Pin executable study sources for a comparison without importing the model."""
import hashlib
import json
from pathlib import Path

from .conditions import PINNED_PHASES


def source_hashes(directory):
    directory = Path(directory)
    paths = list(directory.glob("*.py")) + list((directory / "fsa_study").rglob("*.py"))
    return {p.relative_to(directory).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(paths)}


def verify_sources(plan, directory):
    expected = plan.get("execution_source_sha256")
    if expected is None and plan.get("phase") not in PINNED_PHASES:
        return  # Historical plans retain their existing behavior.
    if not isinstance(expected, dict) or not expected:
        raise ValueError(f"{plan.get('phase')} requires a nonempty execution_source_sha256 snapshot; create a new plan")
    actual = source_hashes(directory)
    changed = sorted(k for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k))
    if changed:
        raise ValueError("Study sources changed after planning: " + ", ".join(changed)
                         + ". Preserve existing results; restore the planned sources or use a new result directory.")
    for job in plan["jobs"]:
        config = Path(job["run"]) / "config.json"
        if config.exists():
            recorded = json.loads(config.read_text()).get("source_sha256", {})
            if not isinstance(recorded, dict) or any(recorded.get(k) != v for k, v in expected.items()):
                raise ValueError(f"Existing run was created with different or unrecorded study sources: {config}")
