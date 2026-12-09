import hashlib

import pytest

from deploy import resolve_zoom_teacher as resolver


def test_verified_historical_teacher_discovery(tmp_path, monkeypatch):
    references = [(name, hashlib.sha256(name.encode()).hexdigest()) for name in ("preferred", "earlier")]
    monkeypatch.setattr(resolver, "REFERENCES", references)
    def write(root, run, content):
        path = tmp_path / root / resolver.STUDY_RESULTS / run / resolver.CHECKPOINT
        path.parent.mkdir(parents=True)
        path.write_bytes(content)
        return path
    write("Datasets", "preferred", b"preferred")
    assert resolver.resolve_teacher(tmp_path) is None
    preferred = write("INS_COD-releases/scale-copy", "preferred", b"wrong")
    older = write("shMin", "earlier", b"earlier")
    assert resolver.resolve_teacher(tmp_path) == older
    preferred.write_bytes(b"preferred")
    assert resolver.resolve_teacher(tmp_path) == preferred
    assert resolver.resolve_teacher(tmp_path, older) == older
    preferred.write_bytes(b"wrong")
    with pytest.raises(ValueError, match="SHA-256"):
        resolver.resolve_teacher(tmp_path, preferred)
    with pytest.raises(ValueError, match="missing"):
        resolver.resolve_teacher(tmp_path, tmp_path / "gone.pth")
