from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import pytest
from scripts import prepare


@pytest.fixture
def model_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    target = tmp_path / "artifacts" / prepare.MODEL
    monkeypatch.setattr(prepare, "ROOT", tmp_path)
    monkeypatch.setattr(prepare, "DEST", target)
    return target


def test_rejects_damaged_archive(tmp_path: Path, model_dir: Path) -> None:
    archive = tmp_path / "broken.zip"
    archive.write_bytes(b"broken")
    with pytest.raises(SystemExit, match="Incorrect SHA256"):
        prepare.prepare_model(archive)
    assert not model_dir.exists()


def test_detects_lfs_pointer(tmp_path: Path, model_dir: Path) -> None:
    archive = tmp_path / f"{prepare.MODEL}.zip"
    archive.write_bytes(b"version https://git-lfs.github.com/spec/v1\n")
    with pytest.raises(SystemExit, match="git lfs pull"):
        prepare.prepare_model(None)
    assert not model_dir.exists()


def test_local_export_is_reused(
    tmp_path: Path, model_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = tmp_path / f"{prepare.MODEL}.zip"
    with ZipFile(archive, "w") as export:
        for name in prepare.FILES:
            export.writestr(f"{prepare.MODEL}/{name}", b"test")
    monkeypatch.setattr(prepare, "SHA256", sha256(archive.read_bytes()).hexdigest())

    prepare.prepare_model(None)
    assert {file.name for file in model_dir.iterdir()} == set(prepare.FILES)
    (model_dir / "config.json").write_bytes(b"existing")
    prepare.prepare_model(archive)
    assert (model_dir / "config.json").read_bytes() == b"existing"
