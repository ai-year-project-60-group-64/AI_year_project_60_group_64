"""Prepare the BERT export and local secrets. Python 3.11+, no pip dependencies."""

import argparse
import hashlib
import secrets
import shutil
import tempfile
import urllib.error
import urllib.request
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
MODEL = "bert_mental_health_model"
DEST = ROOT / "artifacts" / MODEL
URL = (
    "https://github.com/ai-year-project-60-group-64/AI_year_project_60_group_64"
    f"/releases/download/v1.0.0/{MODEL}.zip"
)
SHA256 = "8d70ca173e54791f77b9555fc611cf93a84362a7f1d269c8bf8297651d4081dd"
FILES = (
    "config.json",
    "label_map.json",
    "model.safetensors",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "training_config.json",
    "vocab.txt",
)


def prepare_model(archive: Path | None) -> None:
    if DEST.exists():
        if not all((DEST / name).is_file() for name in FILES):
            raise SystemExit(f"Incomplete export at {DEST}. Move it aside before retrying.")
        print("Using existing model directory. No files replaced.")
        return
    local_zip = ROOT / f"{MODEL}.zip"
    if archive is None and local_zip.is_file():
        archive = local_zip
    DEST.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=DEST.parent) as temp:
        if archive is None:
            archive = Path(temp) / "model.zip"
            print("Downloading v1.0.0 from GitHub Releases...")
            try:
                with urllib.request.urlopen(URL, timeout=90) as response, archive.open("wb") as out:
                    shutil.copyfileobj(response, out)
            except urllib.error.URLError as error:
                raise SystemExit(
                    f"Download failed ({error}). Run python scripts/prepare.py PATH_TO_ZIP"
                ) from error
        if not archive.is_file():
            raise SystemExit(f"Archive not found: {archive}")
        with archive.open("rb") as source:
            if source.readline(128).strip() == b"version https://git-lfs.github.com/spec/v1":
                raise SystemExit("Found a Git LFS pointer. Run git lfs pull to download the model.")
            source.seek(0)
            if hashlib.file_digest(source, "sha256").hexdigest() != SHA256:
                raise SystemExit("Incorrect SHA256. Use the original, unmodified model ZIP.")
        with ZipFile(archive) as model_zip:
            for name in FILES:
                model_zip.extract(f"{MODEL}/{name}", temp)
        folder = Path(temp) / MODEL
        folder.chmod(0o755)
        for name in FILES:
            (folder / name).chmod(0o644)
        folder.rename(DEST)
    print("BERT archive verified and extracted.")


def prepare_env() -> None:
    env = ROOT / ".env"
    if env.exists():
        print("Keeping existing .env. Check JWT_SECRET and POSTGRES_PASSWORD if startup fails.")
        return
    template = (ROOT / ".env.example").read_text(encoding="utf-8")
    for key in ("JWT_SECRET", "POSTGRES_PASSWORD"):
        template = template.replace(f"{key}=\n", f"{key}={secrets.token_hex(32)}\n")
    env.touch(mode=0o600, exist_ok=False)
    env.write_text(template, encoding="utf-8")
    print("Generated .env with fresh local secrets.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive", nargs="?", type=Path, help="Model ZIP (default: repository ZIP, then GitHub Releases)"
    )
    args = parser.parse_args()
    prepare_model(args.archive)
    prepare_env()
    print("Start the API with: docker compose up --build")
