"""Upload the web/ folder to the Hugging Face Space.

    HF_TOKEN=... python scripts/deploy_space.py            # page, config and examples
    HF_TOKEN=... python scripts/deploy_space.py --model    # also the ONNX model (after a retrain)

GitHub Actions runs the first form on every push that changes web/. The model
file is not in git, so after retraining run the second form once from your
own machine.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

WEB = Path(__file__).resolve().parents[1] / "web"
SPACE = os.environ.get("HF_SPACE", "NurlanShabayev/lego-minifigure-classifier")


def files_to_upload(include_model: bool) -> list[str]:
    ignore = [] if include_model else ["model.onnx"]
    return sorted(
        str(p.relative_to(WEB)).replace("\\", "/")
        for p in WEB.rglob("*")
        if p.is_file() and p.name not in ignore and "__pycache__" not in p.parts
    )


def check(include_model: bool) -> None:
    config = WEB / "config.json"
    if not config.exists():
        sys.exit("web/config.json is missing. Run python -m minifig.export first.")
    labels = json.loads(config.read_text(encoding="utf-8"))["labels"]
    if include_model and not (WEB / "model.onnx").exists():
        sys.exit("web/model.onnx is missing. Run python -m minifig.export first.")
    print(f"config: {len(labels)} classes")


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", action="store_true", help="also upload web/model.onnx")
    p.add_argument("--dry-run", action="store_true", help="list the files without uploading")
    a = p.parse_args(argv)

    check(a.model)
    files = files_to_upload(a.model)
    print(f"{'would upload' if a.dry_run else 'uploading'} to spaces/{SPACE}:", *files, sep="\n  ")
    if a.dry_run:
        return
    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("Set HF_TOKEN to a Hugging Face token with write access.")

    from huggingface_hub import HfApi

    sha = os.environ.get("GITHUB_SHA", "")[:7]
    HfApi(token=token).upload_folder(
        repo_id=SPACE,
        repo_type="space",
        folder_path=WEB,
        allow_patterns=files,
        commit_message=f"Deploy from GitHub {sha}".strip(),
    )
    print(f"done: https://huggingface.co/spaces/{SPACE}")


if __name__ == "__main__":
    main()
