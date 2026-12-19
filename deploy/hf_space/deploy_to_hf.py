"""
deploy_to_hf.py — Upload the MURA Abnormality Triage web demo to Hugging Face Spaces.

Uses a free Static Space (``sdk: static``) serving ``index.html`` + the quantized
``final_model_fp16.tflite`` (45.9 MB) running directly in the user's browser via
TensorFlow.js TFLite WebAssembly.

Usage:
    python deploy/hf_space/deploy_to_hf.py \
        --repo-id Jerich-o/mura-abnormality-triage \
        --model models/optimized/final_model_fp16.tflite
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile


def stage_space_bundle(repo_root: str, model_path: str, stage_dir: str) -> str:
    """Assemble a clean static Hugging Face Spaces bundle."""
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    space_src = os.path.join(repo_root, "deploy", "hf_space")
    for fname in ("README.md", "index.html"):
        shutil.copy2(os.path.join(space_src, fname), os.path.join(stage_dir, fname))

    shutil.copy2(model_path, os.path.join(stage_dir, "final_model_fp16.tflite"))
    return stage_dir


def deploy_space(repo_id: str, model_path: str, token: str | None = None) -> str:
    """Create (if needed) and upload the static web demo to Hugging Face Spaces."""
    from huggingface_hub import HfApi

    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    api = HfApi(token=token or os.environ.get("HF_TOKEN"))
    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="static",
        exist_ok=True,
        private=False,
    )
    with tempfile.TemporaryDirectory() as tmp:
        stage_space_bundle(repo_root, model_path, tmp)
        api.upload_folder(
            folder_path=tmp,
            repo_id=repo_id,
            repo_type="space",
            commit_message="Deploy MURA Abnormality Triage static web demo (TFLite FP16)",
        )
    url = f"https://huggingface.co/spaces/{repo_id}"
    print(f"Deployed public demo: {url}")
    return url


def main() -> None:
    parser = argparse.ArgumentParser(description="Deploy MURA static demo to Hugging Face Spaces")
    parser.add_argument("--repo-id", type=str, required=True, help="Target HF Space ID, e.g. Jerich-o/mura-abnormality-triage")
    parser.add_argument("--model", type=str, default="models/optimized/final_model_fp16.tflite")
    parser.add_argument("--token", type=str, default=None, help="HF write token (or set HF_TOKEN)")
    args = parser.parse_args()
    deploy_space(args.repo_id, args.model, token=args.token)


if __name__ == "__main__":
    main()
