"""Upload a trained model folder to the Hugging Face Hub. Log in first with `hf auth login`."""

import argparse
from pathlib import Path

from huggingface_hub import HfApi


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", required=True, help="for example your-name/suicide-detection-text")
    parser.add_argument("--model-dir", type=Path, default=Path("results"))
    parser.add_argument("--public", action="store_true", help="create the repository as public (default: private)")
    args = parser.parse_args()

    if not (args.model_dir / "config.json").is_file():
        parser.error(f"{args.model_dir} does not contain a trained model")

    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=not args.public, exist_ok=True)
    # Checkpoints hold optimizer states of several GB, and nobody needs them for inference.
    api.upload_folder(
        folder_path=args.model_dir,
        repo_id=args.repo_id,
        repo_type="model",
        ignore_patterns=["checkpoint-*", "logs/*", "training_args.bin"],
    )
    print(f"Uploaded {args.model_dir} to https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
