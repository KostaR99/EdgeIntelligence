from argparse import ArgumentParser
from pathlib import Path

from huggingface_hub import snapshot_download


def download_model(model_name: str, destination: str) -> str:
    model_dir = Path(destination) / model_name.replace("/", "--")
    model_dir.mkdir(parents=True, exist_ok=True)
    return snapshot_download(repo_id=model_name, local_dir=str(model_dir))


if __name__ == "__main__":
    parser = ArgumentParser(description="Download a Hugging Face model for local use.")
    parser.add_argument("--model-name", required=True, help="Hub repo id, e.g. mlx-community/Qwen2.5-1.5B-Instruct-4bit")
    parser.add_argument("--destination", default=".models", help="Base folder for downloaded models")
    args = parser.parse_args()
    print(download_model(args.model_name, args.destination))
