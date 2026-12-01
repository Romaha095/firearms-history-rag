import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

from model_sources import MODEL_SOURCES


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Download the selected model checkpoints to persistent server storage.")
    parser.add_argument("--models-dir", type=Path, default=PROJECT_ROOT / "server/models")
    args = parser.parse_args()
    root = args.models_dir.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    for role, (repository, revision) in MODEL_SOURCES.items():
        print(f"Downloading {role}: {repository}", flush=True)
        snapshot_download(
            repo_id=repository,
            revision=revision,
            local_dir=root / role,
            ignore_patterns=["onnx/*", "openvino/*", "*.gguf", "*.bin"],
        )
    print(f"Models are available under {root}", flush=True)


if __name__ == "__main__":
    main()
