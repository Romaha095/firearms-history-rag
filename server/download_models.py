import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

from model_sources import MODEL_SOURCES
from prepare_judge_config import prepare


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Download the selected model checkpoints to persistent server storage.")
    parser.add_argument("--models-dir", type=Path, default=PROJECT_ROOT / "server/models")
    parser.add_argument("--roles", nargs="+", choices=MODEL_SOURCES, default=list(MODEL_SOURCES))
    args = parser.parse_args()
    root = args.models_dir.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    for role in args.roles:
        repository, revision = MODEL_SOURCES[role]
        print(f"Downloading {role}: {repository}", flush=True)
        if role == "judge":
            snapshot_download(
                repo_id=repository,
                revision=revision,
                local_dir=root / "judge-q4",
                allow_patterns=["gemma-3-27b-it-q4_0.gguf"],
            )
            snapshot_download(
                repo_id="google/gemma-3-27b-it",
                local_dir=root / "judge-tokenizer",
                allow_patterns=["*.json", "*.model", "*.jinja", "*.txt"],
            )
            prepare(root)
            continue
        snapshot_download(
            repo_id=repository,
            revision=revision,
            local_dir=root / ("answer-int4" if role == "answer" else role),
            ignore_patterns=["onnx/*", "openvino/*", "*.gguf", "*.bin"],
        )
    print(f"Models are available under {root}", flush=True)


if __name__ == "__main__":
    main()
