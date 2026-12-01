import json
from pathlib import Path
import shutil


def prepare(root):
    tokenizer_dir = root / "judge-tokenizer"
    config = json.loads((tokenizer_dir / "config.json").read_text())
    text_config = config["text_config"]
    text_config["architectures"] = ["Gemma3ForCausalLM"]
    text_config["model_type"] = "gemma3_text"
    text_config["eos_token_id"] = config.get("eos_token_id", [1, 106])
    config_dir = root / "judge-text-config"
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "config.json").write_text(json.dumps(text_config, indent=2) + "\n")
    generation_config = tokenizer_dir / "generation_config.json"
    if generation_config.is_file():
        shutil.copyfile(generation_config, config_dir / "generation_config.json")


if __name__ == "__main__":
    prepare(Path(__file__).resolve().parent / "models")
