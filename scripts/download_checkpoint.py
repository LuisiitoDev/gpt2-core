from pathlib import Path

from huggingface_hub import snapshot_download

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_DIRECTORY = PROJECT_ROOT / "checkpoints" / "gpt2-small"
REQUIRED_FILES = [
    "config.json",
    "merges.txt",
    "model.safetensors",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
]

snapshot_download(
    repo_id="openai-community/gpt2",
    local_dir=str(CHECKPOINT_DIRECTORY),
    allow_patterns=REQUIRED_FILES,
)

print(f"GPT-2 Small downloaded successfully to {CHECKPOINT_DIRECTORY}.")
