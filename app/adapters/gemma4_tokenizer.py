"""Load Gemma 4 E2B's integrity-pinned tokenizer."""

from pathlib import Path

from app.adapters.prompt_tokenizer import PinnedPromptTokenizer
from app.infrastructure.model_integrity import MANIFEST_DIR

TOKENIZER_MANIFEST_PATH = MANIFEST_DIR / "gemma4_tokenizer.toml"
DEFAULT_TOKENIZER_DIR = Path("models/gemma4-e2b-tokenizer")
TOKENIZER_MODEL_ID = "unsloth/gemma-4-E2B-it"


class Gemma4PromptTokenizer(PinnedPromptTokenizer):
    def __init__(self, tokenizer_dir: Path | None = None) -> None:
        super().__init__(
            TOKENIZER_MANIFEST_PATH,
            TOKENIZER_MODEL_ID,
            DEFAULT_TOKENIZER_DIR,
            tokenizer_dir,
        )
