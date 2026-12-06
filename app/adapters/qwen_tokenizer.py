"""Load Qwen3-4B's integrity-pinned tokenizer for rendered-prompt token counts.

Counts are specific to Qwen3-4B; each other model requires its own tokenizer.
"""

import os
from pathlib import Path

from tokenizers import Tokenizer

from app.infrastructure.model_integrity import (
    MANIFEST_DIR,
    load_manifest,
    verify_model,
)

TOKENIZER_MANIFEST_PATH = MANIFEST_DIR / "summary_tokenizer.toml"
DEFAULT_TOKENIZER_DIR = Path("models/qwen3-4b-tokenizer")


class Qwen3PromptTokenizer:
    def __init__(
        self,
        tokenizer_dir: Path | None = None,
    ) -> None:
        manifest = load_manifest(TOKENIZER_MANIFEST_PATH)
        if manifest.model_id != "Qwen/Qwen3-4B":
            raise ValueError("The summary tokenizer manifest has an unexpected model.")
        configured_dir = os.environ.get("MEETSCRIBE_SUMMARY_TOKENIZER_DIR")
        directory = (
            tokenizer_dir
            if tokenizer_dir is not None
            else Path(configured_dir)
            if configured_dir
            else DEFAULT_TOKENIZER_DIR
        ).resolve()
        verify_model(directory, manifest)
        self._tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))

    def count_rendered_prompt(self, prompt: str) -> int:
        if not prompt:
            raise ValueError("A rendered prompt is required for token counting.")
        return len(self._tokenizer.encode(prompt, add_special_tokens=False).ids)
