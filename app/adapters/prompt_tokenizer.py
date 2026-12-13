"""Load an integrity-pinned tokenizer for rendered-prompt token counts."""

import os
from pathlib import Path

from tokenizers import Tokenizer

from app.infrastructure.model_integrity import load_manifest, verify_model


class PinnedPromptTokenizer:
    def __init__(
        self,
        manifest_path: Path,
        model_id: str,
        default_dir: Path,
        tokenizer_dir: Path | None = None,
    ) -> None:
        manifest = load_manifest(manifest_path)
        if manifest.model_id != model_id:
            raise ValueError("The summary tokenizer manifest has an unexpected model.")
        configured_dir = os.environ.get("MEETSCRIBE_SUMMARY_TOKENIZER_DIR")
        directory = (
            tokenizer_dir
            if tokenizer_dir is not None
            else Path(configured_dir)
            if configured_dir
            else default_dir
        ).resolve()
        verify_model(directory, manifest)
        self._tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))

    def count_rendered_prompt(self, prompt: str) -> int:
        if not prompt:
            raise ValueError("A rendered prompt is required for token counting.")
        return len(self._tokenizer.encode(prompt, add_special_tokens=False).ids)
