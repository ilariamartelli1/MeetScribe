from pathlib import Path
from unittest.mock import patch

from app.adapters.gemma4_tokenizer import (
    DEFAULT_TOKENIZER_DIR,
    TOKENIZER_MANIFEST_PATH,
    TOKENIZER_MODEL_ID,
    Gemma4PromptTokenizer,
)


def test_gemma4_tokenizer_uses_pinned_configuration(tmp_path: Path) -> None:
    with patch(
        "app.adapters.prompt_tokenizer.PinnedPromptTokenizer.__init__",
        return_value=None,
    ) as init:
        Gemma4PromptTokenizer(tmp_path)

    init.assert_called_once_with(
        TOKENIZER_MANIFEST_PATH, TOKENIZER_MODEL_ID, DEFAULT_TOKENIZER_DIR, tmp_path
    )
