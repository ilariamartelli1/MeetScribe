"""Load Qwen3-4B's integrity-pinned tokenizer for rendered-prompt token counts.

Counts are specific to Qwen3-4B; each other model requires its own tokenizer.
"""

from pathlib import Path

from app.adapters.prompt_tokenizer import PinnedPromptTokenizer
from app.infrastructure.model_integrity import MANIFEST_DIR

TOKENIZER_MANIFEST_PATH = MANIFEST_DIR / "summary_tokenizer.toml"
DEFAULT_TOKENIZER_DIR = Path("models/qwen3-4b-tokenizer")


class Qwen3PromptTokenizer(PinnedPromptTokenizer):
    def __init__(
        self,
        tokenizer_dir: Path | None = None,
    ) -> None:
        super().__init__(
            TOKENIZER_MANIFEST_PATH,
            "Qwen/Qwen3-4B",
            DEFAULT_TOKENIZER_DIR,
            tokenizer_dir,
        )
