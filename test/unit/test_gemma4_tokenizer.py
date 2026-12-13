import hashlib
from pathlib import Path

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from app.adapters import gemma4_tokenizer


def test_gemma4_tokenizer_verifies_artifact_and_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tokenizer_file = tmp_path / "tokenizer.json"
    tokenizer = Tokenizer(
        models.WordLevel({"[UNK]": 0, "hello": 1, "world": 2}, unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(tokenizer_file))
    digest = hashlib.sha256(tokenizer_file.read_bytes()).hexdigest()
    manifest = tmp_path / "manifest.toml"
    manifest.write_text(
        'name = "Gemma 4 E2B tokenizer"\n'
        f'model_id = "{gemma4_tokenizer.TOKENIZER_MODEL_ID}"\n'
        'revision = "test"\n'
        f'\n[files]\n"tokenizer.json" = "{digest}"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(gemma4_tokenizer, "TOKENIZER_MANIFEST_PATH", manifest)

    assert (
        gemma4_tokenizer.Gemma4PromptTokenizer(tmp_path).count_rendered_prompt(
            "hello world"
        )
        == 2
    )
    tokenizer_file.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="failed SHA-256"):
        gemma4_tokenizer.Gemma4PromptTokenizer(tmp_path)
