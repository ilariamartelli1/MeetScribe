"""Verify the tokenizer manifest and exact local token-count path."""

import hashlib
from pathlib import Path

import pytest
from tokenizers import Tokenizer, models, pre_tokenizers

from app.adapters import qwen_tokenizer


def _write_tokenizer(directory: Path) -> Path:
    directory.mkdir()
    path = directory / "tokenizer.json"
    tokenizer = Tokenizer(
        models.WordLevel({"[UNK]": 0, "hello": 1, "world": 2}, unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.save(str(path))
    return path


def _write_manifest(path: Path, tokenizer_path: Path) -> None:
    digest = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    path.write_text(
        'name = "Qwen3 4B tokenizer"\n'
        'model_id = "Qwen/Qwen3-4B"\n'
        'revision = "pinned-test-revision"\n'
        "\n[files]\n"
        f'"tokenizer.json" = "{digest}"\n',
        encoding="utf-8",
    )


def test_tokenizer_loads_manifest_pinned_file_and_counts_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tokenizer_path = _write_tokenizer(tmp_path / "tokenizer")
    manifest_path = tmp_path / "manifest.toml"
    _write_manifest(manifest_path, tokenizer_path)
    monkeypatch.setattr(qwen_tokenizer, "TOKENIZER_MANIFEST_PATH", manifest_path)

    tokenizer = qwen_tokenizer.Qwen3PromptTokenizer(tmp_path / "tokenizer")

    assert tokenizer.count_rendered_prompt("hello world") == 2
    with pytest.raises(ValueError, match="required"):
        tokenizer.count_rendered_prompt("")


def test_tokenizer_rejects_artifact_that_fails_manifest_hash(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tokenizer_path = _write_tokenizer(tmp_path / "tokenizer")
    manifest_path = tmp_path / "manifest.toml"
    _write_manifest(manifest_path, tokenizer_path)
    monkeypatch.setattr(qwen_tokenizer, "TOKENIZER_MANIFEST_PATH", manifest_path)
    tokenizer_path.write_text("changed", encoding="utf-8")

    with pytest.raises(ValueError, match="failed SHA-256"):
        qwen_tokenizer.Qwen3PromptTokenizer(tmp_path / "tokenizer")
