from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from app.adapters import prompt_tokenizer


def test_pinned_tokenizer_verifies_model_and_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = SimpleNamespace(model_id="model")
    verify = Mock()
    tokenizer = Mock()
    tokenizer.encode.return_value.ids = [1, 2]
    monkeypatch.delenv("MEETSCRIBE_SUMMARY_TOKENIZER_DIR", raising=False)
    monkeypatch.setattr(prompt_tokenizer, "load_manifest", lambda _: manifest)
    monkeypatch.setattr(prompt_tokenizer, "verify_model", verify)
    monkeypatch.setattr(
        prompt_tokenizer,
        "Tokenizer",
        SimpleNamespace(from_file=Mock(return_value=tokenizer)),
    )
    instance = prompt_tokenizer.PinnedPromptTokenizer(
        tmp_path / "manifest.toml", "model", tmp_path
    )

    verify.assert_called_once_with(tmp_path.resolve(), manifest)
    assert instance.count_rendered_prompt("hello world") == 2
    tokenizer.encode.assert_called_once_with("hello world", add_special_tokens=False)
    with pytest.raises(ValueError, match="required"):
        instance.count_rendered_prompt("")


def test_pinned_tokenizer_rejects_wrong_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        prompt_tokenizer, "load_manifest", lambda _: SimpleNamespace(model_id="other")
    )
    with pytest.raises(ValueError, match="unexpected model"):
        prompt_tokenizer.PinnedPromptTokenizer(tmp_path / "manifest", "model", tmp_path)
