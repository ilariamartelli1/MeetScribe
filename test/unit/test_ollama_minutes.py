"""Verify the Ollama adapter, tokenizer use and pinned extraction settings."""

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator, cast
from unittest.mock import patch

import pytest

from app.adapters import ollama_minutes
from app.adapters.ollama_client import OllamaClient, OllamaGenerationResult
from app.core.minutes_extractor import GenerationResult


class FakeTokenizer:
    def count_rendered_prompt(self, prompt: str) -> int:
        assert prompt.startswith("<rendered>")
        return 42


class FakeOllamaGenerationSession:
    def __init__(self) -> None:
        self.render_request: dict[str, object] | None = None
        self.generation_request: dict[str, object] | None = None

    async def render_prompt(self, prompt: str, **kwargs: object) -> str:
        self.render_request = {"prompt": prompt, **kwargs}
        return f"<rendered>{prompt}"

    async def generate(self, prompt: str, **kwargs: object) -> OllamaGenerationResult:
        self.generation_request = {"prompt": prompt, **kwargs}
        return OllamaGenerationResult("text", "stop", 42, 20)


class FakeOllamaClient:
    def __init__(self) -> None:
        self.session_value = FakeOllamaGenerationSession()
        self.keep_alive: str | int | None = None

    @asynccontextmanager
    async def session(
        self, *, keep_alive: str | int
    ) -> AsyncIterator[FakeOllamaGenerationSession]:
        self.keep_alive = keep_alive
        yield self.session_value


def test_extractor_factory_passes_injected_tokenizer() -> None:
    client = cast(OllamaClient, FakeOllamaClient())
    tokenizer = FakeTokenizer()
    with patch.object(
        ollama_minutes, "OllamaMinutesModel", wraps=ollama_minutes.OllamaMinutesModel
    ) as model_factory:
        ollama_minutes.create_ollama_minutes_extractor(client, tokenizer)
    model_factory.assert_called_once_with(client, tokenizer)


@pytest.mark.parametrize(
    ("model_name", "tokenizer_class"),
    [
        ("qwen3:4b", "Qwen3PromptTokenizer"),
        ("gemma4:e2b", "Gemma4PromptTokenizer"),
    ],
)
def test_model_selects_matching_tokenizer(
    model_name: str, tokenizer_class: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    tokenizer = FakeTokenizer()
    monkeypatch.setattr(ollama_minutes, "SUMMARY_MODEL", model_name)
    monkeypatch.setattr(ollama_minutes, tokenizer_class, lambda: tokenizer)
    model = ollama_minutes.OllamaMinutesModel(cast(OllamaClient, FakeOllamaClient()))

    assert model._get_tokenizer() is tokenizer
    assert model._get_tokenizer() is tokenizer


def test_adapter_counts_runtime_rendered_prompt_and_generates_in_same_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = FakeOllamaClient()
    monkeypatch.setattr(ollama_minutes, "MINUTES_SESSION_KEEP_ALIVE", "5m")
    model = ollama_minutes.OllamaMinutesModel(
        cast(OllamaClient, client), FakeTokenizer()
    )
    schema: dict[str, object] = {"type": "object"}

    async def run() -> tuple[int, GenerationResult]:
        async with model.session() as session:
            prompt_tokens = await session.count_prompt_tokens(
                "prompt",
                context_size=4096,
                max_output_tokens=768,
                response_schema=schema,
            )
            assert (
                await session.count_prompt_tokens(
                    "another prompt",
                    context_size=4096,
                    max_output_tokens=768,
                    response_schema=schema,
                )
                == 42
            )
            result = await session.generate(
                "prompt",
                context_size=4096,
                max_output_tokens=768,
                temperature=0,
                response_schema=schema,
            )
            return prompt_tokens, result

    count, result = asyncio.run(run())

    assert count == 42
    assert result == GenerationResult("text", True, 42, 20, "stop")
    assert client.keep_alive == "5m"
    render_request = client.session_value.render_request
    assert render_request is not None
    assert render_request["num_ctx"] == 4096
    assert render_request["num_predict"] == 768
    assert render_request["response_format"] == schema
    rendered_prompt = render_request["prompt"]
    assert isinstance(rendered_prompt, str)
    assert rendered_prompt.startswith("MEETSCRIBE_PROMPT_SENTINEL_")
    assert client.session_value.generation_request == {
        "prompt": "prompt",
        "num_ctx": 4096,
        "num_predict": 768,
        "temperature": 0,
        "response_format": schema,
    }


def test_pinned_extraction_budget_matches_manifest() -> None:
    budget = ollama_minutes.load_extraction_budget()
    assert budget.context_size == 65536
    assert budget.max_generated_tokens == 4096
    assert budget.window_max_generated_tokens == 2048
    assert budget.window_overlap_percent == 10
    assert budget.summary_output_tokens == 512
    assert budget.tokenizer_safety_margin_tokens == 128


def test_manifest_rejects_context_larger_than_smoke_setting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = tmp_path / "manifest.toml"
    manifest.write_text(
        "[extraction]\n"
        "context_size = 4097\n"
        "max_generated_tokens = 128\n"
        "window_max_generated_tokens = 64\n"
        "tokenizer_safety_margin_tokens = 8\n"
        "temperature = 0.0\n"
        "[smoke]\n"
        "context_size = 4096\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(ollama_minutes, "OLLAMA_MANIFEST_PATH", manifest)
    with pytest.raises(ValueError, match="cannot exceed"):
        ollama_minutes.load_extraction_budget()


def test_manifest_rejects_out_of_range_window_overlap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest = tmp_path / "manifest.toml"
    manifest.write_text(
        "[extraction]\n"
        "context_size = 4096\n"
        "max_generated_tokens = 512\n"
        "window_max_generated_tokens = 256\n"
        "window_overlap_percent = 101\n"
        "tokenizer_safety_margin_tokens = 8\n"
        "temperature = 0.0\n"
        "[smoke]\n"
        "context_size = 4096\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(ollama_minutes, "OLLAMA_MANIFEST_PATH", manifest)
    with pytest.raises(ValueError, match="window_overlap_percent"):
        ollama_minutes.load_extraction_budget()
