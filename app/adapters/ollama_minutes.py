"""Adapt Ollama sessions and the pinned tokenizer to minutes extraction."""

import math
import tomllib
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Protocol
from uuid import uuid4

from app.adapters.gemma4_tokenizer import Gemma4PromptTokenizer
from app.adapters.ollama_client import (
    OLLAMA_DONE_REASON_STOP,
    OLLAMA_MANIFEST_PATH,
    SUMMARY_MODEL,
    OllamaClient,
    OllamaGenerationSession,
    OllamaProtocolError,
)
from app.adapters.qwen_tokenizer import Qwen3PromptTokenizer
from app.core.minutes_extractor import (
    BoundedMinutesExtractor,
    GenerationResult,
    MinutesExtractionBudget,
)


class PromptTokenizer(Protocol):
    def count_rendered_prompt(self, prompt: str) -> int: ...


def _manifest_table(data: dict[str, object], key: str) -> dict[str, object]:
    value = data.get(key)
    if not isinstance(value, dict):
        raise ValueError(f"Summary model manifest needs an {key!r} table.")
    return value


def _manifest_int(
    data: dict[str, object], key: str, *, allow_zero: bool = False
) -> int:
    value = data.get(key)
    if type(value) is not int or value < 0 or (value == 0 and not allow_zero):
        raise ValueError(f"Summary model manifest {key!r} must be a positive integer.")
    return value


def _manifest_percent(data: dict[str, object], key: str) -> int:
    value = data.get(key)
    if type(value) is not int or not 0 <= value <= 100:
        raise ValueError(
            f"Summary model manifest {key!r} must be an integer from 0 to 100."
        )
    return value


def load_extraction_budget() -> MinutesExtractionBudget:
    manifest = tomllib.loads(OLLAMA_MANIFEST_PATH.read_text())
    extraction = _manifest_table(manifest, "extraction")
    smoke = _manifest_table(manifest, "smoke")
    context_size = _manifest_int(extraction, "context_size")
    smoke_context_size = _manifest_int(smoke, "context_size")
    if context_size > smoke_context_size:
        raise ValueError(
            "Summary extraction context cannot exceed the configured smoke context."
        )
    max_generated_tokens = _manifest_int(extraction, "max_generated_tokens")
    window_max_generated_tokens = _manifest_int(
        extraction, "window_max_generated_tokens"
    )
    window_overlap_percent = _manifest_percent(extraction, "window_overlap_percent")
    summary_output_tokens = _manifest_int(extraction, "summary_output_tokens")
    tokenizer_safety_margin_tokens = _manifest_int(
        extraction, "tokenizer_safety_margin_tokens", allow_zero=True
    )
    temperature = extraction.get("temperature")
    if (
        not isinstance(temperature, (float, int))
        or isinstance(temperature, bool)
        or not math.isfinite(temperature)
        or temperature < 0
    ):
        raise ValueError(
            "Summary extraction temperature must be finite and non-negative."
        )
    return MinutesExtractionBudget(
        context_size=context_size,
        max_generated_tokens=max_generated_tokens,
        tokenizer_safety_margin_tokens=tokenizer_safety_margin_tokens,
        temperature=float(temperature),
        window_max_generated_tokens=window_max_generated_tokens,
        window_overlap_percent=window_overlap_percent,
        summary_output_tokens=summary_output_tokens,
    )


def _load_session_keep_alive() -> str | int:
    manifest = tomllib.loads(OLLAMA_MANIFEST_PATH.read_text())
    extraction = _manifest_table(manifest, "extraction")
    value = extraction.get("session_keep_alive")
    if isinstance(value, str) and value.strip():
        return value
    if type(value) is int and value > 0:
        return value
    raise ValueError(
        "Summary model manifest session_keep_alive must be a positive duration."
    )


DEFAULT_MINUTES_EXTRACTION_BUDGET = load_extraction_budget()
MINUTES_SESSION_KEEP_ALIVE = _load_session_keep_alive()


class _OllamaMinutesSession:
    def __init__(
        self,
        session: OllamaGenerationSession,
        tokenizer: PromptTokenizer,
    ) -> None:
        self._session = session
        self._tokenizer = tokenizer
        self._prompt_prefix: str | None = None
        self._prompt_suffix: str | None = None

    async def count_prompt_tokens(
        self,
        prompt: str,
        *,
        context_size: int,
        max_output_tokens: int,
        response_schema: dict[str, object],
    ) -> int:
        if self._prompt_prefix is None or self._prompt_suffix is None:
            sentinel = f"MEETSCRIBE_PROMPT_SENTINEL_{uuid4().hex}"
            rendered = await self._session.render_prompt(
                sentinel,
                num_ctx=context_size,
                num_predict=max_output_tokens,
                response_format=response_schema,
            )
            if rendered.count(sentinel) != 1:
                raise OllamaProtocolError(
                    "The pinned Ollama template did not preserve the prompt sentinel."
                )
            prefix, suffix = rendered.split(sentinel)
            self._prompt_prefix = prefix
            self._prompt_suffix = suffix
        return self._tokenizer.count_rendered_prompt(
            f"{self._prompt_prefix}{prompt}{self._prompt_suffix}"
        )

    async def generate(
        self,
        prompt: str,
        *,
        context_size: int,
        max_output_tokens: int,
        temperature: float,
        response_schema: dict[str, object],
    ) -> GenerationResult:
        result = await self._session.generate(
            prompt,
            num_ctx=context_size,
            num_predict=max_output_tokens,
            temperature=temperature,
            response_format=response_schema,
        )
        return GenerationResult(
            text=result.text,
            complete=result.done_reason == OLLAMA_DONE_REASON_STOP,
            prompt_tokens=result.prompt_tokens,
            generated_tokens=result.generated_tokens,
            completion_reason=result.done_reason,
        )


class OllamaMinutesModel:
    def __init__(
        self,
        client: OllamaClient,
        tokenizer: PromptTokenizer | None = None,
    ) -> None:
        self._client = client
        self._tokenizer = tokenizer

    def _get_tokenizer(self) -> PromptTokenizer:
        if self._tokenizer is None:
            self._tokenizer = (
                Gemma4PromptTokenizer()
                if SUMMARY_MODEL == "gemma4:e2b"
                else Qwen3PromptTokenizer()
            )
        return self._tokenizer

    @asynccontextmanager
    async def session(self) -> AsyncIterator[_OllamaMinutesSession]:
        tokenizer = self._get_tokenizer()
        async with self._client.session(
            keep_alive=MINUTES_SESSION_KEEP_ALIVE
        ) as ollama_session:
            yield _OllamaMinutesSession(ollama_session, tokenizer)


def create_ollama_minutes_extractor(
    client: OllamaClient,
    tokenizer: PromptTokenizer | None = None,
) -> BoundedMinutesExtractor:
    return BoundedMinutesExtractor(
        OllamaMinutesModel(client, tokenizer),
        DEFAULT_MINUTES_EXTRACTION_BUDGET,
    )
