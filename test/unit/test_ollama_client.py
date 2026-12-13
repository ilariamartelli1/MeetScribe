import asyncio
import json
from collections.abc import AsyncIterator

import httpx
import pytest

from app.infrastructure.inference_gate import (
    InferenceGate,
    InferenceGateUnavailableError,
)
from app.adapters.ollama_client import (
    MODEL_DIGEST,
    MODEL_NAME,
    OllamaClient,
    OllamaClientError,
    OllamaModelDigestError,
    OllamaModelReleaseError,
    OllamaModelReleaseTimeoutError,
    OllamaModelUnavailableError,
    OllamaProtocolError,
)


def _tags(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        json={"models": [{"name": MODEL_NAME, "digest": MODEL_DIGEST, "size": 1234}]},
        request=request,
    )


def _generation(text: str = "draft") -> bytes:
    return (
        json.dumps({"response": text, "done": False}).encode()
        + b"\n"
        + json.dumps(
            {
                "response": "",
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 12,
                "eval_count": 3,
            }
        ).encode()
        + b"\n"
    )


@pytest.mark.parametrize("initial_models", [[], [MODEL_NAME, "other:latest"]])
def test_startup_unloads_all_loaded_models_and_verifies_release(
    initial_models: list[str],
) -> None:
    loaded = initial_models.copy()
    unloads: list[str] = []
    ps_requests = 0

    def handle(request: httpx.Request) -> httpx.Response:
        nonlocal ps_requests
        if request.url.path == "/api/ps":
            ps_requests += 1
            return httpx.Response(
                200, json={"models": [{"name": name} for name in loaded]}
            )
        if request.url.path == "/api/generate":
            payload = json.loads(request.content)
            assert payload["keep_alive"] == 0
            name = payload["model"]
            unloads.append(name)
            loaded.remove(name)
            return httpx.Response(200, json={"done": True})
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    client = OllamaClient(InferenceGate(), transport=httpx.MockTransport(handle))

    async def run() -> None:
        await client.unload_stale_models()
        await client.aclose()

    asyncio.run(run())
    assert unloads == initial_models
    assert ps_requests >= 2


@pytest.mark.parametrize(
    ("failure", "error"),
    [
        ("unreachable", httpx.ConnectError),
        ("invalid", OllamaProtocolError),
        ("unload", httpx.HTTPStatusError),
        ("timeout", OllamaModelReleaseTimeoutError),
    ],
)
def test_startup_rejects_unconfirmed_model_release(
    failure: str, error: type[Exception]
) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        if failure == "unreachable":
            raise httpx.ConnectError("Ollama unavailable", request=request)
        if request.url.path == "/api/ps":
            if failure == "invalid":
                return httpx.Response(200, json={"models": [{}]})
            return httpx.Response(200, json={"models": [{"name": MODEL_NAME}]})
        if request.url.path == "/api/generate":
            return httpx.Response(500 if failure == "unload" else 200)
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    client = OllamaClient(
        InferenceGate(),
        transport=httpx.MockTransport(handle),
        unload_timeout_seconds=0.01,
        poll_interval_seconds=0.001,
    )

    async def run() -> None:
        with pytest.raises(error):
            await client.unload_stale_models()
        await client.aclose()

    asyncio.run(run())


def test_startup_waits_until_ollama_reports_model_unloaded() -> None:
    ps_requests = 0

    def handle(request: httpx.Request) -> httpx.Response:
        nonlocal ps_requests
        if request.url.path == "/api/ps":
            ps_requests += 1
            models = [{"name": MODEL_NAME}] if ps_requests < 3 else []
            return httpx.Response(200, json={"models": models})
        if request.url.path == "/api/generate":
            return httpx.Response(200, json={"done": True})
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    client = OllamaClient(
        InferenceGate(),
        transport=httpx.MockTransport(handle),
        poll_interval_seconds=0.001,
    )

    async def run() -> None:
        await client.unload_stale_models()
        await client.aclose()
        with pytest.raises(OllamaClientError, match="closed"):
            await client.unload_stale_models()

    asyncio.run(run())
    assert ps_requests == 3


def test_generate_uses_pinned_model_disables_retention_and_waits_for_unload() -> None:
    ps_requests = 0
    request_payload: dict[str, object] = {}

    def handle(request: httpx.Request) -> httpx.Response:
        nonlocal ps_requests
        if request.url.path == "/api/tags":
            return _tags(request)
        if request.url.path == "/api/generate":
            request_payload.update(json.loads(request.content))
            return httpx.Response(200, content=_generation(), request=request)
        if request.url.path == "/api/ps":
            ps_requests += 1
            models = [{"name": MODEL_NAME}] if ps_requests == 1 else []
            return httpx.Response(200, json={"models": models}, request=request)
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    gate = InferenceGate()
    client = OllamaClient(
        gate,
        transport=httpx.MockTransport(handle),
        poll_interval_seconds=0.001,
    )

    async def run() -> None:
        result = await client.generate(
            "Create a short draft.",
            num_ctx=4096,
            num_predict=32,
            response_format="json",
        )
        assert result.text == "draft"
        assert result.done_reason == "stop"
        assert result.prompt_tokens == 12
        assert result.generated_tokens == 3
        assert ps_requests == 2
        assert gate.try_acquire()
        gate.release()
        await client.aclose()

    asyncio.run(run())
    assert request_payload == {
        "model": MODEL_NAME,
        "prompt": "Create a short draft.",
        "stream": True,
        "keep_alive": 0,
        "think": False,
        "truncate": False,
        "options": {"num_ctx": 4096, "num_predict": 32, "temperature": 0},
        "format": "json",
    }


def test_generation_session_renders_and_generates_then_explicitly_unloads() -> None:
    generation_payloads: list[dict[str, object]] = []
    unload_requests = 0
    ps_requests = 0

    def handle(request: httpx.Request) -> httpx.Response:
        nonlocal unload_requests, ps_requests
        if request.url.path == "/api/tags":
            return _tags(request)
        if request.url.path == "/api/generate":
            payload = json.loads(request.content)
            generation_payloads.append(payload)
            if payload.get("_debug_render_only") is True:
                prompt = payload.get("prompt")
                if not isinstance(prompt, str):
                    raise AssertionError("Prompt should be a string.")
                return httpx.Response(
                    200,
                    json={
                        "_debug_info": {
                            "rendered_template": (
                                "<|im_start|>user\n" + prompt + "<|im_end|>"
                            )
                        }
                    },
                    request=request,
                )
            if payload.get("keep_alive") == 0:
                unload_requests += 1
                return httpx.Response(200, json={"done": True}, request=request)
            return httpx.Response(200, content=_generation(), request=request)
        if request.url.path == "/api/ps":
            ps_requests += 1
            return httpx.Response(200, json={"models": []}, request=request)
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    gate = InferenceGate()
    client = OllamaClient(
        gate,
        transport=httpx.MockTransport(handle),
        poll_interval_seconds=0.001,
    )

    async def run() -> None:
        async with client.session(keep_alive="5m") as session:
            rendered = await session.render_prompt(
                "Prompt body",
                num_ctx=4096,
                num_predict=64,
                response_format={"type": "object"},
            )
            result = await session.generate(
                "Prompt body",
                num_ctx=4096,
                num_predict=64,
                response_format={"type": "object"},
            )
            assert rendered.endswith("Prompt body<|im_end|>")
            assert result.prompt_tokens == 12
        assert unload_requests == 1
        assert ps_requests == 1
        assert gate.try_acquire()
        gate.release()
        await client.aclose()

    asyncio.run(run())
    assert generation_payloads[0]["_debug_render_only"] is True
    assert generation_payloads[0]["truncate"] is False
    assert generation_payloads[0]["keep_alive"] == "5m"
    assert generation_payloads[1]["truncate"] is False
    assert generation_payloads[1]["stream"] is True
    assert generation_payloads[1]["keep_alive"] == "5m"


@pytest.mark.parametrize(
    ("models", "error"),
    [
        ([], OllamaModelUnavailableError),
        ([{"name": MODEL_NAME, "digest": "wrong"}], OllamaModelDigestError),
    ],
)
def test_generation_rejects_unavailable_or_unpinned_model(
    models: list[dict[str, object]], error: type[Exception]
) -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={"models": models},
                request=request,
            )
        raise AssertionError("Generation must not start for an unavailable model.")

    gate = InferenceGate()
    client = OllamaClient(
        gate,
        transport=httpx.MockTransport(handle),
        poll_interval_seconds=0.001,
    )

    async def run() -> None:
        with pytest.raises(error):
            await client.generate("Create a draft.", num_ctx=4096, num_predict=32)
        assert gate.try_acquire()
        gate.release()
        await client.aclose()

    asyncio.run(run())


def test_concurrent_generations_are_serialized_through_model_release() -> None:
    class TrackingTransport(httpx.AsyncBaseTransport):
        def __init__(self) -> None:
            self.active = 0
            self.maximum_active = 0

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/tags":
                return _tags(request)
            if request.url.path == "/api/generate":
                self.active += 1
                self.maximum_active = max(self.maximum_active, self.active)
                await asyncio.sleep(0.01)
                self.active -= 1
                return httpx.Response(200, content=_generation(), request=request)
            if request.url.path == "/api/ps":
                return httpx.Response(200, json={"models": []}, request=request)
            raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    gate = InferenceGate()
    transport = TrackingTransport()
    client = OllamaClient(gate, transport=transport, poll_interval_seconds=0.001)

    async def run() -> None:
        results = await asyncio.gather(
            client.generate("First draft.", num_ctx=4096, num_predict=32),
            client.generate("Second draft.", num_ctx=4096, num_predict=32),
        )
        assert [result.text for result in results] == ["draft", "draft"]
        assert transport.maximum_active == 1
        assert gate.try_acquire()
        gate.release()
        await client.aclose()

    asyncio.run(run())


def test_cancellation_closes_request_and_waits_for_model_release() -> None:
    class HangingStream(httpx.AsyncByteStream):
        def __init__(self) -> None:
            self.closed = False

        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b'{"response":"part","done":false}\n'
            await asyncio.Event().wait()

        async def aclose(self) -> None:
            self.closed = True

    class CancellationTransport(httpx.AsyncBaseTransport):
        def __init__(self) -> None:
            self.stream = HangingStream()
            self.ps_requests = 0

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/tags":
                return _tags(request)
            if request.url.path == "/api/generate":
                return httpx.Response(200, stream=self.stream, request=request)
            if request.url.path == "/api/ps":
                self.ps_requests += 1
                models = [{"name": MODEL_NAME}] if self.ps_requests == 1 else []
                return httpx.Response(200, json={"models": models}, request=request)
            raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    gate = InferenceGate()
    transport = CancellationTransport()
    client = OllamaClient(gate, transport=transport, poll_interval_seconds=0.001)
    first_chunk = asyncio.Event()

    async def run() -> None:
        task = asyncio.create_task(
            client.generate(
                "Write a long draft.",
                num_ctx=4096,
                num_predict=4096,
                on_text=lambda _chunk: first_chunk.set(),
            )
        )
        await asyncio.wait_for(first_chunk.wait(), timeout=1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert transport.stream.closed
        assert transport.ps_requests == 2
        assert gate.try_acquire()
        gate.release()
        await client.aclose()

    asyncio.run(run())


def test_repeated_cancellation_cannot_skip_model_release_verification() -> None:
    class HangingStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b'{"response":"part","done":false}\n'
            await asyncio.Event().wait()

        async def aclose(self) -> None:
            return None

    class DelayedReleaseTransport(httpx.AsyncBaseTransport):
        def __init__(self) -> None:
            self.release_check_started = asyncio.Event()
            self.allow_release = asyncio.Event()

        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/tags":
                return _tags(request)
            if request.url.path == "/api/generate":
                return httpx.Response(200, stream=HangingStream(), request=request)
            if request.url.path == "/api/ps":
                self.release_check_started.set()
                await self.allow_release.wait()
                return httpx.Response(200, json={"models": []}, request=request)
            raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    gate = InferenceGate()
    transport = DelayedReleaseTransport()
    client = OllamaClient(gate, transport=transport, poll_interval_seconds=0.001)
    first_chunk = asyncio.Event()

    async def run() -> None:
        task = asyncio.create_task(
            client.generate(
                "Write a long draft.",
                num_ctx=4096,
                num_predict=4096,
                on_text=lambda _chunk: first_chunk.set(),
            )
        )
        try:
            await asyncio.wait_for(first_chunk.wait(), timeout=1)
            task.cancel()
            await asyncio.wait_for(transport.release_check_started.wait(), timeout=1)
            task.cancel()
            assert not task.done()
            assert gate.try_acquire() is False
            transport.allow_release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert gate.try_acquire()
            gate.release()
        finally:
            transport.allow_release.set()
            if not task.done():
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
            await client.aclose()

    asyncio.run(run())


def test_unconfirmed_model_release_blocks_all_later_gpu_work() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return _tags(request)
        if request.url.path == "/api/generate":
            return httpx.Response(200, content=_generation(), request=request)
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": [{"name": MODEL_NAME}]})
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    gate = InferenceGate()
    client = OllamaClient(
        gate,
        transport=httpx.MockTransport(handle),
        unload_timeout_seconds=0.01,
        poll_interval_seconds=0.002,
    )

    async def run() -> None:
        with pytest.raises(OllamaModelReleaseError):
            await client.generate("Create a draft.", num_ctx=4096, num_predict=32)
        with pytest.raises(InferenceGateUnavailableError):
            gate.try_acquire()
        await client.aclose()

    asyncio.run(run())


def test_invalid_or_incomplete_ollama_responses_are_reported() -> None:
    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return _tags(request)
        if request.url.path == "/api/generate":
            return httpx.Response(
                200,
                content=b'{"response":"partial","done":false}\n',
                request=request,
            )
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": []}, request=request)
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    client = OllamaClient(
        InferenceGate(),
        transport=httpx.MockTransport(handle),
        poll_interval_seconds=0.001,
    )

    async def run() -> None:
        with pytest.raises(OllamaProtocolError, match="before completion"):
            await client.generate("Create a draft.", num_ctx=4096, num_predict=32)
        await client.aclose()

    asyncio.run(run())


def test_client_rejects_invalid_limits() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        OllamaClient(InferenceGate(), unload_timeout_seconds=0)

    client = OllamaClient(InferenceGate())

    async def run() -> None:
        with pytest.raises(ValueError, match="non-empty prompt"):
            await client.generate(" ", num_ctx=4096, num_predict=32)
        with pytest.raises(ValueError, match="limits must be positive"):
            await client.generate("Draft.", num_ctx=0, num_predict=32)
        with pytest.raises(ValueError, match="finite and non-negative"):
            await client.generate(
                "Draft.", num_ctx=4096, num_predict=32, temperature=float("nan")
            )
        await client.aclose()

    asyncio.run(run())
