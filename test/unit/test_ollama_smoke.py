"""Verify standalone smoke-test model cleanup without a running Ollama service."""

import io
import json
import runpy
import sys
import urllib.request
from pathlib import Path

import pytest

SMOKE_PATH = Path(__file__).resolve().parents[1] / "src/ollama_smoke.py"
MODEL = "qwen3:4b"


class FakeOllama:
    def __init__(
        self, loaded_responses: list[object], *, generation_ok: bool = True
    ) -> None:
        self.loaded_responses = iter(loaded_responses)
        self.generation_ok = generation_ok
        self.requests: list[tuple[str, dict[str, object] | None]] = []

    def open(self, request: urllib.request.Request, timeout: int) -> io.BytesIO:
        assert timeout == 120
        data = request.data
        assert data is None or isinstance(data, bytes)
        payload = json.loads(data) if data is not None else None
        path = request.selector
        self.requests.append((path, payload))
        if path == "/api/tags":
            result: object = {
                "models": [{"name": MODEL, "digest": "digest", "size": 1}]
            }
        elif path == "/api/show":
            result = {"details": {"quantization_level": "Q4_K_M"}}
        elif path == "/api/generate" and payload is not None:
            if payload.get("keep_alive") == 0:
                result = {"done": True}
            else:
                result = {
                    "done": self.generation_ok,
                    "response": '{"ready": true}',
                    "done_reason": "stop",
                }
        elif path == "/api/ps":
            result = next(self.loaded_responses)
        elif path == "/api/version":
            result = {"version": "test"}
        else:
            raise AssertionError(f"Unexpected request: {path}")
        return io.BytesIO(json.dumps(result).encode())


def _run_smoke(
    monkeypatch: pytest.MonkeyPatch, server: FakeOllama, *options: str
) -> None:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(SMOKE_PATH),
            MODEL,
            "sha256:digest",
            "65536",
            "16",
            "0",
            "5m",
            "false",
            "json",
            *options,
        ],
    )
    monkeypatch.setattr(urllib.request, "urlopen", server.open)
    monkeypatch.setattr("time.sleep", lambda _seconds: None)
    runpy.run_path(str(SMOKE_PATH))


def test_smoke_unloads_and_waits_for_release(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    server = FakeOllama(
        [{"models": [{"model": MODEL}]}, {"models": [{"name": "other"}]}]
    )

    _run_smoke(monkeypatch, server)

    assert ("/api/generate", {"model": MODEL, "keep_alive": 0}) in server.requests
    assert sum(path == "/api/ps" for path, _ in server.requests) == 2
    assert json.loads(capsys.readouterr().out)["model_unloaded"] is True


def test_smoke_unloads_even_when_generation_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = FakeOllama([{"models": []}], generation_ok=False)

    with pytest.raises(SystemExit, match="did not complete"):
        _run_smoke(monkeypatch, server)

    assert ("/api/generate", {"model": MODEL, "keep_alive": 0}) in server.requests
    assert any(path == "/api/ps" for path, _ in server.requests)


@pytest.mark.parametrize(
    "response",
    [
        {"models": None},
        {"models": [{}]},
        {"models": ["invalid"]},
        {"models": [{"name": ""}]},
        {"models": [{"name": "other", "model": None}]},
    ],
)
def test_smoke_rejects_malformed_loaded_models(
    monkeypatch: pytest.MonkeyPatch, response: object
) -> None:
    server = FakeOllama([response])

    with pytest.raises(SystemExit, match="invalid loaded model"):
        _run_smoke(monkeypatch, server)


def test_smoke_can_keep_model_for_inspection(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    server = FakeOllama([])

    _run_smoke(monkeypatch, server, "--keep-loaded-for-inspection")

    assert ("/api/generate", {"model": MODEL, "keep_alive": 0}) not in server.requests
    assert not any(path == "/api/ps" for path, _ in server.requests)
    assert json.loads(capsys.readouterr().out)["model_unloaded"] is False
