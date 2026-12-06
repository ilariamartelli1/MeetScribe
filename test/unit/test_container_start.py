"""Verify device preflight, startup errors, and container server launch."""

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from app.container_start import check_device, copy_development_source, main


def test_cpu_mode_does_not_run_gpu_preflight(monkeypatch: pytest.MonkeyPatch) -> None:
    run = Mock()
    monkeypatch.setattr(subprocess, "run", run)

    check_device("cpu")

    run.assert_not_called()


def test_cuda_mode_checks_nvidia_smi(monkeypatch: pytest.MonkeyPatch) -> None:
    run = Mock()
    monkeypatch.setattr(subprocess, "run", run)

    check_device("cuda")

    run.assert_called_once_with(
        ["nvidia-smi", "-L"],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        timeout=10,
    )


@pytest.mark.parametrize(
    "error",
    [
        FileNotFoundError(),
        subprocess.CalledProcessError(1, ["nvidia-smi", "-L"]),
        subprocess.TimeoutExpired(["nvidia-smi", "-L"], 10),
    ],
)
def test_cuda_preflight_errors_are_actionable(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    monkeypatch.setattr(subprocess, "run", Mock(side_effect=error))

    with pytest.raises(RuntimeError, match="NVIDIA GPU preflight failed"):
        check_device("cuda")


@pytest.mark.parametrize("device", ["", "gpu", "CPU"])
def test_invalid_device_is_rejected(device: str) -> None:
    with pytest.raises(ValueError, match="MEETSCRIBE_DEVICE"):
        check_device(device)


def test_main_starts_server_in_cpu_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    execvp = Mock()
    monkeypatch.setenv("MEETSCRIBE_DEVICE", "cpu")
    monkeypatch.delenv("MEETSCRIBE_DEV_SOURCE_DIR", raising=False)
    monkeypatch.setattr("os.execvp", execvp)

    main()

    execvp.assert_called_once_with(
        "uvicorn",
        [
            "uvicorn",
            "--host",
            "0.0.0.0",
            "--port",
            "8000",
            "app.main:app",
        ],
    )


def test_copy_development_source_uses_private_import_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source-app"
    source.mkdir()
    (source / "__init__.py").write_text("", encoding="utf-8")
    (source / "main.py").write_text("value = 1\n", encoding="utf-8")
    pycache = source / "__pycache__"
    pycache.mkdir()
    (pycache / "main.cpython-312.pyc").write_bytes(b"old bytecode")
    import_root = tmp_path / "copied"
    import_root.mkdir()
    monkeypatch.setenv("MEETSCRIBE_DEV_SOURCE_DIR", str(source))
    monkeypatch.setattr(
        "app.container_start.tempfile.mkdtemp",
        Mock(return_value=str(import_root)),
    )

    copied_root = copy_development_source()

    assert copied_root == import_root
    assert (import_root / "app" / "main.py").read_text(
        encoding="utf-8"
    ) == "value = 1\n"
    assert not (import_root / "app" / "__pycache__").exists()


def test_copy_development_source_rejects_missing_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEETSCRIBE_DEV_SOURCE_DIR", str(tmp_path / "missing"))

    with pytest.raises(ValueError, match="existing app source directory"):
        copy_development_source()


def test_main_points_uvicorn_at_copied_development_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    execvp = Mock()
    import_root = tmp_path / "copied"
    import_root.mkdir()
    monkeypatch.setenv("MEETSCRIBE_DEVICE", "cpu")
    monkeypatch.setenv("MEETSCRIBE_DEV_SOURCE_DIR", str(tmp_path / "source"))
    monkeypatch.setattr(
        "app.container_start.copy_development_source", Mock(return_value=import_root)
    )
    monkeypatch.setattr("os.execvp", execvp)

    main()

    execvp.assert_called_once_with(
        "uvicorn",
        [
            "uvicorn",
            "--host",
            "0.0.0.0",
            "--port",
            "8000",
            "--app-dir",
            str(import_root),
            "app.main:app",
        ],
    )


def test_main_exits_when_preflight_fails(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("MEETSCRIBE_DEVICE", raising=False)

    with pytest.raises(SystemExit) as exc_info:
        main()

    assert exc_info.value.code == 1
    assert "MEETSCRIBE_DEVICE" in capsys.readouterr().err


def test_container_start_module_entrypoint_remains_available() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "app.container_start"],
        env={**os.environ, "MEETSCRIBE_DEVICE": "invalid"},
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 1
    assert "MEETSCRIBE_DEVICE" in result.stderr
