import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from app.core.asr_contract import CPU_DEVICE, CUDA_DEVICE


def copy_development_source() -> Path | None:
    source_value = os.environ.get("MEETSCRIBE_DEV_SOURCE_DIR")
    if source_value is None:
        return None

    source_dir = Path(source_value)
    if not source_dir.is_dir():
        raise ValueError(
            "MEETSCRIBE_DEV_SOURCE_DIR must point to an existing app source directory."
        )

    import_root = Path(tempfile.mkdtemp(prefix="meetscribe-dev-app-"))
    shutil.copytree(
        source_dir,
        import_root / "app",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    return import_root


def check_device(device: str) -> None:
    if device == CPU_DEVICE:
        return
    if device != CUDA_DEVICE:
        raise ValueError("MEETSCRIBE_DEVICE must be 'cuda' or 'cpu'.")

    try:
        subprocess.run(
            ["nvidia-smi", "-L"],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            timeout=10,
        )
    except (
        FileNotFoundError,
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
    ) as exc:
        raise RuntimeError(
            "NVIDIA GPU preflight failed. Check the host driver and NVIDIA Container "
            "Toolkit, or explicitly use the CPU test configuration."
        ) from exc


def main() -> None:
    try:
        check_device(os.environ.get("MEETSCRIBE_DEVICE", ""))
        dev_import_root = copy_development_source()
    except (RuntimeError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        raise SystemExit(1) from exc

    uvicorn_args = [
        "uvicorn",
        "--host",
        "0.0.0.0",
        "--port",
        "8000",
    ]
    if dev_import_root is not None:
        uvicorn_args.extend(["--app-dir", str(dev_import_root)])
    uvicorn_args.append("app.main:app")
    os.execvp("uvicorn", uvicorn_args)


if __name__ == "__main__":
    main()
