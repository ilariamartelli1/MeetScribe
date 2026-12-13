import os
import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    ("selection", "expected"),
    [
        ("qwen3:4b", "qwen3:4b summary_model.toml 65536"),
        ("gemma4:e2b", "gemma4:e2b gemma4_model.toml 32768"),
    ],
)
def test_summary_model_selects_matching_manifest_and_budget(
    selection: str, expected: str
) -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from app.adapters.ollama_client import MODEL_NAME, OLLAMA_MANIFEST_PATH; "
            "from app.adapters.ollama_minutes import DEFAULT_MINUTES_EXTRACTION_BUDGET; "
            "print(MODEL_NAME, OLLAMA_MANIFEST_PATH.name, "
            "DEFAULT_MINUTES_EXTRACTION_BUDGET.context_size)",
        ],
        env={**os.environ, "MEETSCRIBE_SUMMARY_MODEL": selection},
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == expected


@pytest.mark.parametrize(
    "selection",
    ["unapproved:latest", "gemma4:e2b-it-qat"],
)
def test_unknown_summary_model_is_rejected(selection: str) -> None:
    result = subprocess.run(
        [sys.executable, "-c", "import app.adapters.ollama_client"],
        env={**os.environ, "MEETSCRIBE_SUMMARY_MODEL": selection},
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "Unsupported summary model" in result.stderr
