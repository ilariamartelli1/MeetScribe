"""Evaluate real local-model window summaries and final reconciliation.

Set MEETSCRIBE_MINUTES_WINDOW_QUALITY_TESTS=1 to run the Docker/GPU evaluation.
"""

import json
import os
import subprocess
import time
import uuid
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SMOKE_PATH = PROJECT_ROOT / "test/src/minutes_window_quality_smoke.py"
REPORT_PREFIX = "MEETSCRIBE_MINUTES_WINDOW_QUALITY_RESULT "
READY_CHECK = (
    "import urllib.request; "
    "urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=2).read(); "
    "urllib.request.urlopen('http://ollama:11434/api/version', timeout=2).read()"
)


def _compose_command(project: str) -> list[str]:
    return [
        "docker",
        "compose",
        "--project-name",
        project,
        "--profile",
        "summary",
        "-f",
        str(PROJECT_ROOT / "compose.yaml"),
        "-f",
        str(PROJECT_ROOT / "compose.ollama-offline.yaml"),
        "-f",
        str(PROJECT_ROOT / "compose.minutes-window-quality.yaml"),
    ]


def _wait_for_services(compose: list[str], env: dict[str, str]) -> None:
    deadline = time.monotonic() + 120
    last_error = ""
    while time.monotonic() < deadline:
        ready = subprocess.run(
            [*compose, "exec", "-T", "app", "python", "-c", READY_CHECK],
            cwd=PROJECT_ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if ready.returncode == 0:
            return
        last_error = ready.stderr
        time.sleep(0.5)
    pytest.fail(f"The offline app/Ollama stack did not become ready: {last_error}")


def _parse_report(stdout: str) -> dict[str, object]:
    for line in reversed(stdout.splitlines()):
        if line.startswith(REPORT_PREFIX):
            report: object = json.loads(line.removeprefix(REPORT_PREFIX))
            if isinstance(report, dict):
                return report
    raise RuntimeError("The synthetic minutes test returned no quality report.")


@pytest.mark.skipif(
    os.environ.get("MEETSCRIBE_MINUTES_WINDOW_QUALITY_TESTS") != "1",
    reason=(
        "Set MEETSCRIBE_MINUTES_WINDOW_QUALITY_TESTS=1 to run the offline GPU "
        "window-quality test."
    ),
)
def test_real_model_three_hour_window_summaries_and_final_reconciliation() -> None:
    project = f"meetscribe-window-quality-{uuid.uuid4().hex[:12]}"
    env = os.environ.copy()
    compose = _compose_command(project)
    try:
        subprocess.run(
            [*compose, "up", "--no-build", "-d", "app", "ollama"],
            cwd=PROJECT_ROOT,
            env=env,
            check=True,
            capture_output=True,
            text=True,
            timeout=1200,
        )
        _wait_for_services(compose, env)
        result = subprocess.run(
            [*compose, "exec", "-T", "app", "python", "-"],
            cwd=PROJECT_ROOT,
            env=env,
            input=SMOKE_PATH.read_text(encoding="utf-8"),
            capture_output=True,
            text=True,
            timeout=2400,
        )
        if result.stdout:
            print(result.stdout, end="")
        assert result.returncode == 0, (
            "Real synthetic three-hour minutes evaluation failed:\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
        report = _parse_report(result.stdout)
        assert report.get("fixture") == "synthetic continuous 3-hour English transcript"
        assert report.get("source_duration_seconds") == 3 * 60 * 60
        assert report.get("source_segment_count") == 90
        source_word_count = report.get("source_word_count")
        assert isinstance(source_word_count, int) and source_word_count > 18_000
        window_summaries = report.get("window_summaries")
        assert isinstance(window_summaries, list)
        assert len(window_summaries) >= 2
        assert isinstance(report.get("final_summary"), str)
        checks = report.get("quality_checks")
        assert isinstance(checks, dict) and checks
        assert all(value is True for value in checks.values()), report
    finally:
        subprocess.run(
            [*compose, "down", "--remove-orphans"],
            cwd=PROJECT_ROOT,
            env=env,
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
