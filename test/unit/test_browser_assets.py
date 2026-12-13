"""Verify local browser assets and restrictive response headers."""

import re

from fastapi.testclient import TestClient

from app.main import app


def test_browser_assets_are_local_and_not_cached() -> None:
    client = TestClient(app, base_url="http://localhost")
    for path in ("/", "/transcript-download"):
        response = client.get(path)
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/html")
        assert response.headers["cache-control"] == "no-store"
        assert response.headers["x-content-type-options"] == "nosniff"
        csp = response.headers["content-security-policy"]
        assert "default-src 'none'" in csp
        assert "script-src 'self'" in csp
        assert "frame-ancestors 'none'" in csp
        assert client.get(path, headers={"host": "evil.example"}).status_code == 403

    page = client.get("/")
    asset_paths = re.findall(r'(?:src|href)="(/static/[^"]+)"', page.text)
    assert any(path.endswith(".js") for path in asset_paths)
    assert any(path.endswith(".css") for path in asset_paths)
    for path in asset_paths:
        response = client.get(path)
        assert response.status_code == 200
        assert response.headers["content-type"].startswith(
            "text/javascript" if path.endswith(".js") else "text/css"
        )
        assert response.headers["cache-control"] == "no-store"
        assert response.headers["x-content-type-options"] == "nosniff"
        assert "script-src 'self'" in response.headers["content-security-policy"]
        assert client.get(path, headers={"host": "evil.example"}).status_code == 403


def test_unlisted_static_files_are_not_served() -> None:
    client = TestClient(app, base_url="http://localhost")
    assert client.get("/static/unknown.js").status_code == 404


def test_front_page_does_not_render_transcript_content() -> None:
    client = TestClient(app, base_url="http://localhost")
    response = client.get("/")

    assert response.status_code == 200
    assert 'id="segments"' not in response.text
    assert 'id="transcript"' not in response.text
    assert '<div id="root"></div>' in response.text


def test_transcript_download_page_never_displays_transcript_content() -> None:
    client = TestClient(app, base_url="http://localhost")
    response = client.get(
        "/transcript-download?job_id=0123456789abcdef0123456789abcdef"
    )

    assert response.status_code == 200
    assert '<div id="root"></div>' in response.text
    assert "segment-" not in response.text
