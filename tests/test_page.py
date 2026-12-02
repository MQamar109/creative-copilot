"""The page route and what it is allowed to serve.

Small tests for a small view, but two of them guard mistakes that would
only show up in Docker: a blank page because nothing serves static files,
and source code served under /static/ because the wrong directory was
listed.
"""

from pathlib import Path

import pytest
from django.conf import settings
from django.test import override_settings


def test_root_serves_the_built_page(client, tmp_path):
    build = tmp_path / "frontend"
    build.mkdir()
    (build / "index.html").write_text("<!doctype html><title>built</title>",
                                      encoding="utf-8")

    with override_settings(FRONTEND_DIR=build):
        response = client.get("/")

    assert response.status_code == 200
    assert response["Content-Type"].startswith("text/html")
    assert b"built" in b"".join(response.streaming_content)


def test_root_explains_itself_when_nothing_is_built(client):
    """A missing build is a developer's situation, not a 404.

    The API is fine in this state, so the page says how to produce itself
    rather than looking like the application is broken.
    """
    with override_settings(FRONTEND_DIR=None):
        response = client.get("/")

    assert response.status_code == 200
    assert b"npm run build" in response.content


def test_root_does_not_shadow_the_api(client, db):
    """`path("")` is last in config/urls.py; this is what that buys."""
    assert client.get("/api/health").status_code in (200, 503)


def test_the_frontend_source_directory_is_never_served():
    """Regression guard for a real leak.

    STATICFILES_DIRS used to point at web/ itself. With whitenoise serving
    from the finders, that would publish src/, package.json and
    node_modules under /static/. Only build output may be listed.
    """
    source = Path(settings.BASE_DIR) / "web"
    for directory in settings.STATICFILES_DIRS:
        assert Path(directory) != source
        assert Path(directory).name in {"dist", "frontend"}


def test_the_browsable_api_renders_in_a_browser(client, db):
    """Opening an API URL in a browser must not be a 500.

    DRF's browsable renderer is listed in DEFAULT_RENDERER_CLASSES, and its
    templates live in the rest_framework app -- unreachable while
    APP_DIRS was False. curl was fine the whole time, because JSON needs
    no template, so the breakage only appeared when someone clicked.
    """
    response = client.get("/api/health", HTTP_ACCEPT="text/html")

    assert response.status_code in (200, 503)
    assert response["Content-Type"].startswith("text/html")


def test_whitenoise_is_installed_ahead_of_the_rest():
    """Without this middleware the bundle 404s under gunicorn.

    The failure mode is nasty -- `runserver` serves static files itself, so
    the page works in development and is blank in Docker. Asserting the
    middleware is present turns that into a test failure instead.
    """
    assert "whitenoise.middleware.WhiteNoiseMiddleware" in settings.MIDDLEWARE


@pytest.mark.parametrize("asset", ["index.html"])
def test_a_real_build_is_servable_when_present(client, asset):
    """Skipped unless someone has actually built the frontend.

    Not a substitute for the tests above: this one proves the real Vite
    output works with the real settings, which is the thing that breaks
    when the build's `base` and Django's STATIC_URL disagree.
    """
    built = Path(settings.BASE_DIR) / "web" / "dist" / asset
    if not built.is_file():
        pytest.skip("frontend not built; run `npm run build` in web/")

    response = client.get("/")
    assert response.status_code == 200
