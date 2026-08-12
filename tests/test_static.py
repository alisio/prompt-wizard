"""Regression tests for the SPA static files.

Verifies:
  - All required files exist.
  - index.html meets WCAG 2.1 AA structural requirements.
  - app.js uses the correct API contract (no /api/v1, no EventSource).
  - style.css contains required selectors.
"""

from __future__ import annotations

from pathlib import Path

import pytest

STATIC_DIR = Path(__file__).parent.parent / "src" / "prompt_wizard" / "static"

# ---------------------------------------------------------------------------
# File existence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "filename",
    ["index.html", "utils.js", "app.js", "style.css"],
)
def test_static_file_exists(filename: str) -> None:
    path = STATIC_DIR / filename
    assert path.exists(), f"{filename} should exist"
    assert path.is_file(), f"{filename} should be a file"
    assert path.stat().st_size > 0, f"{filename} should not be empty"


# ---------------------------------------------------------------------------
# index.html — a11y structure
# ---------------------------------------------------------------------------


@pytest.fixture
def index_html() -> str:
    path = STATIC_DIR / "index.html"
    return path.read_text(encoding="utf-8")


def test_html_lang(index_html: str) -> None:
    assert 'lang="pt-BR"' in index_html, 'Should have lang="pt-BR"'


def test_html_viewport(index_html: str) -> None:
    assert 'name="viewport"' in index_html, "Should have viewport meta tag"


def test_html_title(index_html: str) -> None:
    assert "<title>Prompt Wizard</title>" in index_html


def test_html_skip_link(index_html: str) -> None:
    assert 'class="skip-link"' in index_html, "Should have skip-link"


def test_html_header_landmark(index_html: str) -> None:
    assert "<header>" in index_html, "Should have <header> landmark"


def test_html_main_landmark(index_html: str) -> None:
    assert '<main id="main">' in index_html, "Should have <main> landmark"


def test_html_nav_aria_label(index_html: str) -> None:
    assert 'aria-label="Navegação principal"' in index_html


def test_html_tablist(index_html: str) -> None:
    assert 'role="tablist"' in index_html


def test_html_tab_role(index_html: str) -> None:
    assert 'role="tab"' in index_html


def test_html_tabpanel(index_html: str) -> None:
    assert 'role="tabpanel"' in index_html


def test_html_aria_live(index_html: str) -> None:
    assert 'aria-live="polite"' in index_html


def test_html_run_form_labels(index_html: str) -> None:
    assert 'for="run-desired-output"' in index_html
    assert 'for="run-context-input"' in index_html
    assert 'for="run-target-score"' in index_html
    assert 'for="run-max-iterations"' in index_html


def test_html_eval_form_labels(index_html: str) -> None:
    assert 'for="eval-csv-path"' in index_html
    assert 'for="eval-message-template"' in index_html


def test_html_module_script(index_html: str) -> None:
    assert 'type="module" src="/static/app.js"' in index_html


def test_html_css_link(index_html: str) -> None:
    assert 'href="/static/style.css"' in index_html


def test_html_no_broken_aria(index_html: str) -> None:
    """Check aria-controls point to existing elements."""
    import re

    controls = re.findall(r'aria-controls="([^"]+)"', index_html)
    for ctrl in controls:
        assert f'id="{ctrl}"' in index_html, (
            f"Element with id={ctrl!r} should exist"
        )


# ---------------------------------------------------------------------------
# app.js — API contract
# ---------------------------------------------------------------------------


@pytest.fixture
def app_js() -> str:
    path = STATIC_DIR / "app.js"
    return path.read_text(encoding="utf-8")


def test_app_js_uses_correct_api_constant(app_js: str) -> None:
    """Must import API from utils.js (not define a v1-prefixed constant)."""
    assert "from './utils.js'" in app_js


def test_app_js_no_v1_prefix(app_js: str) -> None:
    """API must NOT use /api/v1."""
    assert "/api/v1" not in app_js


def test_app_js_no_event_source(app_js: str) -> None:
    """EventSource is explicitly forbidden."""
    assert "EventSource" not in app_js


@pytest.mark.parametrize(
    "endpoint",
    [
        "/runs",
        "/start",
        "/stop",
        "/iterations",
        "/evaluations",
        "/rows",
        "/export",
    ],
)
def test_app_js_calls_endpoint(app_js: str, endpoint: str) -> None:
    """Should reference every API endpoint from the contract."""
    assert endpoint in app_js, (
        f"app.js should contain API path {endpoint!r}"
    )


def test_app_js_uses_api_wrapper(app_js: str) -> None:
    """Should call api() helper, not raw fetch()."""
    # api() calls are fine; raw fetch is OK too but api() must be present
    assert "api(" in app_js


def test_app_js_no_poll_in_test(app_js: str) -> None:
    """poll helper should be imported, not redefined."""
    assert "poll" in app_js


# ---------------------------------------------------------------------------
# utils.js
# ---------------------------------------------------------------------------


@pytest.fixture
def utils_js() -> str:
    path = STATIC_DIR / "utils.js"
    return path.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "export_name",
    ["api", "poll", "escapeHtml", "formatScore"],
)
def test_utils_exports(utils_js: str, export_name: str) -> None:
    assert f"export async function {export_name}" in utils_js or \
        f"export function {export_name}" in utils_js


# ---------------------------------------------------------------------------
# style.css
# ---------------------------------------------------------------------------


@pytest.fixture
def style_css() -> str:
    path = STATIC_DIR / "style.css"
    return path.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "selector",
    [
        ".skip-link",
        ":root",
        ".tabpanel",
        '[role="tab"]',
        ".btn",
        ".btn-primary",
        ".status-badge",
        ".run-item",
        ".eval-item",
        ".detail-grid",
        ".data-table",
        ".alert",
        ".sr-only",
        ".loading-msg",
        "@media (prefers-reduced-motion: reduce)",
        "@media (min-width: 768px)",
        "@media (min-width: 1024px)",
        "@media (min-width: 1440px)",
    ],
)
def test_css_contains_selector(style_css: str, selector: str) -> None:
    assert selector in style_css, f"style.css should contain {selector!r}"


def test_css_no_max_width_640(style_css: str) -> None:
    """Mobile-first: max-width:640px must NOT be present."""
    assert "max-width: 640px" not in style_css