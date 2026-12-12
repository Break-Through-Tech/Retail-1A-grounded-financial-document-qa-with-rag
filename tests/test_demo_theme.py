"""Tests for the demo app's theme: palette, bundled fonts and config (Issue #43)."""

from __future__ import annotations

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
DOC = (ROOT / "docs" / "demo_app.md").read_text(encoding="utf-8")
DARK = {"backgroundColor": "#111A24", "secondaryBackgroundColor": "#18232F", "textColor": "#E4E9EF",
        "borderColor": "#2C3A49", "primaryColor": "#2F855A", "linkColor": "#5CC593"}
LIGHT = {"backgroundColor": "#FFFFFF", "secondaryBackgroundColor": "#F1F4F2", "textColor": "#1B232C",
         "borderColor": "#CBD5D0", "primaryColor": "#2F855A", "linkColor": "#23704A"}


def test_config_holds_the_dark_palette_inline():
    theme = CONFIG["theme"]
    assert theme["base"] == "dark"   # a built-in name, not a file path: works from any folder
    assert {k: theme[k] for k in DARK} == DARK


def test_light_backup_command_sets_every_light_color():
    line = next(l for l in DOC.splitlines() if l.strip().startswith("streamlit run app.py --theme.base light"))
    for key, value in LIGHT.items():
        assert f'--theme.{key} "{value}"' in line, key


def test_config_serves_static_fonts_with_a_minimal_toolbar():
    assert CONFIG["server"]["enableStaticServing"] is True
    assert CONFIG["client"]["toolbarMode"] == "minimal"   # "viewer" adds a Stop button that freezes a live answer


def test_every_font_face_points_to_a_bundled_file():
    faces = CONFIG["theme"]["fontFaces"]
    assert {f["family"] for f in faces} == {"IBM Plex Sans", "IBM Plex Serif"}
    for face in faces:
        assert face["url"].startswith("app/static/fonts/")
        assert (ROOT / "static" / "fonts" / face["url"].removeprefix("app/static/fonts/")).is_file(), face["url"]
    assert not any("://" in f["url"] for f in faces)   # nothing fetched from the internet


def test_font_license_is_bundled():
    assert "SIL OPEN FONT LICENSE" in (ROOT / "static" / "fonts" / "OFL.txt").read_text(encoding="utf-8").upper()


def test_streamlit_reads_the_dark_theme(monkeypatch):
    from streamlit import config

    monkeypatch.chdir(ROOT)
    config.get_config_options(force_reparse=True)
    try:
        assert config.get_option("theme.backgroundColor") == DARK["backgroundColor"]
        assert config.get_option("theme.font").startswith("IBM Plex Sans")
    finally:
        config.get_config_options(force_reparse=True)
