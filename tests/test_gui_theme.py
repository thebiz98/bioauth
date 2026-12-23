from __future__ import annotations

from dataclasses import asdict

import pytest

pytest.importorskip("PySide6")

from bioauth.gui import theme  # noqa: E402

PALETTES = pytest.mark.parametrize("palette", [theme.LIGHT, theme.DARK], ids=["light", "dark"])


def _luminance(colour: str) -> float:
    def channel(i: int) -> float:
        c = int(colour[i : i + 2], 16) / 255
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    return 0.2126 * channel(1) + 0.7152 * channel(3) + 0.0722 * channel(5)


def contrast(a: str, b: str) -> float:
    high, low = sorted((_luminance(a), _luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


@PALETTES
def test_text_contrast_meets_aa(palette: theme.Palette) -> None:
    p = palette
    pairs = [(fg, bg) for fg in (p.text, p.text_muted) for bg in (p.window, p.surface, p.surface_alt)]
    pairs += [(fg, bg) for fg in (p.success, p.warn, p.danger) for bg in (p.window, p.surface)]
    pairs += [(p.success, p.success_bg), (p.warn, p.warn_bg), (p.danger, p.danger_bg)]
    pairs += [(p.on_accent, p.accent), (p.on_accent, p.accent_hover), (p.on_danger, p.danger)]
    low = [(fg, bg, round(contrast(fg, bg), 2)) for fg, bg in pairs if contrast(fg, bg) < 4.5]
    assert not low


@PALETTES
def test_control_outlines_and_focus_ring_are_visible(palette: theme.Palette) -> None:
    for colour in (palette.border_strong, palette.accent):
        for background in (palette.window, palette.surface):
            assert contrast(colour, background) >= 3.0


def test_face_box_label_contrast() -> None:
    from bioauth.gui.camera_view import INK

    assert contrast(INK, theme.DARK.success) >= 4.5
    assert contrast(INK, theme.DARK.warn) >= 4.5


def test_sizes_follow_the_font() -> None:
    small, big = theme.Metrics.from_font_px(12), theme.Metrics.from_font_px(24)
    assert big.type.body == 24
    for group in ("spacing", "radius", "type"):
        for a, b in zip(asdict(small)[group].values(), asdict(big)[group].values(), strict=True):
            assert b > a


def test_apply_theme_follows_the_scheme(qapp, monkeypatch) -> None:
    for dark, palette in ((True, theme.DARK), (False, theme.LIGHT)):
        monkeypatch.setattr(theme, "_is_dark", lambda app, dark=dark: dark)
        theme.apply_theme(qapp)
        assert theme.current_theme().palette is palette
        assert qapp.palette().window().color().name() == palette.window
        assert palette.accent in qapp.styleSheet()
