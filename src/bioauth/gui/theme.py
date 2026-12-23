"""Design tokens, the style sheet built from them, and light/dark following the system."""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFontInfo, QPalette
from PySide6.QtWidgets import QApplication


@dataclass(frozen=True)
class Palette:
    """Colours as `#rrggbb`. Text roles meet WCAG AA on the backgrounds they are used on."""

    window: str
    surface: str
    surface_alt: str
    border: str  # decorative separators
    border_strong: str  # control outlines, at least 3:1
    text: str
    text_muted: str
    accent: str
    accent_hover: str
    on_accent: str
    success: str
    success_bg: str
    warn: str
    warn_bg: str
    danger: str
    danger_bg: str
    on_danger: str


LIGHT = Palette(
    window="#f3f4f7",
    surface="#ffffff",
    surface_alt="#e9ebf0",
    border="#d9dce3",
    border_strong="#767d8c",
    text="#1b1f27",
    text_muted="#545c6b",
    accent="#2d5bc8",
    accent_hover="#244aa6",
    on_accent="#ffffff",
    success="#146c3b",
    success_bg="#def2e5",
    warn="#855000",
    warn_bg="#fbeed3",
    danger="#b3261e",
    danger_bg="#fbe5e3",
    on_danger="#ffffff",
)

DARK = Palette(
    window="#14161b",
    surface="#1d2027",
    surface_alt="#282c36",
    border="#343a46",
    border_strong="#737b8c",
    text="#eceef2",
    text_muted="#a8afbd",
    accent="#8aabff",
    accent_hover="#a8c1ff",
    on_accent="#0c142b",
    success="#4ade80",
    success_bg="#163021",
    warn="#fbbf24",
    warn_bg="#33270d",
    danger="#ff8f85",
    danger_bg="#3b1d1b",
    on_danger="#2b0906",
)


@dataclass(frozen=True)
class Spacing:
    xs: int
    s: int
    m: int
    l: int  # noqa: E741
    xl: int


@dataclass(frozen=True)
class Radius:
    s: int
    m: int
    l: int  # noqa: E741


@dataclass(frozen=True)
class TypeScale:
    """Font sizes in device-independent pixels."""

    caption: int
    body: int
    title: int
    heading: int


@dataclass(frozen=True)
class Metrics:
    spacing: Spacing
    radius: Radius
    type: TypeScale

    @classmethod
    def from_font_px(cls, px: int) -> Metrics:
        """All sizes follow the system font size."""

        def n(factor: float) -> int:
            return max(1, round(px * factor))

        return cls(
            Spacing(n(0.25), n(0.5), n(0.75), n(1.0), n(1.5)),
            Radius(n(0.3), n(0.5), n(0.75)),
            TypeScale(n(0.9), px, n(1.15), n(1.5)),
        )


@dataclass(frozen=True)
class Theme:
    palette: Palette
    metrics: Metrics
    dark: bool


_current = Theme(LIGHT, Metrics.from_font_px(14), False)
_system_dark: dict[int, bool] = {}  # per application, read before our palette replaces the system one


def current_theme() -> Theme:
    """The applied theme. Custom widgets read it when painting; `apply_theme` repaints them."""
    return _current


def build_qss(p: Palette, m: Metrics) -> str:
    s, r, t = m.spacing, m.radius, m.type
    # Spin boxes and combo boxes are left to Fusion and the QPalette: styling their frame drops the arrows.
    return f"""
QToolTip {{ color: {p.text}; background: {p.surface};
    border: 1px solid {p.border_strong}; padding: {s.xs}px; }}
QLabel[role="heading"] {{ font-size: {t.heading}px; font-weight: 600; }}
QLabel[role="title"] {{ font-size: {t.title}px; font-weight: 600; }}
QLabel[role="caption"] {{ font-size: {t.caption}px; color: {p.text_muted}; }}
QLabel[role="error"] {{ font-size: {t.caption}px; color: {p.danger}; }}
QFrame[role="card"] {{ background: {p.surface}; border: 1px solid {p.border}; border-radius: {r.l}px; }}

QPushButton {{ padding: {s.s}px {s.l}px; border-radius: {r.m}px; border: 2px solid {p.border_strong};
    background: {p.surface}; color: {p.text}; }}
QPushButton:hover {{ background: {p.surface_alt}; }}
QPushButton:focus {{ border-color: {p.accent}; }}
QPushButton[variant="primary"] {{ background: {p.accent}; color: {p.on_accent}; border-color: {p.accent};
    font-weight: 600; }}
QPushButton[variant="primary"]:hover {{ background: {p.accent_hover}; border-color: {p.accent_hover}; }}
QPushButton[variant="primary"]:focus {{ border-color: {p.text}; }}
QPushButton[variant="danger"] {{ color: {p.danger}; border-color: {p.danger}; }}
QPushButton[variant="danger"]:hover {{ background: {p.danger}; color: {p.on_danger}; }}
QPushButton[variant="danger"]:focus {{ border-color: {p.text}; }}
QPushButton:disabled, QPushButton[variant="primary"]:disabled, QPushButton[variant="danger"]:disabled {{
    background: {p.surface_alt}; color: {p.text_muted}; border: 2px solid {p.border}; }}

QLabel[pill] {{ font-size: {t.caption}px; font-weight: 600; padding: {s.xs}px {s.m}px;
    border-radius: {r.m}px; }}
QLabel[pill="neutral"] {{ background: {p.surface_alt}; color: {p.text}; }}
QLabel[pill="ok"] {{ background: {p.success_bg}; color: {p.success}; }}
QLabel[pill="warn"] {{ background: {p.warn_bg}; color: {p.warn}; }}
QLabel[pill="error"] {{ background: {p.danger_bg}; color: {p.danger}; }}

QProgressBar {{ background: {p.surface_alt}; border: none; border-radius: {s.xs}px; max-height: {s.s}px; }}
QProgressBar::chunk {{ background: {p.accent}; border-radius: {s.xs}px; }}

QPlainTextEdit {{ background: {p.surface}; color: {p.text}; border: 2px solid {p.border};
    border-radius: {r.m}px; padding: {s.xs}px; }}
QPlainTextEdit:focus {{ border-color: {p.accent}; }}

QTabBar {{ qproperty-drawBase: 0; }}
QTabWidget::pane {{ border: none; border-top: 1px solid {p.border}; }}
QTabBar::tab {{ background: transparent; color: {p.text_muted}; padding: {s.s}px {s.m}px;
    border: 2px solid transparent; border-bottom: 3px solid transparent; }}
QTabBar::tab:hover {{ color: {p.text}; }}
QTabBar::tab:selected {{ color: {p.text}; border-bottom-color: {p.accent}; }}
QTabBar::tab:selected:focus {{ border: 2px solid {p.accent}; border-bottom-width: 3px; }}
"""


def _qpalette(p: Palette) -> QPalette:
    roles = QPalette.ColorRole
    pal = QPalette()
    for role, colour in (
        (roles.Window, p.window),
        (roles.WindowText, p.text),
        (roles.Base, p.surface),
        (roles.AlternateBase, p.surface_alt),
        (roles.Text, p.text),
        (roles.PlaceholderText, p.text_muted),
        (roles.Button, p.surface_alt),
        (roles.ButtonText, p.text),
        (roles.ToolTipBase, p.surface),
        (roles.ToolTipText, p.text),
        (roles.Highlight, p.accent),
        (roles.HighlightedText, p.on_accent),
        (roles.Link, p.accent),
        (roles.Accent, p.accent),
    ):
        pal.setColor(role, QColor(colour))
    for role in (roles.WindowText, roles.Text, roles.ButtonText):
        pal.setColor(QPalette.ColorGroup.Disabled, role, QColor(p.text_muted))
    return pal


def _is_dark(app: QApplication) -> bool:
    scheme = app.styleHints().colorScheme()
    if scheme == Qt.ColorScheme.Unknown:
        return _system_dark[id(app)]
    return scheme == Qt.ColorScheme.Dark


def _restyle(app: QApplication) -> None:
    global _current
    dark = _is_dark(app)
    px = QFontInfo(app.font()).pixelSize()
    _current = Theme(DARK if dark else LIGHT, Metrics.from_font_px(px), dark)
    app.setPalette(_qpalette(_current.palette))
    app.setStyleSheet(build_qss(_current.palette, _current.metrics))


def apply_theme(app: QApplication) -> None:
    """Style the application and keep following the system colour scheme."""
    if id(app) not in _system_dark:
        _system_dark[id(app)] = app.palette().color(QPalette.ColorRole.Window).lightness() < 128
        app.styleHints().colorSchemeChanged.connect(lambda _scheme: _restyle(app))
    app.setStyle("Fusion")
    _restyle(app)
