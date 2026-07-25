"""Design-token module → global QSS + matplotlib rcParams (from DESIGN.md)."""
from __future__ import annotations

from matplotlib import font_manager

COLORS = {
    "deep_slate": "#0F172A",
    "instrument_gray": "#64748B",
    "signal_blue": "#2563EB",
    "cool_fog": "#F4F5F7",
    "surface": "#FFFFFF",
    "ink": "#0B1220",
    "hairline": "#E5E7EB",
    "live_teal": "#14B8A6",
    "success": "#16A34A",
    "amber": "#B45309",
}

RADIUS = {"sm": 6, "md": 10, "lg": 14, "full": 9999}
SPACING = {"xs": 4, "sm": 8, "md": 16, "lg": 24, "xl": 32}


def amber_style() -> str:
    """Amber advisory box — shared by the small-grid label and PLACEHOLDER banner."""
    return (
        f"color:{COLORS['amber']}; background:#FFFBEB; border:1px solid #FDE68A;"
        " border-radius:8px; padding:6px 8px; font-size:11px;"
    )

def _first_installed_font(*families: str) -> str:
    """Return the first font family available to matplotlib."""
    for family in families:
        try:
            font_manager.findfont(family, fallback_to_default=False)
        except ValueError:
            continue
        return family
    raise RuntimeError(f"none of these font families are available: {families!r}")


FONT_UI = _first_installed_font("Inter", "Segoe UI", "DejaVu Sans")
FONT_MONO = _first_installed_font("JetBrains Mono", "Consolas", "DejaVu Sans Mono")


def build_qss() -> str:
    c = COLORS
    return f"""
    QMainWindow, QDialog {{
        background: {c['cool_fog']};
    }}
    QWidget {{
        color: {c['deep_slate']};
        font-family: "{FONT_UI}";
        font-size: 14px;
    }}
    QLabel {{
        background: transparent;
    }}
    QScrollArea {{
        background: transparent;
        border: none;
    }}
    QScrollArea > QWidget > QWidget {{
        background: transparent;
    }}
    QScrollBar:vertical {{
        background: transparent;
        width: 10px;
        margin: 0;
    }}
    QScrollBar:horizontal {{
        background: transparent;
        height: 10px;
        margin: 0;
    }}
    QScrollBar::handle {{
        background: #CBD5E1;
        border-radius: 5px;
    }}
    QScrollBar::handle:vertical {{
        min-height: 24px;
    }}
    QScrollBar::handle:horizontal {{
        min-width: 24px;
    }}
    QScrollBar::handle:hover {{
        background: #94A3B8;
    }}
    QScrollBar::add-line, QScrollBar::sub-line {{
        width: 0;
        height: 0;
    }}
    QScrollBar::add-page, QScrollBar::sub-page {{
        background: transparent;
    }}
    QFrame#Panel {{
        background: {c['surface']};
        border: 1px solid {c['hairline']};
        border-radius: {RADIUS['lg']}px;
    }}
    QLabel#Eyebrow {{
        color: {c['instrument_gray']};
        font-family: "{FONT_MONO}";
        font-size: 12px;
        letter-spacing: 1px;
    }}
    QLabel#Metric {{
        color: {c['deep_slate']};
        font-size: 32px;
        font-weight: 700;
    }}
    QPushButton {{
        background: {c['surface']};
        border: 1px solid {c['hairline']};
        border-radius: {RADIUS['md']}px;
        padding: 8px 16px;
    }}
    QPushButton:hover {{
        background: #F8FAFC;
        border-color: #CBD5E1;
    }}
    QPushButton:disabled {{
        background: {c['cool_fog']};
        color: #B0B9C6;
        border-color: #EDF0F4;
    }}
    QPushButton#Primary {{
        background: {c['signal_blue']};
        color: {c['surface']};
        border: none;
    }}
    QPushButton#Primary:hover {{
        background: #1D4ED8;
    }}
    QPushButton#Primary:disabled {{
        background: {c['hairline']};
        color: {c['instrument_gray']};
    }}
    QPushButton:focus {{
        border: 2px solid {c['signal_blue']};
    }}
    /* Outline button that sits on the dark Deep-Slate hero. */
    QPushButton#HeroButton {{
        background: rgba(255, 255, 255, 0.08);
        color: #E2E8F0;
        border: 1px solid rgba(255, 255, 255, 0.28);
        border-radius: {RADIUS['md']}px;
        padding: 8px 16px;
    }}
    QPushButton#HeroButton:hover {{
        background: rgba(255, 255, 255, 0.16);
        border-color: rgba(255, 255, 255, 0.45);
    }}
    QPushButton#HeroButton:disabled {{
        background: transparent;
        color: {c['instrument_gray']};
        border-color: rgba(255, 255, 255, 0.12);
    }}
    QLineEdit {{
        background: {c['surface']};
        border: 1px solid {c['hairline']};
        border-radius: {RADIUS['sm']}px;
        padding: 6px 8px;
        min-height: 18px; /* content box; +padding+border = 32px so 14px text never clips */
    }}
    QLineEdit:focus {{
        border: 2px solid {c['signal_blue']};
    }}
    QComboBox {{
        background: {c['surface']};
        border: 1px solid {c['hairline']};
        border-radius: {RADIUS['sm']}px;
        padding: 6px 8px;
        min-height: 18px;
    }}
    QComboBox:focus {{
        border: 2px solid {c['signal_blue']};
    }}
    QComboBox::drop-down {{
        border: none;
        width: 28px;
    }}
    /* The popup does not inherit the light theme from the widget rule — on a
       dark-mode OS it keeps the native dark palette, so style it explicitly. */
    QComboBox QAbstractItemView {{
        background: {c['surface']};
        color: {c['deep_slate']};
        border: 1px solid {c['hairline']};
        selection-background-color: #DBEAFE;
        selection-color: {c['deep_slate']};
        outline: 0;
        padding: 4px;
    }}
    QComboBox QAbstractItemView::item {{
        min-height: 26px;
        padding: 4px 8px;
        border-radius: {RADIUS['sm']}px;
    }}
    QComboBox QAbstractItemView::item:hover {{
        background: #EFF6FF;
        color: {c['deep_slate']};
    }}
    QTableView {{
        background: {c['surface']};
        alternate-background-color: #F8FAFC;
        border: 1px solid {c['hairline']};
        gridline-color: {c['hairline']};
        selection-background-color: #DBEAFE;
        selection-color: {c['deep_slate']};
    }}
    QTableView::item:hover {{
        background: #EFF6FF;
    }}
    QHeaderView::section {{
        background: #F1F5F9;
        color: {c['deep_slate']};
        border: none;
        border-right: 1px solid {c['hairline']};
        border-bottom: 1px solid {c['hairline']};
        padding: 4px 8px;
        font-weight: 600;
        font-size: 12px;
    }}
    QTableCornerButton::section {{
        background: #F1F5F9;
        border: none;
        border-bottom: 1px solid {c['hairline']};
    }}
    QFrame#Hero {{
        background: {c['deep_slate']};
        border-radius: {RADIUS['lg']}px;
        border: none;
    }}
    QLabel#HeroEyebrow {{
        color: #94A3B8;
        font-family: "{FONT_MONO}";
        font-size: 13px;
        letter-spacing: 1px;
    }}
    QLabel#HeroCaption {{
        color: #CBD5E1;
        font-weight: 600;
        font-size: 15px;
    }}
    QLabel#HeroMetric {{
        color: {c['surface']};
        font-size: 40px;
        font-weight: 700;
    }}
    QLabel#HeroUnit {{
        color: #94A3B8;
        font-size: 18px;
        font-weight: 500;
    }}
    QLabel#StatusSaved {{
        color: {c['success']};
        font-weight: 600;
    }}
    """


# Step badge visual states — applied via setStyleSheet directly on the QLabel
# instance since state changes at runtime (not expressible as static QSS).
BADGE_STATES = {
    "idle": f"background:{COLORS['hairline']}; color:{COLORS['instrument_gray']}; border-radius:13px; font-weight:600;",
    "active": f"background:{COLORS['signal_blue']}; color:{COLORS['surface']}; border-radius:13px; font-weight:600;",
    "done": f"background:{COLORS['signal_blue']}; color:{COLORS['surface']}; border-radius:13px; font-weight:600;",
}


def matplotlib_rc() -> dict:
    c = COLORS
    return {
        "figure.facecolor": c["surface"],
        "axes.facecolor": c["surface"],
        "axes.edgecolor": c["hairline"],
        "axes.labelcolor": c["deep_slate"],
        "axes.titlecolor": c["deep_slate"],
        "xtick.color": c["instrument_gray"],
        "ytick.color": c["instrument_gray"],
        "grid.color": c["hairline"],
        "text.color": c["deep_slate"],
        "font.family": FONT_UI,
        "font.size": 9,
    }
