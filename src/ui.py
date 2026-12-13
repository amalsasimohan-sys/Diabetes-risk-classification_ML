"""Visual identity: page CSS plus small reusable layout components."""

import streamlit as st

from src.config import COLORS

FONT_IMPORT = "https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap"

CSS = f"""
<style>
@import url('{FONT_IMPORT}');

:root {{
  --ink: {COLORS["ink"]};
  --muted: {COLORS["muted"]};
  --primary: {COLORS["primary"]};
  --accent: {COLORS["accent"]};
  --line: {COLORS["grid"]};
  --canvas: {COLORS["canvas"]};
  --surface: {COLORS["surface"]};
}}

html, body, [class*="css"], .stApp {{
  font-family: 'Inter', -apple-system, 'Helvetica Neue', sans-serif;
}}

.stApp {{ background: var(--canvas); }}

.block-container {{
  padding-top: 2.2rem;
  padding-bottom: 3.5rem;
  max-width: 1180px;
}}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] {{
  background: var(--surface);
  border-right: 1px solid var(--line);
}}
[data-testid="stSidebar"] .block-container {{ padding-top: 1.6rem; }}

.brand {{
  display: flex;
  align-items: center;
  gap: 0.6rem;
  margin-bottom: 0.35rem;
}}
.brand-mark {{
  width: 34px; height: 34px; border-radius: 10px;
  background: linear-gradient(140deg, #0F766E 0%, #115E59 100%);
  display: flex; align-items: center; justify-content: center;
  color: #fff; font-weight: 700; font-size: 15px; letter-spacing: -0.02em;
}}
.brand-name {{ font-weight: 700; font-size: 0.98rem; color: var(--ink); letter-spacing: -0.01em; }}
.brand-sub {{ font-size: 0.72rem; color: var(--muted); margin-top: -0.15rem; }}

/* ---------- page hero ---------- */
.hero {{
  border: 1px solid var(--line);
  background: var(--surface);
  border-radius: 16px;
  padding: 1.45rem 1.6rem;
  margin-bottom: 1.35rem;
  position: relative;
  overflow: hidden;
}}
.hero::after {{
  content: "";
  position: absolute;
  inset: 0 auto 0 0;
  width: 5px;
  background: linear-gradient(180deg, var(--primary), {COLORS["negative"]});
}}
.hero-eyebrow {{
  text-transform: uppercase;
  letter-spacing: 0.13em;
  font-size: 0.66rem;
  font-weight: 600;
  color: var(--primary);
  margin-bottom: 0.35rem;
}}
.hero-title {{
  font-family: inherit;
  font-size: 1.55rem;
  font-weight: 700;
  letter-spacing: -0.025em;
  color: var(--ink);
  line-height: 1.25;
  margin: 0;
  padding: 0;
}}
.hero-sub {{
  color: var(--muted);
  font-size: 0.9rem;
  line-height: 1.5;
  margin-top: 0.45rem;
  max-width: 62ch;
}}

/* ---------- KPI cards ---------- */
.kpi {{
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: 0.9rem 1rem;
  height: 100%;
}}
.kpi-label {{
  font-size: 0.63rem;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: var(--muted);
  font-weight: 600;
  line-height: 1.3;
}}
.kpi-value {{
  font-size: clamp(1.2rem, 1.02rem + 0.5vw, 1.5rem);
  font-weight: 700;
  color: var(--ink);
  letter-spacing: -0.02em;
  line-height: 1.2;
  margin-top: 0.2rem;
  overflow-wrap: anywhere;
}}
.kpi-note {{ font-size: 0.71rem; color: var(--muted); margin-top: 0.15rem; line-height: 1.35; }}

/* ---------- section ---------- */
.section-title {{
  font-size: 1.02rem;
  font-weight: 650;
  color: var(--ink);
  letter-spacing: -0.01em;
  margin: 0.2rem 0 0.1rem 0;
}}
.section-caption {{
  font-size: 0.82rem;
  color: var(--muted);
  margin-bottom: 0.6rem;
  max-width: 78ch;
}}

/* ---------- misc widget polish ---------- */
[data-testid="stMetricValue"] {{ font-size: 1.45rem; letter-spacing: -0.02em; }}
[data-testid="stVerticalBlockBorderWrapper"] {{
  background: var(--surface);
  border-radius: 14px;
}}
.stTabs [data-baseweb="tab-list"] {{ gap: 0.25rem; }}
.stTabs [data-baseweb="tab"] {{
  height: 2.2rem;
  padding: 0 0.85rem;
  border-radius: 8px;
  font-size: 0.86rem;
  font-weight: 500;
}}
.stTabs [aria-selected="true"] {{ background: {COLORS["primary_soft"]}; }}
.stButton > button, .stDownloadButton > button {{
  border-radius: 9px;
  font-weight: 600;
  font-size: 0.86rem;
  border: 1px solid var(--line);
}}
div[data-baseweb="select"] > div {{ border-radius: 9px; }}
[data-testid="stDataFrame"] {{ border-radius: 12px; overflow: hidden; }}
hr {{ border-color: var(--line); }}
#MainMenu, footer, .stAppDeployButton, [data-testid="stToolbarActions"] {{ display: none; }}

[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"] {{
  border-radius: 9px;
  padding: 0.3rem 0.55rem;
  margin: 0.05rem 0;
  font-size: 0.88rem;
}}
[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"]:hover {{
  background: {COLORS["primary_soft"]};
}}
[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"][aria-current="page"] {{
  background: {COLORS["primary_soft"]};
  font-weight: 600;
}}
</style>
"""


def apply_theme() -> None:
    """Inject the stylesheet once per rerun."""
    st.markdown(CSS, unsafe_allow_html=True)


def sidebar_brand() -> None:
    """Logo lockup shown at the top of the sidebar."""
    st.markdown(
        """
        <div class="brand">
          <div class="brand-mark">D</div>
          <div>
            <div class="brand-name">Diabetes Insight</div>
            <div class="brand-sub">risk classification workbench</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def hero(eyebrow: str, title: str, subtitle: str) -> None:
    """Page-level header block."""
    st.markdown(
        f"""
        <div class="hero">
          <div class="hero-eyebrow">{eyebrow}</div>
          <div class="hero-title">{title}</div>
          <div class="hero-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section(title: str, caption: str = "") -> None:
    """Section heading with an optional explanatory line."""
    caption_html = f'<div class="section-caption">{caption}</div>' if caption else ""
    st.markdown(
        f'<div class="section-title">{title}</div>{caption_html}',
        unsafe_allow_html=True,
    )


def kpi_cards(items: list[tuple[str, str, str]]) -> None:
    """Render a row of KPI cards from (label, value, note) triples."""
    columns = st.columns(len(items), gap="small")
    for column, (label, value, note) in zip(columns, items):
        column.markdown(
            f"""
            <div class="kpi">
              <div class="kpi-label">{label}</div>
              <div class="kpi-value">{value}</div>
              <div class="kpi-note">{note}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def show_figure(figure, width: str = "stretch") -> None:
    """Render a matplotlib figure in the page and free its memory."""
    import matplotlib.pyplot as plt

    st.pyplot(figure, width=width)
    plt.close(figure)
