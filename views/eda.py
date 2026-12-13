"""Exploratory analysis: distributions, categorical splits and correlations."""

import streamlit as st

from src import charts, ui
from src.config import CATEGORICAL_FEATURES, FEATURE_NOTES, NUMERIC_FEATURES, TARGET_COL
from src.services import get_dataset
from src.ui import show_figure


def render() -> None:
    bundle = get_dataset()
    clean = bundle.clean

    ui.hero(
        "Exploratory analysis",
        "Where the signal actually lives",
        "Switch between features to see how the cohort distributes, how the outcome splits "
        "across categories and how strongly each variable tracks the label.",
    )

    ui.section(
        "Single feature",
        "Density of each feature by outcome, plus the spread of both groups.",
    )
    feature = st.selectbox(
        "Feature",
        options=NUMERIC_FEATURES,
        index=NUMERIC_FEATURES.index("glucose"),
        format_func=lambda name: name.replace("_", " ").title(),
        help="Every numeric feature in the dataset is available here.",
    )
    st.caption(FEATURE_NOTES.get(feature, ""))

    left, right = st.columns([1.6, 1], gap="large")
    with left:
        show_figure(charts.feature_histogram(clean, feature))
    with right:
        show_figure(charts.box_by_outcome(clean, feature))

    st.write("")
    ui.section(
        "Risk curve",
        "Share of patients with diabetes across ten equal-sized buckets of the chosen feature.",
    )
    show_figure(charts.risk_curve(clean, feature))

    st.write("")
    ui.section(
        "Categorical splits",
        "For gender and activity level the bars show outcome mix within each group.",
    )
    for column, feature_name in zip(st.columns(2, gap="large"), CATEGORICAL_FEATURES):
        with column:
            show_figure(charts.category_split(clean, feature_name))

    st.write("")
    ui.section(
        "Correlation structure",
        "Pearson correlation across numeric features and the label. Strongly correlated pairs "
        "would suggest redundant inputs.",
    )
    # show_figure(charts.correlation_heatmap(clean, NUMERIC_FEATURES + [TARGET_COL]))
    from pathlib import Path

    # Inside render(), under the "Correlation structure" section:
    
    heatmap_path = Path("/Users/amalsasimohan/Desktop/Amal_Sasimohan_B2_Project/ML_Project/views/correlation_heatmap.png")
    if heatmap_path.exists():
        st.image(str(heatmap_path), caption="Correlation Heatmap", use_container_width=True)
    else:
        st.warning("Correlation heatmap image not found.")
