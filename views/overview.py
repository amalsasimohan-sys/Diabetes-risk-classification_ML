"""Landing page: cohort summary, data quality and pipeline overview."""

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

from src import charts, ui
from src.config import FEATURE_COLUMNS, NUMERIC_FEATURES, TARGET_COL, TARGET_LABELS
from src.data_pipeline import outlier_report
from src.modeling import best_model, comparison_table
from src.services import get_dataset, get_results
from src.ui import show_figure

PIPELINE_STEPS = [
    (
        "1 · Clean",
        "Rows outside 1.5×IQR fences are dropped per numeric feature, mirroring the notebook.",
    ),
    (
        "2 · Encode",
        "Gender and activity are one-hot encoded; numeric and binary features are min-max scaled.",
    ),
    (
        "3 · Split",
        "An 80/20 stratified split keeps the diabetes base rate identical in train and test.",
    ),
    (
        "4 · Model",
        "Five classifiers are fitted on the training split and scored once on the held-out data.",
    ),
]


# def _associations(frame: pd.DataFrame) -> pd.DataFrame:
#     """Absolute Pearson correlation of each numeric feature with the target."""
#     correlations = frame[NUMERIC_FEATURES].corrwith(frame[TARGET_COL]).abs()
#     table = correlations.rename("value").reset_index()
#     table.columns = ["feature", "value"]
#     return table.sort_values("value", ascending=False)
def _correlation_figure(frame: pd.DataFrame):
    """Create the feature-correlation heatmap used by the dashboard."""
    columns = [column for column in NUMERIC_FEATURES if column in frame.columns]

    if TARGET_COL in frame.columns:
        columns.append(TARGET_COL)

    numeric_frame = (
        frame[columns]
        .apply(pd.to_numeric, errors="coerce")
        .replace([float("inf"), float("-inf")], pd.NA)
    )

    correlation = numeric_frame.corr()

    labels = {
        column: column.replace("_", " ").title()
        for column in correlation.columns
    }
    correlation = correlation.rename(index=labels, columns=labels)

    figure, axis = plt.subplots(figsize=(11, 8))

    sns.heatmap(
        correlation,
        ax=axis,
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=0.35,
        linecolor="white",
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7},
        cbar_kws={"label": "Pearson correlation"},
    )

    axis.set_title("Correlation matrix", fontsize=14, pad=16)
    axis.tick_params(axis="x", rotation=45)
    axis.tick_params(axis="y", rotation=0)
    figure.tight_layout()

    return figure
def _associations(frame: pd.DataFrame) -> pd.DataFrame:
    """Return feature-to-target correlations in chart-friendly format."""
    result_columns = ["feature", "value"]

    # Keep only columns needed for the correlation calculation.
    available_features = [
        column for column in NUMERIC_FEATURES if column in frame.columns
    ]

    if TARGET_COL not in frame.columns or not available_features:
        return pd.DataFrame(columns=result_columns)

    correlation_frame = frame[available_features + [TARGET_COL]].copy()

    # Correlation requires numeric, finite values.
    for column in correlation_frame.columns:
        correlation_frame[column] = pd.to_numeric(
            correlation_frame[column],
            errors="coerce",
        )

    correlation_frame = correlation_frame.replace(
        [float("inf"), float("-inf")],
        pd.NA,
    ).dropna()

    if correlation_frame.empty:
        return pd.DataFrame(columns=result_columns)

    correlations = (
        correlation_frame[available_features]
        .corrwith(correlation_frame[TARGET_COL])
        .abs()
        .dropna()
        .rename("value")
        .rename_axis("feature")
        .reset_index()
    )

    correlations["value"] = correlations["value"].astype(float)

    return (
        correlations[result_columns]
        .sort_values("value", ascending=False)
        .reset_index(drop=True)
    )


def render() -> None:
    bundle = get_dataset()
    results = get_results()
    clean = bundle.clean

    ui.hero(
        "Diabetes classification study",
        "A model workbench for population-level diabetes risk",
        "Ten thousand patient records, five classifiers and one clean pipeline — "
        "explore the data, compare the models and score an individual case.",
    )

    st.markdown(
        """
        <style>
        .kpi {
            min-height: 145px;
            padding: 1.5rem 1.4rem;
            display: flex;
            flex-direction: column;
            justify-content: center;
            border-radius: 14px;
        }

        .kpi-label {
            font-size: 0.82rem;
            margin-bottom: 0.7rem;
        }

        .kpi-value {
            font-size: 2.25rem !important;
            line-height: 1.1;
            font-weight: 700;
        }

        .kpi-caption {
            font-size: 0.85rem;
            margin-top: 0.65rem;
            line-height: 1.35;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    winner = best_model(results)
    base_rate = float(clean[TARGET_COL].mean())
    ui.kpi_cards(

        [
            ("Patients", f"{len(clean):,}", f"{bundle.dropped_rows:,} rows removed by IQR"),
            ("Features", f"{len(FEATURE_COLUMNS)}", "13 numeric, 2 categorical, 3 flags"),
            ("Base rate", f"{base_rate:.1%}", "diabetes prevalence in cohort"),
            ("Best ROC AUC", f"{winner.roc_auc:.3f}", winner.name),
        ]
    )

    if winner.roc_auc < 0.55:
        st.warning(
            "Read the numbers below as a negative result. No feature in this dataset carries "
            "material signal about the label, so every classifier lands on the 0.5 chance line. "
            "The app is a working study of the notebook's pipeline, not evidence of a predictive model."
        )

    st.write("")
    left, right = st.columns([1, 1.35], gap="large")
    with left:
        ui.section("Outcome balance", "A near-even split makes accuracy a fair headline metric.")
        show_figure(charts.target_balance(clean))
    with right:
        ui.section(
            "Strongest single-feature signals",
            "Absolute correlation of each numeric feature with the diabetes label. All of them "
            "are negligible, which is why no model separates the classes.",
        )
        associations = _associations(clean).head(8)

        if associations.empty:
            st.info("No valid numeric correlation data is available.")
        else:
            show_figure(
                charts.importance_bars(
                    associations,
                    "|correlation| with diabetes",
                )
            )
        

    st.write("")
    ui.section("Data quality", "What the cleaning step changed before any model saw the data.")
    quality = st.columns(3, gap="small")
    with quality[0]:
        st.metric("Rows loaded", f"{len(bundle.raw):,}")
        st.caption(
            f"{int(bundle.raw.isna().sum().sum())} missing values, "
            f"{int(bundle.raw.duplicated().sum())} duplicate rows"
        )
    with quality[1]:
        st.metric("Rows after IQR filtering", f"{len(clean):,}")
        st.caption(f"{len(clean) / len(bundle.raw):.1%} of the original cohort retained")
    with quality[2]:
        train_share = len(bundle.X_train) / len(clean)
        st.metric("Train / test split", f"{train_share:.0%} / {1 - train_share:.0%}")
        st.caption(f"{len(bundle.X_train):,} training rows, {len(bundle.X_test):,} test rows")

    with st.expander("Per-feature outlier fences"):
        report = outlier_report(bundle.raw)
        st.dataframe(
            report,
            hide_index=True,
            column_config={
                "Share": st.column_config.ProgressColumn(
                    "Share outside fences", format="percent", min_value=0.0, max_value=0.1
                ),
                "Lower fence": st.column_config.NumberColumn(format="%.2f"),
                "Upper fence": st.column_config.NumberColumn(format="%.2f"),
            },
        )

    st.write("")
    ui.section("The pipeline", "Same four steps behind every model on the leaderboard.")
    for column, (title, body) in zip(st.columns(4, gap="small"), PIPELINE_STEPS):
        column.markdown(
            f'<div class="kpi"><div class="kpi-label">{title}</div>'
            f'<div style="font-size:0.8rem;color:#5B6B7C;line-height:1.45;margin-top:0.35rem">'
            f"{body}</div></div>",
            unsafe_allow_html=True,
        )

    st.write("")
    ui.section("Cohort leaderboard", "Test-split scores for every model, sorted by accuracy.")
    table = comparison_table(results)
    st.dataframe(
        table,
        hide_index=True,
        column_config={
            column: st.column_config.NumberColumn(format="%.3f")
            for column in table.columns
            if column != "Model"
        },
    )

    st.write("")
    ui.section("Inspect the records", "Cleaned cohort, with the raw file for comparison.")
    clean_tab, raw_tab = st.tabs(["Cleaned cohort", "Raw dataset"])
    with clean_tab:
        st.dataframe(clean.head(200), hide_index=True, height=320)
        st.caption(
            f"Showing 200 of {len(clean):,} rows · label column `{TARGET_COL}` "
            f"(0 = {TARGET_LABELS[0].lower()}, 1 = {TARGET_LABELS[1].lower()})"
        )
    with raw_tab:
        st.dataframe(bundle.raw, hide_index=True, height=320)
        st.caption(f"All {len(bundle.raw):,} rows exactly as delivered, including the row id.")
