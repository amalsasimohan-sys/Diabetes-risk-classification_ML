"""Model comparison, threshold tuning and per-model diagnostics."""

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src import charts, ui
from src.modeling import best_model, comparison_table, feature_importance
from src.services import get_results
from src.ui import show_figure


CHANCE_AUC = 0.55


def _signal_note(best_auc: float) -> None:
    """Say plainly whether the features carry any usable signal."""
    if best_auc >= CHANCE_AUC:
        st.success(
            f"The strongest classifier reaches ROC AUC {best_auc:.3f}, meaningfully above chance."
        )
        return
    st.warning(
        f"No model gets near chance-beating performance: the best ROC AUC is {best_auc:.3f} "
        "against a 0.500 baseline, and accuracy sits at roughly 50%. Every feature in this "
        "dataset is close to independent of the label, so the ranking between models is noise. "
        "The notebook masks this by clipping its comparison chart to a 0.4-0.6 y-range."
    )


def _scores_at(result, threshold: float) -> dict[str, float]:
    """Recompute headline metrics with a custom decision threshold."""
    predicted = (result.y_proba >= threshold).astype(int)
    return {
        "Accuracy": accuracy_score(result.y_true, predicted),
        "Precision": precision_score(result.y_true, predicted, zero_division=0),
        "Recall": recall_score(result.y_true, predicted, zero_division=0),
        "F1": f1_score(result.y_true, predicted, zero_division=0),
    }


def _report_frame(result, threshold: float) -> pd.DataFrame:
    """Classification report as a tidy table at the chosen threshold."""
    predicted = (result.y_proba >= threshold).astype(int)
    matrix = confusion_matrix(result.y_true, predicted, labels=[0, 1])
    precision = precision_score(result.y_true, predicted, zero_division=0)
    recall = recall_score(result.y_true, predicted, zero_division=0)
    return pd.DataFrame(
        [
            {
                "Class": "No diabetes",
                "Support": int(matrix[0].sum()),
                "Predicted": int(matrix[:, 0].sum()),
                "Precision": float(precision_score(result.y_true == 0, predicted == 0)),
                "Recall": float(recall_score(result.y_true == 0, predicted == 0)),
            },
            {
                "Class": "Diabetes",
                "Support": int(matrix[1].sum()),
                "Predicted": int(matrix[:, 1].sum()),
                "Precision": float(precision),
                "Recall": float(recall),
            },
        ]
    )


def render() -> None:
    results = get_results()
    table = comparison_table(results)
    winner = best_model(results)

    ui.hero(
        "Model lab",
        "Five classifiers, one honest test set",
        "Every model shares the same preprocessing and the same 80/20 split, so the "
        "leaderboard reflects the algorithm rather than the pipeline.",
    )

    ui.kpi_cards(
        [
            ("Best accuracy", f"{table['Test accuracy'].max():.3f}", table.loc[0, "Model"]),
            ("Best ROC AUC", f"{winner.roc_auc:.3f}", winner.name),
            ("Widest recall", f"{table['Recall'].max():.3f}", table.loc[table['Recall'].idxmax(), "Model"]),
            ("Test rows", f"{len(winner.y_true):,}", "held out from training"),
        ]
    )

    st.write("")
    _signal_note(winner.roc_auc)
    ui.section("Leaderboard", "Held-out scores, five-fold CV accuracy on the training split included.")
    st.dataframe(
        table,
        hide_index=True,
        column_config={
            column: st.column_config.NumberColumn(format="%.3f")
            for column in table.columns
            if column != "Model"
        },
    )
    st.download_button(
        "Download metrics as CSV",
        data=table.to_csv(index=False).encode("utf-8"),
        file_name="model_comparison.csv",
        mime="text/csv",
    )

    st.write("")
    left, right = st.columns([1.35, 1], gap="large")
    with left:
        ui.section("Headline metrics", "Scores cluster around the 0.5 chance line for every model.")
        show_figure(charts.model_comparison(table))
    with right:
        ui.section("ROC curves", "Area under the curve for each classifier.")
        show_figure(charts.roc_curves(results))

    st.write("")
    ui.section(
        "Model deep dive",
        "Pick a classifier, then move the threshold to trade precision against recall.",
    )
    name = st.selectbox("Classifier", options=list(results.keys()), index=list(results.keys()).index(winner.name))
    result = results[name]

    threshold = st.slider(
        "Decision threshold",
        min_value=0.05,
        max_value=0.95,
        value=0.50,
        step=0.01,
        help="Probability above which a patient is flagged as a diabetes case.",
    )

    scores = _scores_at(result, threshold)
    detail = st.columns(4, gap="small")
    for column, (label, value) in zip(detail, scores.items()):
        column.metric(label, f"{value:.3f}")

    chart_column, text_column = st.columns([1, 1.25], gap="large")
    with chart_column:
        show_figure(
            charts.confusion(
                confusion_matrix(result.y_true, (result.y_proba >= threshold).astype(int)),
                f"{name} at threshold {threshold:.2f}",
            )
        )
    with text_column:
        st.dataframe(
            _report_frame(result, threshold),
            hide_index=True,
            column_config={
                column: st.column_config.NumberColumn(format="%.3f")
                for column in ("Precision", "Recall")
            },
        )
        st.caption(
            f"ROC AUC is threshold-free at {result.roc_auc:.3f}. "
            f"Cross-validated training accuracy: {result.cv_mean:.3f} ± {result.cv_std:.3f}."
        )

    st.write("")
    ui.section(
        "What drives the model",
        "Importances are summed across the one-hot columns back to their source feature.",
    )
    importance = feature_importance(result)
    if importance is None:
        st.info(
            f"{name} does not expose native importances or coefficients. "
            "Choose Logistic Regression, Decision Tree or Random Forest to see drivers."
        )
    else:
        left, right = st.columns([1.2, 1], gap="large")
        with left:
            show_figure(charts.importance_bars(importance, f"{name} — top features"))
        with right:
            st.dataframe(
                importance.head(12),
                hide_index=True,
                column_config={"value": st.column_config.NumberColumn(format="%.3f")},
            )
