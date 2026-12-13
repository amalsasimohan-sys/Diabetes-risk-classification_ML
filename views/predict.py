"""Single-patient risk scoring with the fitted pipelines."""

import pandas as pd
import streamlit as st

from src import charts, ui
from src.config import ACTIVITY_LEVELS, COLORS, GENDERS, NUMERIC_FEATURES, SLIDER_SPECS
from src.modeling import feature_importance, predict_record
from src.services import get_dataset, get_results
from src.ui import show_figure

CLINICAL = ["age", "bmi", "glucose", "blood_pressure", "cholesterol", "heart_rate", "insulin"]
LIFESTYLE = [
    "sleep_hours",
    "steps_per_day",
    "work_hours",
    "water_intake_ltr",
    "stress_level",
    "diet_score",
]


def _risk_band(probability: float) -> tuple[str, str, str]:
    """Label, note and colour for a predicted probability."""
    if probability < 0.33:
        return "Low risk", "Below a one-in-three predicted probability.", COLORS["primary"]
    if probability < 0.66:
        return "Moderate risk", "Between one in three and two in three.", "#B45309"
    return "High risk", "Above a two-in-three predicted probability.", COLORS["accent"]


def _patient_form() -> dict:
    """Collect one patient record from the widget grid."""
    record: dict = {}

    header = st.columns([1, 1.1, 0.85, 0.85, 1.05], gap="small")
    record["gender"] = header[0].selectbox("Gender", GENDERS, index=1)
    record["physical_activity"] = header[1].select_slider(
        "Activity", options=ACTIVITY_LEVELS, value="Medium"
    )
    record["smoking"] = int(header[2].toggle("Smoker", value=False))
    record["alcohol_intake"] = int(header[3].toggle("Alcohol", value=False))
    record["family_history"] = int(header[4].toggle("Family history", value=False))

    clinical, lifestyle = st.columns(2, gap="large")
    with clinical:
        st.markdown("**Clinical**")
        for name in CLINICAL:
            spec = SLIDER_SPECS[name]
            record[name] = st.slider(
                spec.label,
                spec.minimum,
                spec.maximum,
                spec.default,
                spec.step,
                help=spec.help_text,
            )
    with lifestyle:
        st.markdown("**Lifestyle**")
        for name in LIFESTYLE:
            spec = SLIDER_SPECS[name]
            record[name] = st.slider(
                spec.label,
                spec.minimum,
                spec.maximum,
                spec.default,
                spec.step,
                help=spec.help_text,
            )
    return record


def _percentile_table(clean: pd.DataFrame, record: dict, features: list[str]) -> pd.DataFrame:
    """Where the patient sits in the cohort for the selected features."""
    rows = []
    for feature in features:
        if feature not in clean.columns or not pd.api.types.is_numeric_dtype(clean[feature]):
            continue
        value = float(record[feature])
        rows.append(
            {
                "Feature": feature.replace("_", " "),
                "Patient": round(value, 2),
                "Cohort median": round(float(clean[feature].median()), 2),
                "Percentile": float((clean[feature] <= value).mean()),
            }
        )
    return pd.DataFrame(rows)


def render() -> None:
    bundle = get_dataset()
    results = get_results()

    ui.hero(
        "Risk scorer",
        "Score a single patient record",
        "Set the clinical and lifestyle inputs, choose a classifier, then read the predicted "
        "probability of diabetes alongside the cohort context for the strongest drivers.",
    )

    with st.form("patient"):
        record = _patient_form()
        st.write("")
        controls = st.columns([1.1, 1.7, 0.9], gap="large")
        model_name = controls[0].selectbox("Classifier", options=list(results.keys()))
        threshold = controls[1].slider("Decision threshold", 0.05, 0.95, 0.50, 0.01)
        submitted = controls[2].form_submit_button("Score patient", width="stretch")

    st.write("")
    if not submitted:
        st.info("Set the inputs above and press **Score patient** to see the prediction.")
        return

    pipeline = results[model_name].pipeline
    _, probability = predict_record(pipeline, record)
    band_label, band_note, band_colour = _risk_band(probability)
    verdict = (
        "Flagged as a diabetes case"
        if probability >= threshold
        else "Not flagged at this threshold"
    )

    st.markdown(
        f"""
        <div class="hero">
          <div class="hero-eyebrow" style="color:{band_colour};">{band_label}</div>
          <div style="display:flex;align-items:baseline;gap:1rem;flex-wrap:wrap;">
            <div style="font-size:2.9rem;font-weight:700;letter-spacing:-0.03em;
                        color:{COLORS['ink']};line-height:1.1;">{probability:.0%}</div>
            <div style="color:{COLORS['muted']};font-size:0.9rem;max-width:46ch;line-height:1.5;">
              predicted probability of diabetes with <strong>{model_name}</strong>.
              {verdict} at a threshold of {threshold:.2f}.
            </div>
          </div>
          <div style="margin-top:1rem;height:10px;border-radius:999px;background:{COLORS['grid']};">
            <div style="width:{probability * 100:.1f}%;height:10px;border-radius:999px;
                        background:{band_colour};"></div>
          </div>
          <div class="hero-sub">{band_note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.warning(
        "These probabilities come from models that score at chance on this dataset "
        "(ROC AUC ≈ 0.50), so the number reflects the pipeline, not a clinical risk. "
        "Do not read it as a medical assessment."
    )

    st.write("")
    ui.section("Every model on this record", "Same inputs, five different classifiers.")
    comparison = pd.DataFrame(
        [
            {"Model": name, "Probability": predict_record(res.pipeline, record)[1]}
            for name, res in results.items()
        ]
    ).sort_values("Probability", ascending=False)
    comparison["Flagged"] = comparison["Probability"] >= threshold
    st.dataframe(
        comparison,
        hide_index=True,
        column_config={
            "Probability": st.column_config.ProgressColumn(
                "Probability", format="percent", min_value=0.0, max_value=1.0
            )
        },
    )

    st.write("")
    ui.section(
        "Cohort context",
        "Where this patient sits in the cleaned cohort on the features the model weighs most.",
    )
    importance = feature_importance(results[model_name])
    ranked = importance["feature"].tolist() if importance is not None else list(NUMERIC_FEATURES)
    drivers = [feature for feature in ranked if feature in NUMERIC_FEATURES][:6]
    if not drivers:
        drivers = list(NUMERIC_FEATURES[:6])
    st.dataframe(
        _percentile_table(bundle.clean, record, drivers),
        hide_index=True,
        column_config={
            "Percentile": st.column_config.ProgressColumn(
                "Percentile", format="percent", min_value=0.0, max_value=1.0
            )
        },
    )

    st.write("")
    ui.section(
        "Cohort distribution",
        f"This patient's {drivers[0].replace('_', ' ')} against every reading in the cohort.",
    )
    show_figure(
        charts.feature_histogram(bundle.clean, drivers[0], highlight=float(record[drivers[0]]))
    )
