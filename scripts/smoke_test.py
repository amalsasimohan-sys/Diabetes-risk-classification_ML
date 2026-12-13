"""Headless smoke test: data pipeline, training, charts and single-record inference."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")

from src import charts
from src.config import NUMERIC_FEATURES, TARGET_COL
from src.data_pipeline import build_dataset, outlier_report
from src.modeling import (
    best_model,
    comparison_table,
    feature_importance,
    predict_record,
    train_all,
)

EXAMPLE_PATIENT = {
    "age": 55,
    "gender": "Male",
    "bmi": 28.4,
    "glucose": 165,
    "blood_pressure": 140,
    "cholesterol": 240,
    "heart_rate": 88,
    "sleep_hours": 5.5,
    "physical_activity": "Low",
    "smoking": 1,
    "alcohol_intake": 0,
    "family_history": 1,
    "stress_level": 8,
    "diet_score": 3,
    "steps_per_day": 4000,
    "work_hours": 11,
    "water_intake_ltr": 1.8,
    "insulin": 240,
}


def main() -> None:
    bundle = build_dataset()
    print(f"rows raw={len(bundle.raw)} clean={len(bundle.clean)} train={len(bundle.X_train)}")
    print(outlier_report(bundle.raw).head(3).to_string())

    results = train_all(bundle.X_train, bundle.X_test, bundle.y_train, bundle.y_test)
    table = comparison_table(results)
    print(table.to_string())

    winner = best_model(results)
    print(f"winner={winner.name} auc={winner.roc_auc:.4f}")

    figures = {
        "balance": charts.target_balance(bundle.clean),
        "hist": charts.feature_histogram(bundle.clean, "glucose"),
        "cat": charts.category_split(bundle.clean, "gender"),
        "box": charts.box_by_outcome(bundle.clean, "bmi"),
        "corr": charts.correlation_heatmap(bundle.clean, NUMERIC_FEATURES + [TARGET_COL]),
        "compare": charts.model_comparison(table),
        "confusion": charts.confusion(winner.confusion, "smoke"),
        "roc": charts.roc_curves(results),
        "risk": charts.risk_curve(bundle.clean, "glucose"),
    }
    importance = feature_importance(results["Random Forest"])
    figures["importance"] = charts.importance_bars(importance, "Random Forest")

    output_dir = Path("/tmp/chart_out")
    output_dir.mkdir(exist_ok=True)
    for name, figure in figures.items():
        figure.savefig(output_dir / f"{name}.png")
        print(f"chart ok: {name}")

    for model_name, result in results.items():
        label, probability = predict_record(result.pipeline, EXAMPLE_PATIENT)
        print(f"{model_name}: label={label} probability={probability:.4f}")

    print(f"importance rows={0 if importance is None else len(importance)}")


if __name__ == "__main__":
    main()
