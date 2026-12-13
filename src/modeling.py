"""Model training, evaluation and single-record inference."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

from src.config import (
    BINARY_FEATURES,
    CATEGORICAL_FEATURES,
    CV_FOLDS,
    MODEL_REGISTRY,
    NUMERIC_FEATURES,
    TARGET_LABELS,
)

ALL_SCALED_FEATURES = NUMERIC_FEATURES + BINARY_FEATURES


@dataclass
class ModelResult:
    """Fitted pipeline plus every number the dashboard displays."""

    name: str
    pipeline: Pipeline
    y_true: np.ndarray
    y_pred: np.ndarray
    y_proba: np.ndarray
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    cv_mean: float
    cv_std: float
    confusion: np.ndarray
    report: dict
    fpr: np.ndarray
    tpr: np.ndarray

    def predictions_at(self, threshold: float) -> np.ndarray:
        """Turn predicted probabilities into hard labels at a given cut-off."""
        return (self.y_proba >= threshold).astype(int)

    def confusion_at(self, threshold: float) -> np.ndarray:
        return confusion_matrix(self.y_true, self.predictions_at(threshold))


def build_pipeline(estimator) -> Pipeline:
    """One-hot encode categoricals, min-max scale numeric and binary features."""
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            ("numeric", MinMaxScaler(), ALL_SCALED_FEATURES),
        ],
        remainder="drop",
    )
    return Pipeline([("preprocessor", preprocessor), ("model", estimator)])


def evaluate(
    name: str,
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    cv_scores: np.ndarray,
) -> ModelResult:
    """Score a fitted pipeline on the held-out split."""
    y_true = np.asarray(y_test).astype(int)
    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    return ModelResult(
        name=name,
        pipeline=pipeline,
        y_true=y_true,
        y_pred=y_pred,
        y_proba=y_proba,
        accuracy=accuracy_score(y_true, y_pred),
        precision=precision_score(y_true, y_pred, zero_division=0),
        recall=recall_score(y_true, y_pred, zero_division=0),
        f1=f1_score(y_true, y_pred, zero_division=0),
        roc_auc=roc_auc_score(y_true, y_proba),
        cv_mean=float(np.mean(cv_scores)),
        cv_std=float(np.std(cv_scores)),
        confusion=confusion_matrix(y_true, y_pred),
        report=classification_report(
            y_true,
            y_pred,
            target_names=list(TARGET_LABELS.values()),
            output_dict=True,
            zero_division=0,
        ),
        fpr=fpr,
        tpr=tpr,
    )


def train_all(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> dict[str, ModelResult]:
    """Fit every registered classifier, with 5-fold CV on the training split."""
    results: dict[str, ModelResult] = {}
    for name, estimator in MODEL_REGISTRY.items():
        cv_scores = cross_val_score(
            build_pipeline(clone(estimator)),
            X_train,
            y_train,
            cv=CV_FOLDS,
            scoring="accuracy",
            n_jobs=-1,
        )
        pipeline = build_pipeline(clone(estimator))
        pipeline.fit(X_train, y_train)
        results[name] = evaluate(name, pipeline, X_test, y_test, cv_scores)
    return results


def comparison_table(results: dict[str, ModelResult]) -> pd.DataFrame:
    """Leaderboard sorted by held-out accuracy."""
    rows = [
        {
            "Model": res.name,
            "Test accuracy": res.accuracy,
            "CV accuracy": res.cv_mean,
            "Precision": res.precision,
            "Recall": res.recall,
            "F1": res.f1,
            "ROC AUC": res.roc_auc,
        }
        for res in results.values()
    ]
    return pd.DataFrame(rows).sort_values("Test accuracy", ascending=False).reset_index(drop=True)


def best_model(results: dict[str, ModelResult], metric: str = "roc_auc") -> ModelResult:
    """Pick the winner for a metric, defaulting to ROC AUC."""
    return max(results.values(), key=lambda res: getattr(res, metric))


def _source_feature(feature_name: str) -> str:
    """Map `categorical__gender_Male` / `numeric__age` back to `gender` / `age`."""
    core = feature_name.split("__", 1)[-1]
    for column in CATEGORICAL_FEATURES + NUMERIC_FEATURES + BINARY_FEATURES:
        if core == column or core.startswith(f"{column}_"):
            return column
    return core


def feature_importance(result: ModelResult) -> pd.DataFrame | None:
    """Aggregate encoded importances back to their source feature.

    Uses native importances or coefficients; returns None for models such as
    KNN and Gaussian Naive Bayes that expose neither.
    """
    model = result.pipeline.named_steps["model"]
    names = result.pipeline.named_steps["preprocessor"].get_feature_names_out()

    if hasattr(model, "feature_importances_"):
        raw = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        raw = np.abs(np.asarray(model.coef_, dtype=float)).ravel()
    else:
        return None

    frame = pd.DataFrame({"feature": [_source_feature(n) for n in names], "value": raw})
    frame = frame.groupby("feature", as_index=False)["value"].sum()
    return frame.sort_values("value", ascending=False).reset_index(drop=True)


def predict_record(pipeline: Pipeline, record: dict) -> tuple[int, float]:
    """Score one patient record, returning (label, probability of diabetes)."""
    row = pd.DataFrame([record])
    probability = float(pipeline.predict_proba(row)[0, 1])
    return int(probability >= 0.5), probability
