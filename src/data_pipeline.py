"""Dataset loading, IQR outlier removal and stratified train/test split."""

from dataclasses import dataclass

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    DATA_PATH,
    FEATURE_COLUMNS,
    IQR_FACTOR,
    ID_COL,
    RANDOM_STATE,
    TARGET_COL,
    TEST_SIZE,
)


@dataclass
class DatasetBundle:
    """Everything the views need about the modelling data."""

    raw: pd.DataFrame
    clean: pd.DataFrame
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series

    @property
    def dropped_rows(self) -> int:
        return len(self.raw) - len(self.clean)


def load_raw(path=DATA_PATH) -> pd.DataFrame:
    """Read the CSV and validate the expected schema."""
    frame = pd.read_csv(path)
    missing = [col for col in FEATURE_COLUMNS + [TARGET_COL] if col not in frame.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    return frame


def iqr_bounds(series: pd.Series, factor: float = IQR_FACTOR) -> tuple[float, float]:
    """Lower/upper Tukey fences for one numeric column."""
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    spread = q3 - q1
    return q1 - factor * spread, q3 + factor * spread


def outlier_report(frame: pd.DataFrame) -> pd.DataFrame:
    """Count rows that fall outside the fences, per numeric feature."""
    rows = []
    for column in FEATURE_COLUMNS:
        if not pd.api.types.is_numeric_dtype(frame[column]):
            continue
        low, high = iqr_bounds(frame[column])
        outside = int(((frame[column] < low) | (frame[column] > high)).sum())
        rows.append(
            {
                "Feature": column,
                "Lower fence": round(low, 2),
                "Upper fence": round(high, 2),
                "Rows outside": outside,
                "Share": outside / len(frame),
            }
        )
    return pd.DataFrame(rows)


def remove_outliers(frame: pd.DataFrame) -> pd.DataFrame:
    """Sequentially drop rows outside 1.5*IQR fences, exactly like the notebook."""
    clean = frame.copy()
    for column in FEATURE_COLUMNS:
        if not pd.api.types.is_numeric_dtype(clean[column]):
            continue
        low, high = iqr_bounds(clean[column])
        clean = clean[(clean[column] >= low) & (clean[column] <= high)]
    return clean.reset_index(drop=True)


def build_dataset() -> DatasetBundle:
    """Load, de-duplicate, de-outlier and split the data (80/20, stratified)."""
    raw = load_raw()
    raw = raw.drop_duplicates().reset_index(drop=True)
    clean = remove_outliers(raw)

    features = clean[FEATURE_COLUMNS]
    target = clean[TARGET_COL]
    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=target,
    )
    return DatasetBundle(
        raw=raw,
        clean=clean,
        X_train=X_train.reset_index(drop=True),
        X_test=X_test.reset_index(drop=True),
        y_train=y_train.reset_index(drop=True),
        y_test=y_test.reset_index(drop=True),
    )
