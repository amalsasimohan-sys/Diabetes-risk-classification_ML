"""Cached accessors so the expensive training run happens only once."""

from functools import lru_cache

import streamlit as st

from src.data_pipeline import DatasetBundle, build_dataset
from src.modeling import ModelResult, train_all


@st.cache_resource(show_spinner="Loading and cleaning the dataset…")
def get_dataset() -> DatasetBundle:
    """Cleaned dataset and stratified split, shared across all sessions."""
    return build_dataset()


@st.cache_resource(show_spinner="Training five classifiers…")
def get_results() -> dict[str, ModelResult]:
    """All fitted pipelines with their held-out metrics."""
    bundle = get_dataset()
    return train_all(bundle.X_train, bundle.X_test, bundle.y_train, bundle.y_test)


@lru_cache(maxsize=None)
def feature_choices() -> tuple[str, ...]:
    """Numeric features offered in the EDA pickers."""
    from src.config import NUMERIC_FEATURES

    return tuple(NUMERIC_FEATURES)
