"""Central configuration: paths, column schema, feature metadata, model registry."""

from dataclasses import dataclass
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "Diabetes_dataset.csv"

TARGET_COL = "diabetes"
ID_COL = "id"
TARGET_LABELS = {0: "No diabetes", 1: "Diabetes"}

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
IQR_FACTOR = 1.5

CATEGORICAL_FEATURES = ["gender", "physical_activity"]
BINARY_FEATURES = ["smoking", "alcohol_intake", "family_history"]
NUMERIC_FEATURES = [
    "age",
    "bmi",
    "glucose",
    "blood_pressure",
    "cholesterol",
    "heart_rate",
    "sleep_hours",
    "stress_level",
    "diet_score",
    "steps_per_day",
    "work_hours",
    "water_intake_ltr",
    "insulin",
]
FEATURE_COLUMNS = CATEGORICAL_FEATURES + BINARY_FEATURES + NUMERIC_FEATURES

MODEL_REGISTRY = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(random_state=RANDOM_STATE),
    "K-Nearest Neighbors": KNeighborsClassifier(),
    "Gaussian Naive Bayes": GaussianNB(),
}

FEATURE_NOTES = {
    "age": "Age in years",
    "gender": "Self-reported gender",
    "bmi": "Body mass index (kg/m²)",
    "glucose": "Fasting blood glucose (mg/dL)",
    "blood_pressure": "Systolic blood pressure (mmHg)",
    "cholesterol": "Total cholesterol (mg/dL)",
    "heart_rate": "Resting heart rate (bpm)",
    "sleep_hours": "Average nightly sleep",
    "physical_activity": "Self-reported activity level",
    "smoking": "Current smoker (0 = no, 1 = yes)",
    "alcohol_intake": "Regular alcohol intake (0 = no, 1 = yes)",
    "family_history": "Family history of diabetes (0 = no, 1 = yes)",
    "stress_level": "Perceived stress, 1–10 scale",
    "diet_score": "Diet quality, 1–10 scale (higher is better)",
    "steps_per_day": "Daily step count",
    "work_hours": "Working hours per day",
    "water_intake_ltr": "Daily water intake in litres",
    "insulin": "Serum insulin (µU/mL)",
}


@dataclass(frozen=True)
class SliderSpec:
    """Input widget definition for a single numeric feature."""

    label: str
    minimum: float
    maximum: float
    step: float
    default: float
    help_text: str = ""


SLIDER_SPECS: dict[str, SliderSpec] = {
    "age": SliderSpec("Age", 18, 89, 1, 45, "years"),
    "bmi": SliderSpec("BMI", 15.0, 40.0, 0.1, 25.0, "kg/m²"),
    "glucose": SliderSpec("Glucose", 70, 200, 1, 105, "mg/dL"),
    "blood_pressure": SliderSpec("Blood pressure", 80, 180, 1, 120, "mmHg"),
    "cholesterol": SliderSpec("Cholesterol", 120, 300, 1, 190, "mg/dL"),
    "heart_rate": SliderSpec("Heart rate", 60, 120, 1, 75, "bpm"),
    "sleep_hours": SliderSpec("Sleep hours", 3.0, 10.0, 0.1, 7.0, "hours / night"),
    "stress_level": SliderSpec("Stress level", 1, 10, 1, 5, "1–10"),
    "diet_score": SliderSpec("Diet score", 1, 10, 1, 7, "1–10"),
    "steps_per_day": SliderSpec("Steps per day", 1000, 20000, 100, 9000, "steps"),
    "work_hours": SliderSpec("Work hours", 4, 13, 1, 8, "hours / day"),
    "water_intake_ltr": SliderSpec("Water intake", 1.0, 5.0, 0.1, 3.0, "litres / day"),
    "insulin": SliderSpec("Insulin", 10, 300, 1, 120, "µU/mL"),
}

ACTIVITY_LEVELS = ["Low", "Medium", "High"]
GENDERS = ["Female", "Male"]

# Palette: deep clinical teal with warm accent, readable on light surfaces.
COLORS = {
    "primary": "#0F766E",
    "primary_soft": "#CCFBF1",
    "accent": "#C2410C",
    "accent_soft": "#FFEDD5",
    "ink": "#0F172A",
    "muted": "#5B6B7C",
    "grid": "#E2E8F0",
    "surface": "#FFFFFF",
    "canvas": "#F6F8F7",
    "negative": "#0E7490",
    "positive": "#C2410C",
}
