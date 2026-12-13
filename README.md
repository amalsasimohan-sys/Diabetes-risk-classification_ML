# Diabetes Insight — Streamlit workbench

An interactive front end for the `ML_Project.ipynb` classification study: 10,000 patient
records, five classifiers, one shared preprocessing pipeline, and a single-record risk scorer.

## Run it

```bash
# one-time setup
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# start the app
.venv/bin/streamlit run app.py
```

The app opens at <http://localhost:8501>. Training takes a few seconds on first load and is
cached afterwards, so page switches and threshold changes are instant.

## Pages

| Page | What it does |
| --- | --- |
| **Overview** | Cohort KPIs, outcome balance, strongest correlations, data-quality summary, IQR fence report, leaderboard and raw/clean record tables. |
| **Exploratory analysis** | Histogram + box plot per feature, diabetes-rate curve by decile, categorical outcome splits, full correlation heatmap. |
| **Model lab** | Leaderboard with 5-fold CV, grouped metric chart, all ROC curves, per-model deep dive with an interactive decision threshold, confusion matrix at that threshold, and feature importances. |
| **Risk scorer** | Enter one patient record, pick a classifier, and read the predicted probability, the verdict at the chosen threshold, all five models side by side, and where the patient sits in the cohort. |

## Project layout

```
app.py                  # entrypoint: page config, theme, navigation
src/config.py           # paths, feature schema, widget specs, model registry, palette
src/data_pipeline.py    # load → de-duplicate → IQR outlier removal → stratified split
src/modeling.py         # pipeline construction, training, metrics, inference
src/charts.py           # every matplotlib figure, styled consistently
src/ui.py               # page CSS and layout components (hero, KPI cards, sections)
src/services.py         # Streamlit cache wrappers for the dataset and trained models
views/overview.py       # landing page
views/eda.py            # exploratory analysis
views/model_lab.py      # model comparison and diagnostics
views/predict.py        # single-patient scoring
scripts/smoke_test.py   # headless check of pipeline, models, charts and inference
```

## Method notes

The notebook's pipeline is reproduced, with three deliberate corrections:

1. **No scaling leakage.** The notebook fits `MinMaxScaler` on the full dataset before
   splitting. Here the scaler lives inside an sklearn `Pipeline`, so it is fit on the training
   split only and applied to the test split.
2. **One-hot instead of label encoding.** `gender` and `physical_activity` are nominal, so
   `LabelEncoder` imposes a false ordering. `OneHotEncoder` is used instead; importances are
   summed back to the source feature for display.
3. **Cross-validation.** Each model reports a 5-fold CV accuracy on the training split next to
   its held-out accuracy, so an optimistic test score is visible rather than hidden.

Everything else matches the notebook: rows outside 1.5×IQR fences are dropped per numeric
feature, the split is stratified 80/20 with `random_state=42`, and the model set is Logistic
Regression, Decision Tree, Random Forest, K-Nearest Neighbours and Gaussian Naive Bayes.

## Verify without the UI

```bash
.venv/bin/python scripts/smoke_test.py
```

This builds the dataset, trains all five models, renders every chart to `/tmp/chart_out`, and
scores an example patient with each classifier.

## Data

`Diabetes_dataset.csv` — 20 columns, 10,000 rows, balanced binary target (`diabetes`). Values are
synthetic and unsuitable for any clinical use.
