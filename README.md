# Heart Disease Prediction

This repository contains a small Flask application and companion machine-learning scripts for exploring heart-disease classification. The web app collects a limited set of patient measurements, runs a linear support vector classifier (SVC), and displays a predicted class along with the model's accuracy on a held-out test set.

> **For educational use only.** This project is not a medical device and must not be used to diagnose, treat, or rule out heart disease. A prediction is not a clinical assessment; consult a qualified healthcare professional about health concerns.

## What the project does

- Serves a home page and a `/predict` form using Flask and Jinja templates.
- Accepts age, sex, chest-pain type, resting ECG, maximum heart rate, ST depression, and ST slope.
- Trains a linear SVC and predicts a class for the submitted values.
- Reports the classifier's accuracy on a held-out portion of the dataset after a prediction is submitted. This is a model-level evaluation metric, **not** the probability that a particular prediction is correct.
- Includes notebook-derived scripts for standalone model and dataset exploration.

The interface presents class `1` as a possible heart-disease result and class `0` as no detected heart-disease result. These are classifier labels, not a medical diagnosis.

## Screenshot

![Beat home page](HeartPrediction/screenshots/home.png)

## Repository layout

```text
HeartPrediction/
├── run.py                         # Flask development entry point
└── app/
    ├── main.py                    # Flask routes and prediction logic
    ├── data/heart.csv             # Dataset copy included in the repository
    ├── svm_heart_mon.py           # Notebook-derived analysis script
    ├── templates/
    │   ├── base.html              # Shared page layout and navigation
    │   ├── index.html             # Home page
    │   └── predict.html           # Prediction form and results
    └── static/                    # Styles, logos, and other static assets

svm_heart_mon.py                   # Root-level notebook-derived analysis script
```

The active `/predict` code currently fetches `heart.csv` from the public GitHub URL in `HeartPrediction/app/main.py` each time the form is submitted. The copy under `app/data/` is not currently used by that route, so submitting a prediction requires an internet connection.

## Run locally

### Requirements

- Python 3 with `pip`
- Internet access when submitting a prediction, so the app can fetch its dataset

### Setup and start

From the repository root:

```bash
cd HeartPrediction
python -m venv .venv
```

Activate the virtual environment:

```bash
# macOS/Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install the packages used by the app and analysis scripts, then start Flask:

```bash
python -m pip install Flask pandas numpy scikit-learn matplotlib seaborn plotly
python run.py
```

Open <http://127.0.0.1:5000/> in a browser and choose **beat watch** in the navigation to open the prediction form.

`python run.py` starts Flask's development server. It is intended for local development, not as a production deployment configuration.

## Prediction and evaluation details

The `/predict` route uses the following seven dataset columns to train the classifier:

| Form field | Dataset feature |
| --- | --- |
| Age | `Age` |
| Sex | `Sex` |
| Chest Pain Type | `Chest_pain_type` |
| Resting ECG | `Resting_ecg` |
| Max Heart Rate | `Max_heart_rate` |
| ST Depression | `ST_depression` |
| ST Slope | `ST_slope` |

The application splits the data with `test_size=0.33` and `random_state=42`, fits an `SVC(kernel="linear")` on the training partition, then uses the test partition to calculate accuracy. The displayed percentage is the fraction of test examples classified correctly, formatted to two decimal places. The app currently trains the model again for each form submission.

The standalone analysis script, `HeartPrediction/app/svm_heart_mon.py`, also performs exploratory analysis and evaluates an SVC. Its feature selection and evaluation code should be treated separately from the model used by the Flask route.

## Current limitations

- The form accepts only a subset of the dataset's features; the prediction should not be interpreted as a complete clinical assessment.
- The model is retrained for each request rather than loaded from a persisted, versioned model.
- The dataset is fetched from a remote URL at prediction time. The bundled CSV is not yet configured as a fallback.
- One chest-pain option in the current form shares the value `3` with another option. Check the encoding against the dataset before relying on those selections.
