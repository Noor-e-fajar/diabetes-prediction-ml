# Diabetes Prediction Using Machine Learning

**ML Bubble 2026 — Design & Solve Track (Unstop)**

Predicting diabetes risk from 8 routine medical measurements using supervised machine learning, as a fast, low-cost screening aid for early detection.

## Problem Statement

Diabetes is a growing health concern, especially in South Asia. Early detection can prevent serious complications. This project predicts whether a person is likely to have diabetes using 8 medical measurements.

## Dataset

- **Name:** Pima Indians Diabetes Database
- **Source:** [Kaggle - mragpavank/diabetes](https://www.kaggle.com/datasets/mragpavank/diabetes)
- **Records:** 768 patients
- **Features (8):** Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age
- **Target:** Outcome (0 = No Diabetes, 1 = Diabetes)
- **Class distribution:** 500 No Diabetes (65.1%) / 268 Diabetes (34.9%)

## Methodology

1. Train/test split first (80/20, stratified, `random_state=42`)
2. Biologically impossible zero values (Glucose, BloodPressure, SkinThickness, Insulin, BMI) treated as missing and imputed using the **training-set median only** (no data leakage)
3. Feature scaling with `StandardScaler` (fit on train, applied to test)
4. Two models trained and compared: **Logistic Regression** and **Random Forest** (100 trees)

## Results

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Log Loss |
|---|---|---|---|---|---|---|
| Logistic Regression | 70.78% | 0.699 | 0.708 | 0.701 | 0.813 | 0.514 |
| Random Forest | **74.68%** | **0.741** | **0.747** | **0.742** | 0.810 | **0.500** |

**Top features (Random Forest):** Glucose (0.292), BMI (0.161), DiabetesPedigreeFunction (0.123)

Random Forest is the recommended model — it outperforms Logistic Regression on accuracy, precision, recall, F1-score, and log loss, and produces fewer false negatives (23 vs. 27), which matters most for a clinical screening tool.

## Repository Contents

| File | Description |
|---|---|
| `diabetes_prediction.py` | Full training + evaluation pipeline |
| `requirements.txt` | Python dependencies |
| `Diabetes_Prediction_Project_Documentation.pdf` | Full project write-up (problem, methodology, results, deployment) |
| `Diabetes_Prediction_Presentation.pptx` | Slide deck submitted for the Idea Submission round |

## How to Run

```bash
pip install -r requirements.txt
python diabetes_prediction.py
```

> Note: the script expects the dataset at `/kaggle/input/datasets/mragpavank/diabetes/diabetes.csv` (Kaggle environment path). For local runs, download the dataset from Kaggle and update the path in the script.

## Deployment Considerations

- Lightweight models — fast inference, suitable for a REST API (Flask/FastAPI) or mobile/edge deployment
- Can integrate as a risk-flagging module inside an EMR system
- Should be periodically retrained and monitored; classification threshold should favor recall (fewer missed diabetic cases) in a clinical setting
- Intended as a screening aid to support, not replace, a clinician's diagnosis

## Author

Noor — NED University of Engineering & Technology (NEDUET)
