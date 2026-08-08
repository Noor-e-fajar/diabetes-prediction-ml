# ============================================================
# Diabetes Prediction Using Machine Learning
# ML Bubble 2026 - Design & Solve Track
# ============================================================

# Adding Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, log_loss,
)

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# Available dataset
df = pd.read_csv('/kaggle/input/datasets/mragpavank/diabetes/diabetes.csv')
print("Dataset Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

# Check if there is any missing value
print("Missing values per column:")
print(df.isnull().sum())
print("\nBasic Statistics:")
print(df.describe())

# ------------------------------------------------------------
# Train/Test split FIRST -- then impute using TRAIN medians only.
# (Fixes data leakage: imputing before the split lets test-set
#  values influence the medians used to fill missing data.)
# ------------------------------------------------------------
X = df.drop('Outcome', axis=1)
y = df['Outcome']

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
print(f"Training samples: {X_train.shape[0]}")
print(f"Testing samples: {X_test.shape[0]}")

# Some values are technically impossible (like BP=0 is not possible)
# Replace with median computed from the TRAINING set only
columns_with_zeros = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
X_train = X_train.copy()
X_test = X_test.copy()

for col in columns_with_zeros:
    X_train[col] = X_train[col].replace(0, np.nan)
    median_val = X_train[col].median()
    X_train[col] = X_train[col].fillna(median_val)
    X_test[col] = X_test[col].replace(0, np.nan).fillna(median_val)

print("Data cleaned! No leakage: median computed from training set only.")

# Scaling data for better results
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("Data scaling complete!")

# ============================================================
# Model #1: Logistic Regression
# ============================================================
lr_model = LogisticRegression(random_state=42, max_iter=500)
lr_model.fit(X_train_scaled, y_train)
lr_predictions = lr_model.predict(X_test_scaled)

print("=== Logistic Regression Results ===")
print(f"Accuracy: {accuracy_score(y_test, lr_predictions):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, lr_predictions))

cm_lr = confusion_matrix(y_test, lr_predictions)
plt.figure(figsize=(6, 5))
sns.heatmap(cm_lr, annot=True, fmt='d', cmap='Blues',
            xticklabels=['No Diabetes', 'Diabetes'],
            yticklabels=['No Diabetes', 'Diabetes'])
plt.title('Logistic Regression - Confusion Matrix')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.savefig('confusion_matrix_lr.png', dpi=150, bbox_inches='tight')
plt.show()

print("=== Confusion Matrix Explanation (Logistic Regression) ===")
print(f"True Negatives  - Actually NO diabetes, predicted NO:  {cm_lr[0,0]}")
print(f"False Positives - Actually NO diabetes, predicted YES: {cm_lr[0,1]}")
print(f"False Negatives - Actually HAS diabetes, predicted NO: {cm_lr[1,0]}")
print(f"True Positives  - Actually HAS diabetes, predicted YES: {cm_lr[1,1]}")

report = classification_report(y_test, lr_predictions, output_dict=True)
metrics = {
    'Precision': report['weighted avg']['precision'],
    'Recall': report['weighted avg']['recall'],
    'F1-Score': report['weighted avg']['f1-score']
}
plt.figure(figsize=(7, 5))
plt.bar(metrics.keys(), metrics.values(), color=['skyblue', 'lightgreen', 'salmon'])
plt.ylim(0, 1)
plt.title('Logistic Regression - Performance Metrics')
plt.ylabel('Score')
for i, v in enumerate(metrics.values()):
    plt.text(i, v + 0.02, f'{v:.2f}', ha='center')
plt.savefig('lr_metrics.png', dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# Model #2: Random Forest
# ============================================================
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    max_depth=10
)
rf_model.fit(X_train_scaled, y_train)
rf_predictions = rf_model.predict(X_test_scaled)

print("=== Random Forest Results ===")
print(f"Accuracy: {accuracy_score(y_test, rf_predictions):.4f}")
print("\nClassification Report:")
print(classification_report(y_test, rf_predictions))

cm_rf = confusion_matrix(y_test, rf_predictions)
plt.figure(figsize=(6, 5))
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Greens',
            xticklabels=['No Diabetes', 'Diabetes'],
            yticklabels=['No Diabetes', 'Diabetes'])
plt.title('Random Forest - Confusion Matrix')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.savefig('confusion_matrix_rf.png', dpi=150, bbox_inches='tight')
plt.show()

print("=== Confusion Matrix Explanation (Random Forest) ===")
print(f"True Negatives  - Actually NO diabetes, predicted NO:  {cm_rf[0,0]}")
print(f"False Positives - Actually NO diabetes, predicted YES: {cm_rf[0,1]}")
print(f"False Negatives - Actually HAS diabetes, predicted NO: {cm_rf[1,0]}")
print(f"True Positives  - Actually HAS diabetes, predicted YES: {cm_rf[1,1]}")

report = classification_report(y_test, rf_predictions, output_dict=True)
metrics = {
    'Precision': report['weighted avg']['precision'],
    'Recall': report['weighted avg']['recall'],
    'F1-Score': report['weighted avg']['f1-score']
}
plt.figure(figsize=(7, 5))
plt.bar(metrics.keys(), metrics.values(), color=['#FFB6C1', '#DDA0DD', '#FFA07A'])
plt.ylim(0, 1)
plt.title('Random Forest - Performance Metrics')
plt.ylabel('Score')
for i, v in enumerate(metrics.values()):
    plt.text(i, v + 0.02, f'{v:.2f}', ha='center')
plt.savefig('rf_metrics.png', dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# Compare Both Models
# ============================================================
results = {
    'Model': ['Logistic Regression', 'Random Forest'],
    'Accuracy': [
        accuracy_score(y_test, lr_predictions),
        accuracy_score(y_test, rf_predictions)
    ]
}
results_df = pd.DataFrame(results)
print("=== Model Comparison ===")
print(results_df)

plt.figure(figsize=(8, 5))
plt.bar(results_df['Model'], results_df['Accuracy'], color=['skyblue', 'lightgreen'])
plt.title('Model Accuracy Comparison')
plt.ylabel('Accuracy')
plt.ylim(0, 1)
plt.savefig('model_comparison.png', dpi=150, bbox_inches='tight')
plt.show()

# Feature importance from Random Forest
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False)

print("=== Feature Importance (Random Forest) ===")
print(feature_importance)

plt.figure(figsize=(10, 6))
plt.barh(feature_importance['Feature'][::-1], feature_importance['Importance'][::-1], color='coral')
plt.title('Feature Importance in Diabetes Prediction')
plt.xlabel('Importance Score')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150, bbox_inches='tight')
plt.show()

print("=" * 60)
print("DIABETES PREDICTION MODEL - SUMMARY")
print("=" * 60)
print(f"\nDataset: Pima Indians Diabetes Database")
print(f"Total Patients: {len(df)}")
print(f"Features: {len(X.columns)} medical measurements")
print(f"\nBest Model: Random Forest")
print(f"Accuracy: {accuracy_score(y_test, rf_predictions):.2%}")
print(f"\nTop 3 Most Important Features:")
for i, row in feature_importance.head(3).iterrows():
    print(f"  - {row['Feature']}: {row['Importance']:.3f}")
print("=" * 60)

# Extra classification metrics
print("=== Extra Classification Metrics ===")
for name, model in [("Logistic Regression", lr_model), ("Random Forest", rf_model)]:
    proba = model.predict_proba(X_test_scaled)[:, 1]
    print(f"\n{name}:")
    print(f"  ROC AUC:  {roc_auc_score(y_test, proba):.4f}")
    print(f"  Log Loss: {log_loss(y_test, proba):.4f}")

# Learning curve (Random Forest)
train_sizes, train_scores, val_scores = learning_curve(
    rf_model, X_train_scaled, y_train,
    cv=5, train_sizes=np.linspace(0.1, 1.0, 10),
    random_state=42, n_jobs=-1
)

plt.figure(figsize=(8, 6))
plt.plot(train_sizes, train_scores.mean(axis=1), 'o-', color='skyblue', label='Training Score')
plt.plot(train_sizes, val_scores.mean(axis=1), 'o-', color='lightgreen', label='Validation Score')
plt.title('Learning Curve - Random Forest')
plt.xlabel('Training Samples')
plt.ylabel('Score')
plt.legend()
plt.grid(alpha=0.3)
plt.savefig('learning_curve.png', dpi=150, bbox_inches='tight')
plt.show()

# ============================================================
# Save the trained model + scaler for deployment
# ============================================================
joblib.dump(rf_model, 'diabetes_rf_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("\nModel and scaler saved: diabetes_rf_model.pkl, scaler.pkl")
