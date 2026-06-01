"""
train_model.py - Machine Learning Model Training
AI-Powered Health Prediction Application

Run directly to train and save the model:
    python train_model.py
"""

import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
import joblib

from config import MODEL_PATH, RISK_LABELS

# ─────────────────────────────────────────────
# Reproducibility
# ─────────────────────────────────────────────
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

N_SAMPLES = 5000


# ─────────────────────────────────────────────
# Synthetic Dataset Generation
# ─────────────────────────────────────────────

def generate_synthetic_data(n: int = N_SAMPLES) -> pd.DataFrame:
    """
    Generate a synthetic patient dataset with clinically-inspired distributions.

    Features:
        glucose     (mg/dL) – fasting blood glucose
        haemoglobin (g/dL)  – haemoglobin concentration
        cholesterol (mg/dL) – total serum cholesterol

    Target classes (RISK_LABELS):
        0 = Healthy
        1 = Diabetes Risk
        2 = Anemia Risk
        3 = Heart Disease Risk
        4 = High Risk
    """
    records = []

    # ── Class 0: Healthy ──────────────────────
    n0 = int(n * 0.30)
    glucose_0      = np.random.normal(85,  8,  n0).clip(70,  99)
    haemoglobin_0  = np.random.normal(14,  1.2, n0).clip(12, 17.5)
    cholesterol_0  = np.random.normal(170, 18, n0).clip(120, 200)
    labels_0       = np.zeros(n0, dtype=int)

    # ── Class 1: Diabetes Risk ────────────────
    n1 = int(n * 0.22)
    glucose_1      = np.random.normal(150, 30, n1).clip(100, 250)
    haemoglobin_1  = np.random.normal(13,  1.5, n1).clip(10, 16)
    cholesterol_1  = np.random.normal(210, 25, n1).clip(150, 300)
    labels_1       = np.ones(n1, dtype=int)

    # ── Class 2: Anemia Risk ──────────────────
    n2 = int(n * 0.18)
    glucose_2      = np.random.normal(90,  10, n2).clip(60, 120)
    haemoglobin_2  = np.random.normal(9,   1.5, n2).clip(5,  11.9)
    cholesterol_2  = np.random.normal(175, 20, n2).clip(120, 230)
    labels_2       = np.full(n2, 2, dtype=int)

    # ── Class 3: Heart Disease Risk ───────────
    n3 = int(n * 0.18)
    glucose_3      = np.random.normal(105, 15, n3).clip(80, 160)
    haemoglobin_3  = np.random.normal(13,  1.2, n3).clip(10, 16)
    cholesterol_3  = np.random.normal(255, 30, n3).clip(200, 350)
    labels_3       = np.full(n3, 3, dtype=int)

    # ── Class 4: High Risk ────────────────────
    n4 = n - n0 - n1 - n2 - n3
    glucose_4      = np.random.normal(180, 40, n4).clip(150, 400)
    haemoglobin_4  = np.random.normal(8.5, 1.5, n4).clip(4,  11)
    cholesterol_4  = np.random.normal(270, 35, n4).clip(200, 400)
    labels_4       = np.full(n4, 4, dtype=int)

    for arrays, label in [
        ((glucose_0, haemoglobin_0, cholesterol_0), labels_0),
        ((glucose_1, haemoglobin_1, cholesterol_1), labels_1),
        ((glucose_2, haemoglobin_2, cholesterol_2), labels_2),
        ((glucose_3, haemoglobin_3, cholesterol_3), labels_3),
        ((glucose_4, haemoglobin_4, cholesterol_4), labels_4),
    ]:
        g, h, c = arrays
        for i in range(len(g)):
            records.append(
                {
                    "glucose":      round(float(g[i]), 2),
                    "haemoglobin":  round(float(h[i]), 2),
                    "cholesterol":  round(float(c[i]), 2),
                    "risk":         int(label[i]),
                }
            )

    df = pd.DataFrame(records).sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)
    print(f" Generated {len(df):,} synthetic records.")
    print("Class distribution:")
    for cls, lbl in RISK_LABELS.items():
        count = (df["risk"] == cls).sum()
        print(f"   {lbl:20s}: {count:5d} ({count/len(df)*100:.1f}%)")
    return df


# ─────────────────────────────────────────────
# Model Training
# ─────────────────────────────────────────────

def train_model() -> RandomForestClassifier:
    """Train a Random Forest classifier and return it."""
    print("\n Generating dataset …")
    df = generate_synthetic_data(N_SAMPLES)

    X = df[["glucose", "haemoglobin", "cholesterol"]].values
    y = df["risk"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_SEED, stratify=y
    )

    print(f"\n Training RandomForestClassifier …")
    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    # ── Evaluation ────────────────────────────
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"\n Model Accuracy: {acc * 100:.2f}%")
    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=list(RISK_LABELS.values()),
        )
    )

    return clf


# ─────────────────────────────────────────────
# Save Model
# ─────────────────────────────────────────────

def save_model(clf: RandomForestClassifier) -> None:
    """Persist trained model to disk."""
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(clf, MODEL_PATH)
    print(f"\n Model saved → {MODEL_PATH}")


# ─────────────────────────────────────────────
# Entry Point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    model = train_model()
    save_model(model)
    print("\n Training complete!")
