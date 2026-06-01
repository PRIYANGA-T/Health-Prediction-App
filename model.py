"""
model.py - Prediction & AI Remarks Module
AI-Powered Health Prediction Application
"""

import os
import joblib
import numpy as np
from typing import Optional

import google.generativeai as genai

from config import MODEL_PATH, GEMINI_API_KEY, GEMINI_MODEL, RISK_LABELS

# ─────────────────────────────────────────────
# Model Loading
# ─────────────────────────────────────────────

_model = None  # Lazy-loaded singleton


def _load_model():
    """Load the trained RandomForest model (lazy, once per session)."""
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            # Auto-train if model file is missing
            from train_model import train_model, save_model
            clf = train_model()
            save_model(clf)
            _model = clf
        else:
            _model = joblib.load(MODEL_PATH)
    return _model


# ─────────────────────────────────────────────
# Prediction
# ─────────────────────────────────────────────

def predict_risk(
    glucose: float,
    haemoglobin: float,
    cholesterol: float,
) -> str:
    """
    Predict health risk level from blood test values.

    Args:
        glucose:     Fasting blood glucose (mg/dL)
        haemoglobin: Haemoglobin concentration (g/dL)
        cholesterol: Total serum cholesterol (mg/dL)

    Returns:
        Risk label string, e.g. "Healthy", "Diabetes Risk", …
    """
    clf = _load_model()
    features = np.array([[glucose, haemoglobin, cholesterol]])
    prediction: int = int(clf.predict(features)[0])
    return RISK_LABELS.get(prediction, "Unknown")


def predict_risk_proba(
    glucose: float,
    haemoglobin: float,
    cholesterol: float,
) -> dict:
    """
    Return class probabilities for the given blood values.

    Returns:
        dict mapping risk label → probability (0–100 %)
    """
    clf = _load_model()
    features = np.array([[glucose, haemoglobin, cholesterol]])
    proba = clf.predict_proba(features)[0]
    return {RISK_LABELS[i]: round(float(p) * 100, 1) for i, p in enumerate(proba)}


# ─────────────────────────────────────────────
# Gemini AI Remarks
# ─────────────────────────────────────────────

def _configure_gemini() -> bool:
    """Configure the Gemini SDK; return True if API key looks usable."""
    key = GEMINI_API_KEY
    if not key or key == "YOUR_GEMINI_API_KEY_HERE":
        return False
    genai.configure(api_key=key)
    return True


def _rule_based_remarks(
    glucose: float,
    haemoglobin: float,
    cholesterol: float,
    risk: str,
) -> str:
    """Fallback remarks generated without the Gemini API."""
    lines = [f"Predicted Risk: {risk}."]

    if glucose > 126:
        lines.append("Elevated fasting glucose detected — consider dietary adjustments and physician evaluation for diabetes.")
    elif glucose > 99:
        lines.append("Pre-diabetic glucose range — lifestyle modifications recommended.")
    else:
        lines.append("Fasting glucose is within normal range.")

    if haemoglobin < 12:
        lines.append("Low haemoglobin suggests possible anaemia — iron studies and physician consultation advised.")
    elif haemoglobin > 17.5:
        lines.append("Elevated haemoglobin — further investigation recommended.")
    else:
        lines.append("Haemoglobin is within an acceptable range.")

    if cholesterol > 240:
        lines.append("High total cholesterol — dietary changes, exercise, and lipid management should be discussed with your physician.")
    elif cholesterol > 200:
        lines.append("Borderline-high cholesterol — monitor closely and adopt heart-healthy habits.")
    else:
        lines.append("Total cholesterol is within the desirable range.")

    lines.append("This summary is informational only. Please consult a qualified healthcare professional for diagnosis and treatment.")
    return " ".join(lines)


def generate_ai_remarks(
    glucose: float,
    haemoglobin: float,
    cholesterol: float,
    risk: str,
) -> str:
    """
    Generate a professional medical summary using Gemini API.
    Falls back to rule-based remarks if the API is unavailable.

    Args:
        glucose:     Blood glucose (mg/dL)
        haemoglobin: Haemoglobin (g/dL)
        cholesterol: Total cholesterol (mg/dL)
        risk:        Predicted risk label

    Returns:
        Concise medical summary string (≤ 100 words)
    """
    if not _configure_gemini():
        return _rule_based_remarks(glucose, haemoglobin, cholesterol, risk)

    prompt = f"""Patient Blood Test Summary:
- Glucose: {glucose} mg/dL
- Haemoglobin: {haemoglobin} g/dL
- Cholesterol: {cholesterol} mg/dL
- Predicted Risk: {risk}

Generate a concise, professional medical summary and health recommendation for this patient.
Requirements:
- Maximum 100 words
- Professional but easy-to-understand medical tone
- Do NOT make a diagnosis claim
- Suggest physician consultation when values are abnormal
- Be factual and helpful"""

    
    try:
        print("Gemini API Connected")
        model = genai.GenerativeModel(GEMINI_MODEL)
        response = model.generate_content(prompt)
        text = response.text.strip()

        return text

    except Exception as e:
        import traceback

        traceback.print_exc()
        print("Gemini Error:", e)

        return _rule_based_remarks(
            glucose,
            haemoglobin,
            cholesterol,
            risk
        )