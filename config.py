"""
config.py - Application Configuration
AI-Powered Health Prediction Application
"""

import os

# ─────────────────────────────────────────────
# Gemini API Configuration
# ─────────────────────────────────────────────
# Set your Gemini API key here or via environment variable
GEMINI_API_KEY: str = os.environ.get("GEMINI_API_KEY", "your-gemini-api-key")
GEMINI_MODEL: str = "gemini-2.0-flash"

# ─────────────────────────────────────────────
# Database Configuration
# ─────────────────────────────────────────────
DB_PATH: str = "data/patient_data.db"

# ─────────────────────────────────────────────
# Model Configuration
# ─────────────────────────────────────────────
MODEL_PATH: str = "models/health_model.pkl"

# ─────────────────────────────────────────────
# Application Configuration
# ─────────────────────────────────────────────
APP_NAME: str = "HealthAI Predict"
APP_VERSION: str = "1.0.0"
APP_ICON: str = "🏥"

# ─────────────────────────────────────────────
# Risk Level Configuration
# ─────────────────────────────────────────────
RISK_LABELS: dict = {
    0: "Healthy",
    1: "Diabetes Risk",
    2: "Anemia Risk",
    3: "Heart Disease Risk",
    4: "High Risk",
}

RISK_COLORS: dict = {
    "Healthy": "#22c55e",
    "Diabetes Risk": "#f59e0b",
    "Anemia Risk": "#f97316",
    "Heart Disease Risk": "#ef4444",
    "High Risk": "#7c3aed",
}

RISK_ICONS: dict = {
    "Healthy": "✅",
    "Diabetes Risk": "⚠️",
    "Anemia Risk": "🟠",
    "Heart Disease Risk": "❤️",
    "High Risk": "🚨",
}

# ─────────────────────────────────────────────
# Pagination
# ─────────────────────────────────────────────
PAGE_SIZE: int = 10

# ─────────────────────────────────────────────
# Normal Ranges (for reference display)
# ─────────────────────────────────────────────
NORMAL_RANGES: dict = {
    "glucose": {"min": 70, "max": 99, "unit": "mg/dL"},
    "haemoglobin": {"min": 12.0, "max": 17.5, "unit": "g/dL"},
    "cholesterol": {"min": 0, "max": 200, "unit": "mg/dL"},
}
