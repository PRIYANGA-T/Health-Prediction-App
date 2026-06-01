# 🏥 HealthAI Predict — AI-Powered Health Prediction Application

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=flat-square&logo=python)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32-red?style=flat-square&logo=streamlit)](https://streamlit.io)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.4-orange?style=flat-square)](https://scikit-learn.org)
[![Gemini](https://img.shields.io/badge/Gemini%20AI-Integrated-green?style=flat-square)](https://ai.google.dev)
[![License](https://img.shields.io/badge/License-MIT-purple?style=flat-square)](LICENSE)

---

## 📋 Project Overview

**HealthAI Predict** is a production-ready, full-stack healthcare web application that leverages Machine Learning and Generative AI to assess patient health risks from blood test values. It combines a **Random Forest Classifier** for risk prediction, **Google Gemini API** for professional AI-generated medical remarks, and a clean **Streamlit** UI — all backed by **SQLite** for persistent storage.

> ⚠️ **Disclaimer**: This application is for informational and educational purposes only. It is NOT a substitute for professional medical advice, diagnosis, or treatment.

---

## ✨ Features

| Feature | Description |
|---|---|
| 🔬 ML Prediction | Random Forest model predicts 5 health risk levels |
| 🤖 AI Remarks | Google Gemini generates concise medical summaries |
| 🗄️ CRUD Operations | Full Create, Read, Update, Delete for patient records |
| 📊 Analytics Dashboard | Plotly charts — risk distribution, trends, metrics |
| 🌗 Dark / Light Theme | Toggle between themes in the sidebar |
| 📄 PDF Reports | Download individual patient reports as PDF |
| ⬇️ CSV Export | Export filtered patient data as CSV |
| 🔍 Search & Filter | Real-time search by name/email + risk-level filter |
| 📑 Pagination | Configurable page size for large datasets |
| 💾 DB Backup | One-click database backup from sidebar |
| ✅ Validation | Email, date, and numeric input validation |
| 🎨 Risk Color Coding | Colour-coded risk badges throughout the UI |

---

## 🏗️ Architecture

```
User Browser
     │
     ▼
┌──────────────────────────────────────┐
│           Streamlit Frontend         │
│  Dashboard │ CRUD Pages │ Analytics  │
└──────────────────┬───────────────────┘
                   │
        ┌──────────┴──────────┐
        ▼                     ▼
┌───────────────┐    ┌────────────────┐
│  model.py     │    │  database.py   │
│  (Prediction) │    │  (SQLite CRUD) │
└───────┬───────┘    └───────┬────────┘
        │                    │
  ┌─────┴──────┐      ┌──────┴──────┐
  │ ML Model   │      │  SQLite DB  │
  │ (.pkl)     │      │  (patients) │
  └────────────┘      └─────────────┘
        │
  ┌─────┴──────┐
  │ Gemini API │
  │ (Remarks)  │
  └────────────┘
```

---

## 📁 Folder Structure

```
health_prediction_app/
├── app.py              # Main Streamlit application
├── database.py         # SQLite layer — all CRUD + analytics helpers
├── model.py            # Prediction + Gemini AI integration
├── train_model.py      # Synthetic data generation + RF training script
├── config.py           # API keys, paths, constants
├── requirements.txt    # Python dependencies
├── README.md           # This file
├── .gitignore
│
├── data/
│   └── patient_data.db # SQLite database (auto-created)
│
├── models/
│   └── health_model.pkl # Trained Random Forest model (auto-created)
│
├── assets/
│   └── logo.png        # (optional) App logo
│
└── screenshots/        # UI screenshots
```

---

## 🚀 Installation Guide

### Prerequisites
- Python 3.9 or higher
- pip

### Step 1 — Clone / download the project

```bash
git clone https://github.com/your-username/health-prediction-app.git
cd health_prediction_app
```

### Step 2 — Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Configure Gemini API key (see below)

### Step 5 — Train the ML model

```bash
python train_model.py
```

This generates 5,000 synthetic patient records, trains a Random Forest classifier, evaluates it, and saves the model to `models/health_model.pkl`.

> **Note**: If you skip this step, the model will be trained automatically the first time you run the app.

### Step 6 — Run the application

```bash
streamlit run app.py
```

The app will open automatically at `http://localhost:8501`.

---

## 🔑 Gemini API Setup

1. Go to [Google AI Studio](https://aistudio.google.com/app/apikey)
2. Create a new API key (free tier available)
3. Open `config.py` and replace the placeholder:

```python
GEMINI_API_KEY = "YOUR_ACTUAL_API_KEY_HERE"
```

Or set it as an environment variable:

```bash
# Windows
set GEMINI_API_KEY=your_key_here

# macOS / Linux
export GEMINI_API_KEY=your_key_here
```

> **Fallback**: If no valid API key is provided, the app uses a built-in rule-based system for medical remarks — the app still works fully.

---

## 🗄️ Database Setup

The SQLite database is created automatically at `data/patient_data.db` when the app first runs. No manual setup is required.

### Schema

```sql
CREATE TABLE patients (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT    NOT NULL,
    dob         TEXT    NOT NULL,
    email       TEXT    UNIQUE,
    glucose     REAL,
    haemoglobin REAL,
    cholesterol REAL,
    risk_level  TEXT,
    remarks     TEXT,
    created_at  DATETIME DEFAULT CURRENT_TIMESTAMP
);
```

---

## 🤖 Machine Learning Details

| Property | Value |
|---|---|
| Algorithm | Random Forest Classifier |
| Training samples | 5,000 (synthetic) |
| Features | Glucose, Haemoglobin, Cholesterol |
| Classes | 5 (Healthy, Diabetes Risk, Anemia Risk, Heart Disease Risk, High Risk) |
| Train/Test split | 80 / 20 |
| Typical accuracy | ~95–98% |
| Model file | `models/health_model.pkl` |

### Risk Classes & Typical Ranges

| Class | Label | Glucose | Haemoglobin | Cholesterol |
|---|---|---|---|---|
| 0 | Healthy | 70–99 | 12–17.5 | < 200 |
| 1 | Diabetes Risk | 100–250 | 10–16 | 150–300 |
| 2 | Anemia Risk | 60–120 | 5–11.9 | 120–230 |
| 3 | Heart Disease Risk | 80–160 | 10–16 | 200–350 |
| 4 | High Risk | 150–400 | 4–11 | 200–400 |

---

## 📸 Screenshots

| Dashboard | Create Patient |
|---|---|
| *(Add screenshot here)* | *(Add screenshot here)* |

| View Patients | Risk Prediction |
|---|---|
| *(Add screenshot here)* | *(Add screenshot here)* |

---

## 🔮 Future Enhancements

- [ ] Multi-user authentication with role-based access
- [ ] Additional blood markers (HbA1c, BMI, blood pressure)
- [ ] REST API layer (FastAPI) for mobile app integration
- [ ] FHIR-compliant data export
- [ ] Email alert system for high-risk patients
- [ ] Longitudinal patient tracking with trend graphs
- [ ] Docker containerisation
- [ ] Cloud deployment (AWS / GCP / Azure)
- [ ] Integration with lab information systems (LIS)

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgements

- [Streamlit](https://streamlit.io) — frontend framework
- [scikit-learn](https://scikit-learn.org) — machine learning
- [Google Gemini](https://ai.google.dev) — generative AI
- [Plotly](https://plotly.com) — interactive visualizations
- [ReportLab](https://www.reportlab.com) — PDF generation
