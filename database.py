"""
database.py - SQLite Database Layer
AI-Powered Health Prediction Application
"""

import sqlite3
import os
from datetime import datetime
from typing import Optional, List, Dict, Any, Tuple
import pandas as pd

from config import DB_PATH


# ─────────────────────────────────────────────
# Database Initialization
# ─────────────────────────────────────────────

def init_db() -> None:
    """Initialize the SQLite database and create tables if they don't exist."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    with _get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS patients (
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
            )
        """)
        conn.commit()


def _get_connection() -> sqlite3.Connection:
    """Return a SQLite connection with row_factory set."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


# ─────────────────────────────────────────────
# CREATE
# ─────────────────────────────────────────────

def create_patient(
    name: str,
    dob: str,
    email: str,
    glucose: float,
    haemoglobin: float,
    cholesterol: float,
    risk_level: str,
    remarks: str,
) -> Tuple[bool, str]:
    """
    Insert a new patient record into the database.

    Returns:
        (success: bool, message: str)
    """
    try:
        with _get_connection() as conn:
            conn.execute(
                """
                INSERT INTO patients
                    (name, dob, email, glucose, haemoglobin, cholesterol, risk_level, remarks, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    name.strip(),
                    dob,
                    email.strip().lower(),
                    glucose,
                    haemoglobin,
                    cholesterol,
                    risk_level,
                    remarks,
                    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                ),
            )
            conn.commit()
        return True, "Patient record created successfully."
    except sqlite3.IntegrityError:
        return False, f"A patient with email '{email}' already exists."
    except Exception as exc:
        return False, f"Database error: {exc}"


# ─────────────────────────────────────────────
# READ
# ─────────────────────────────────────────────

def get_all_patients() -> pd.DataFrame:
    """Fetch all patient records as a DataFrame."""
    try:
        with _get_connection() as conn:
            df = pd.read_sql_query(
                "SELECT * FROM patients ORDER BY created_at DESC", conn
            )
        return df
    except Exception:
        return pd.DataFrame()


def get_patient_by_id(patient_id: int) -> Optional[Dict[str, Any]]:
    """Fetch a single patient by primary key."""
    try:
        with _get_connection() as conn:
            row = conn.execute(
                "SELECT * FROM patients WHERE id = ?", (patient_id,)
            ).fetchone()
        return dict(row) if row else None
    except Exception:
        return None


def search_patients(query: str) -> pd.DataFrame:
    """Search patients by name or email (case-insensitive)."""
    try:
        pattern = f"%{query.strip()}%"
        with _get_connection() as conn:
            df = pd.read_sql_query(
                """
                SELECT * FROM patients
                WHERE name LIKE ? OR email LIKE ?
                ORDER BY created_at DESC
                """,
                conn,
                params=(pattern, pattern),
            )
        return df
    except Exception:
        return pd.DataFrame()


def get_patient_ids_and_names() -> List[Dict[str, Any]]:
    """Return list of {id, name} for all patients."""
    try:
        with _get_connection() as conn:
            rows = conn.execute(
                "SELECT id, name, email FROM patients ORDER BY name"
            ).fetchall()
        return [dict(r) for r in rows]
    except Exception:
        return []


# ─────────────────────────────────────────────
# UPDATE
# ─────────────────────────────────────────────

def update_patient(
    patient_id: int,
    name: str,
    dob: str,
    email: str,
    glucose: float,
    haemoglobin: float,
    cholesterol: float,
    risk_level: str,
    remarks: str,
) -> Tuple[bool, str]:
    """
    Update an existing patient record.

    Returns:
        (success: bool, message: str)
    """
    try:
        with _get_connection() as conn:
            conn.execute(
                """
                UPDATE patients SET
                    name        = ?,
                    dob         = ?,
                    email       = ?,
                    glucose     = ?,
                    haemoglobin = ?,
                    cholesterol = ?,
                    risk_level  = ?,
                    remarks     = ?
                WHERE id = ?
                """,
                (
                    name.strip(),
                    dob,
                    email.strip().lower(),
                    glucose,
                    haemoglobin,
                    cholesterol,
                    risk_level,
                    remarks,
                    patient_id,
                ),
            )
            conn.commit()
        return True, "Patient record updated successfully."
    except sqlite3.IntegrityError:
        return False, f"Another patient with email '{email}' already exists."
    except Exception as exc:
        return False, f"Database error: {exc}"


# ─────────────────────────────────────────────
# DELETE
# ─────────────────────────────────────────────

def delete_patient(patient_id: int) -> Tuple[bool, str]:
    """
    Delete a patient record by ID.

    Returns:
        (success: bool, message: str)
    """
    try:
        with _get_connection() as conn:
            conn.execute("DELETE FROM patients WHERE id = ?", (patient_id,))
            conn.commit()
        return True, "Patient record deleted successfully."
    except Exception as exc:
        return False, f"Database error: {exc}"


# ─────────────────────────────────────────────
# ANALYTICS HELPERS
# ─────────────────────────────────────────────

def get_dashboard_stats() -> Dict[str, Any]:
    """Aggregate statistics for the dashboard."""
    try:
        with _get_connection() as conn:
            stats = conn.execute(
                """
                SELECT
                    COUNT(*)                                AS total_patients,
                    SUM(CASE WHEN risk_level='Healthy' THEN 1 ELSE 0 END) AS healthy,
                    SUM(CASE WHEN risk_level='High Risk' THEN 1 ELSE 0 END) AS high_risk,
                    ROUND(AVG(glucose), 1)      AS avg_glucose,
                    ROUND(AVG(cholesterol), 1)  AS avg_cholesterol,
                    ROUND(AVG(haemoglobin), 1)  AS avg_haemoglobin
                FROM patients
                """
            ).fetchone()
        return dict(stats) if stats else {}
    except Exception:
        return {}


def get_risk_distribution() -> pd.DataFrame:
    """Return count per risk level."""
    try:
        with _get_connection() as conn:
            df = pd.read_sql_query(
                """
                SELECT risk_level, COUNT(*) AS count
                FROM patients
                GROUP BY risk_level
                ORDER BY count DESC
                """,
                conn,
            )
        return df
    except Exception:
        return pd.DataFrame()


def get_monthly_trend() -> pd.DataFrame:
    """Return monthly patient registration count."""
    try:
        with _get_connection() as conn:
            df = pd.read_sql_query(
                """
                SELECT
                    strftime('%Y-%m', created_at) AS month,
                    COUNT(*) AS count
                FROM patients
                GROUP BY month
                ORDER BY month
                """,
                conn,
            )
        return df
    except Exception:
        return pd.DataFrame()


def backup_database(backup_path: str) -> Tuple[bool, str]:
    """Create a backup copy of the database."""
    try:
        import shutil
        shutil.copy2(DB_PATH, backup_path)
        return True, f"Database backed up to {backup_path}"
    except Exception as exc:
        return False, str(exc)
