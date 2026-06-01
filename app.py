"""
app.py - Main Streamlit Application
AI-Powered Health Prediction Application
"""

import io
import os
import re
import time
from datetime import date, datetime
from typing import Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import database as db
from config import (
    APP_ICON,
    APP_NAME,
    APP_VERSION,
    NORMAL_RANGES,
    PAGE_SIZE,
    RISK_COLORS,
    RISK_ICONS,
    RISK_LABELS,
)
from model import generate_ai_remarks, predict_risk, predict_risk_proba

# ─────────────────────────────────────────────
# Page Config — MUST be first Streamlit call
# ─────────────────────────────────────────────
st.set_page_config(
    page_title=APP_NAME,
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────
# Bootstrap DB
# ─────────────────────────────────────────────
db.init_db()

# ─────────────────────────────────────────────
# Session State Defaults
# ─────────────────────────────────────────────
if "theme" not in st.session_state:
    st.session_state.theme = "dark"
if "page" not in st.session_state:
    st.session_state.page = "Dashboard"
if "view_page" not in st.session_state:
    st.session_state.view_page = 0
if "delete_confirm" not in st.session_state:
    st.session_state.delete_confirm = None


# ─────────────────────────────────────────────
# CSS Theme
# ─────────────────────────────────────────────

def _css(dark: bool) -> str:
    if dark:
        bg      = "#0f1117"
        card_bg = "#1a1d26"
        border  = "#2d3047"
        txt     = "#fdfdfe"
        sub_txt = "#f7f8fc"
        input_bg= "#252836"
        accent  = "#5c6bc0"
        accent2 = "#7e57c2"
        sidebar = "#13151f"
    else:
        bg      = "#f0f2f8"
        card_bg = "#ffffff"
        border  = "#c5cae9"
        txt     = "#1a1d2e"
        sub_txt = "#5c6bc0"
        input_bg= "#eef0fb"
        accent  = "#3949ab"
        accent2 = "#7e57c2"
        sidebar = "#e8eaf6"

    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {{
    font-family: 'DM Sans', sans-serif;
    background-color: {bg};
    color: {txt};
}}
h1, h2, h3, h4, h5, h6 {{
    font-family: 'Space Grotesk', sans-serif;
    color: {txt};
}}

/* Sidebar */
section[data-testid="stSidebar"] {{
    background-color: {sidebar} !important;
    border-right: 1px solid {border};
}}
section[data-testid="stSidebar"] * {{
    color: {txt} !important;
}}

/* Main background */
.main .block-container {{
    background-color: {bg};
    padding: 1.5rem 2rem;
}}

/* Cards */
.metric-card {{
    background: {card_bg};
    border: 1px solid {border};
    border-radius: 14px;
    padding: 1.2rem 1.4rem;
    text-align: center;
    transition: transform 0.2s, box-shadow 0.2s;
}}
.metric-card:hover {{
    transform: translateY(-3px);
    box-shadow: 0 8px 24px rgba(92,107,192,0.15);
}}
.metric-card .metric-value {{
    font-size: 2rem;
    font-weight: 700;
    font-family: 'Space Grotesk', sans-serif;
    color: {accent};
}}
.metric-card .metric-label {{
    font-size: 0.78rem;
    color: {sub_txt};
    text-transform: uppercase;
    letter-spacing: 0.08em;
    margin-top: 0.2rem;
}}

/* Section headings */
.section-title {{
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.25rem;
    font-weight: 600;
    color: {txt};
    margin-bottom: 1rem;
    padding-bottom: 0.5rem;
    border-bottom: 2px solid {accent};
}}

/* Risk badges */
.risk-badge {{
    display: inline-block;
    padding: 3px 12px;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.04em;
}}

/* Forms */
div[data-testid="stForm"] {{
    background: {card_bg};
    border: 1px solid {border};
    border-radius: 16px;
    padding: 1.5rem;
}}
input, textarea, select {{
    background-color: {input_bg} !important;
    color: {txt} !important;
    border-radius: 8px !important;
    border: 1px solid {border} !important;
}}

/* Buttons */
/* Form field labels — force white in dark mode */
label,
div[data-testid="stWidgetLabel"] p,
div[data-testid="stWidgetLabel"] label,
div[class*="stTextInput"] > label,
div[class*="stNumberInput"] > label,
div[class*="stDateInput"] > label,
div[class*="stSelectbox"] > label,
div[class*="stTextArea"] > label {{
    color: {txt} !important;
    font-weight: 500 !important;
}}
.stButton > button {{
    background: linear-gradient(135deg, {accent}, {accent2});
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    font-family: 'DM Sans', sans-serif;
    transition: opacity 0.2s, transform 0.15s;
}}
.stButton > button:hover {{
    opacity: 0.9;
    transform: translateY(-1px);
}}

/* Dataframe */
.stDataFrame {{
    border: 1px solid {border};
    border-radius: 10px;
    overflow: hidden;
}}

/* Alerts */
.stSuccess, .stError, .stWarning, .stInfo {{
    border-radius: 10px !important;
}}

/* Divider */
hr {{
    border-color: {border};
}}

/* Scrollbar */
::-webkit-scrollbar {{ width: 6px; height: 6px; }}
::-webkit-scrollbar-track {{ background: {bg}; }}
::-webkit-scrollbar-thumb {{ background: {border}; border-radius: 3px; }}
</style>
"""


st.markdown(_css(st.session_state.theme == "dark"), unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Validation Helpers
# ─────────────────────────────────────────────

def _validate_email(email: str) -> bool:
    pattern = r"^[a-zA-Z0-9_.+\-]+@[a-zA-Z0-9\-]+\.[a-zA-Z0-9.\-]+$"
    return bool(re.match(pattern, email.strip()))


def _validate_dob(dob_val) -> bool:
    if isinstance(dob_val, date):
        return dob_val <= date.today()
    return False


def _validate_positive(val: float, name: str) -> Optional[str]:
    if val is None:
        return f"{name} cannot be empty."
    if val <= 0:
        return f"{name} must be a positive number."
    return None


# ─────────────────────────────────────────────
# PDF Report Helper
# ─────────────────────────────────────────────

def _generate_pdf_report(patient: dict) -> bytes:
    """Generate a simple PDF report for a patient."""
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib import colors
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
        from reportlab.lib.units import cm

        buf = io.BytesIO()
        doc = SimpleDocTemplate(buf, pagesize=A4, topMargin=2*cm, bottomMargin=2*cm,
                                leftMargin=2*cm, rightMargin=2*cm)
        styles = getSampleStyleSheet()
        story = []

        # Title
        title_style = ParagraphStyle("title", parent=styles["Heading1"],
                                      fontSize=20, spaceAfter=6,
                                      textColor=colors.HexColor("#3949ab"))
        story.append(Paragraph(f"🏥 {APP_NAME} — Patient Report", title_style))
        story.append(Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}", styles["Normal"]))
        story.append(Spacer(1, 0.5*cm))

        # Patient info table
        info_data = [
            ["Field", "Value"],
            ["Patient ID", str(patient.get("id", ""))],
            ["Name", patient.get("name", "")],
            ["Date of Birth", patient.get("dob", "")],
            ["Email", patient.get("email", "")],
            ["Registered", patient.get("created_at", "")],
        ]
        t = Table(info_data, colWidths=[5*cm, 12*cm])
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#3949ab")),
            ("TEXTCOLOR",  (0, 0), (-1, 0), colors.white),
            ("FONTNAME",   (0, 0), (-1, 0), "Helvetica-Bold"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#f0f2f8"), colors.white]),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#c5cae9")),
            ("FONTSIZE", (0, 0), (-1, -1), 10),
            ("ROWPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(t)
        story.append(Spacer(1, 0.5*cm))

        # Blood metrics table
        metrics_data = [
            ["Blood Metric", "Value", "Normal Range"],
            ["Glucose (mg/dL)",      str(patient.get("glucose", "")),      "70–99"],
            ["Haemoglobin (g/dL)",   str(patient.get("haemoglobin", "")),  "12–17.5"],
            ["Cholesterol (mg/dL)",  str(patient.get("cholesterol", "")),  "< 200"],
        ]
        t2 = Table(metrics_data, colWidths=[6*cm, 5*cm, 6*cm])
        t2.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#5c6bc0")),
            ("TEXTCOLOR",  (0, 0), (-1, 0), colors.white),
            ("FONTNAME",   (0, 0), (-1, 0), "Helvetica-Bold"),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.HexColor("#f0f2f8"), colors.white]),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#c5cae9")),
            ("FONTSIZE", (0, 0), (-1, -1), 10),
            ("ROWPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(t2)
        story.append(Spacer(1, 0.5*cm))

        risk = patient.get("risk_level", "Unknown")
        story.append(Paragraph(f"<b>Predicted Risk Level:</b> {RISK_ICONS.get(risk, '')} {risk}", styles["Heading3"]))
        story.append(Spacer(1, 0.3*cm))
        story.append(Paragraph("<b>AI Medical Remarks:</b>", styles["Heading3"]))
        story.append(Paragraph(patient.get("remarks", "No remarks available."), styles["Normal"]))
        story.append(Spacer(1, 0.5*cm))
        story.append(Paragraph(
            "<i>Disclaimer: This report is AI-generated for informational purposes only. "
            "Please consult a qualified healthcare professional for diagnosis and treatment.</i>",
            styles["Italic"],
        ))

        doc.build(story)
        return buf.getvalue()
    except ImportError:
        return b""


# ─────────────────────────────────────────────
# Chart Helpers
# ─────────────────────────────────────────────

_CHART_BG = "rgba(0,0,0,0)"

def _layout_base() -> dict:
    font_color = "#ffffff" if st.session_state.theme == "dark" else "#1a1d2e"
    grid_color = "rgba(255,255,255,0.08)" if st.session_state.theme == "dark" else "rgba(0,0,0,0.08)"
    return dict(
        paper_bgcolor=_CHART_BG,
        plot_bgcolor=_CHART_BG,
        font=dict(family="DM Sans", color=font_color, size=13),
        title_font=dict(family="Space Grotesk", color=font_color, size=16),
        legend=dict(font=dict(color=font_color)),
        xaxis=dict(tickfont=dict(color=font_color), title_font=dict(color=font_color), gridcolor=grid_color),
        yaxis=dict(tickfont=dict(color=font_color), title_font=dict(color=font_color), gridcolor=grid_color),
        margin=dict(l=20, r=20, t=50, b=20),
    )

def chart_risk_bar(df: pd.DataFrame) -> go.Figure:
    colors_list = [RISK_COLORS.get(r, "#5c6bc0") for r in df["risk_level"]]
    fig = go.Figure(go.Bar(
        x=df["risk_level"],
        y=df["count"],
        marker_color=colors_list,
        text=df["count"],
        textposition="outside",
    ))
    fig.update_layout(title="Risk Distribution", xaxis_title="Risk Level",
                      yaxis_title="Patients", **_layout_base())
    return fig


def chart_risk_pie(df: pd.DataFrame) -> go.Figure:
    colors_list = [RISK_COLORS.get(r, "#5c6bc0") for r in df["risk_level"]]
    fig = go.Figure(go.Pie(
        labels=df["risk_level"],
        values=df["count"],
        marker=dict(colors=colors_list),
        hole=0.4,
        textinfo="label+percent",
    ))
    fig.update_layout(title="Health Risk Breakdown", **_layout_base())
    return fig


def chart_monthly_trend(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure(go.Scatter(
        x=df["month"],
        y=df["count"],
        mode="lines+markers",
        line=dict(color="#5c6bc0", width=2.5),
        marker=dict(size=7, color="#7e57c2"),
        fill="tozeroy",
        fillcolor="rgba(92,107,192,0.12)",
    ))
    fig.update_layout(title="Monthly Patient Registrations",
                      xaxis_title="Month", yaxis_title="Count", **_layout_base())
    return fig


def chart_avg_metrics(stats: dict) -> go.Figure:
    metrics = ["avg_glucose", "avg_cholesterol", "avg_haemoglobin"]
    labels  = ["Avg Glucose\n(mg/dL)", "Avg Cholesterol\n(mg/dL)", "Avg Haemoglobin\n(g/dL)"]
    values  = [stats.get(m, 0) or 0 for m in metrics]
    colors_list = ["#5c6bc0", "#ef4444", "#22c55e"]
    fig = go.Figure(go.Bar(
        x=labels, y=values,
        marker_color=colors_list,
        text=[f"{v:.1f}" for v in values],
        textposition="outside",
    ))
    fig.update_layout(title="Average Blood Metrics", **_layout_base())
    return fig


def chart_probability_radar(proba: dict) -> go.Figure:
    labels = list(proba.keys())
    values = list(proba.values())
    fig = go.Figure(go.Scatterpolar(
        r=values + [values[0]],
        theta=labels + [labels[0]],
        fill="toself",
        fillcolor="rgba(92,107,192,0.25)",
        line=dict(color="#5c6bc0"),
    ))
    fig.update_layout(title="Risk Probability Profile",
                      polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
                      **_layout_base())
    return fig


# ─────────────────────────────────────────────
# Sidebar Navigation
# ─────────────────────────────────────────────

def _sidebar():
    with st.sidebar:
        st.markdown(f"## {APP_ICON} {APP_NAME}")
        st.markdown(f"<span style='font-size:0.75rem;color:#9fa8da;'>v{APP_VERSION}</span>", unsafe_allow_html=True)
        st.divider()

        pages = {
            "Dashboard":       "📊",
            "Create Patient":  "➕",
            "View Patients":   "📋",
            "Update Patient":  "✏️",
            "Delete Patient":  "🗑️",
        }
        for page, icon in pages.items():
            active = st.session_state.page == page
            label = f"{icon}  **{page}**" if active else f"{icon}  {page}"
            if st.button(label, key=f"nav_{page}", use_container_width=True):
                st.session_state.page = page
                st.rerun()

        st.divider()

        # Theme toggle
        theme_label = "☀️ Light Mode" if st.session_state.theme == "dark" else "🌙 Dark Mode"
        if st.button(theme_label, use_container_width=True):
            st.session_state.theme = "light" if st.session_state.theme == "dark" else "dark"
            st.rerun()

        # DB Backup
        st.markdown("---")
        if st.button("💾 Backup Database", use_container_width=True):
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_path = f"data/backup_{ts}.db"
            ok, msg = db.backup_database(backup_path)
            st.success(msg) if ok else st.error(msg)

        st.markdown(
            f"<div style='text-align:center;font-size:0.7rem;color:#9fa8da;margin-top:1rem;'>"
            f"Built with ❤️ using Streamlit & Gemini AI</div>",
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────
# PAGE: Dashboard
# ─────────────────────────────────────────────

def page_dashboard():
    st.markdown('<div class="section-title">📊 Dashboard</div>', unsafe_allow_html=True)

    stats = db.get_dashboard_stats()
    if not stats:
        st.info("No patient data yet. Create a patient record to see analytics.")
        return

    # Metrics row
    cols = st.columns(6)
    metric_data = [
        ("Total Patients",     stats.get("total_patients", 0),  "👥"),
        ("Healthy",            stats.get("healthy", 0),         "✅"),
        ("High Risk",          stats.get("high_risk", 0),       "🚨"),
        ("Avg Glucose",        f"{stats.get('avg_glucose', 0)} mg/dL",   "🩸"),
        ("Avg Cholesterol",    f"{stats.get('avg_cholesterol', 0)} mg/dL","❤️"),
        ("Avg Haemoglobin",    f"{stats.get('avg_haemoglobin', 0)} g/dL","💉"),
    ]
    for col, (label, value, icon) in zip(cols, metric_data):
        with col:
            st.markdown(
                f'<div class="metric-card">'
                f'<div style="font-size:1.5rem">{icon}</div>'
                f'<div class="metric-value">{value}</div>'
                f'<div class="metric-label">{label}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)

    # Charts row 1
    risk_df = db.get_risk_distribution()
    col1, col2 = st.columns(2)
    with col1:
        if not risk_df.empty:
            st.plotly_chart(chart_risk_bar(risk_df), use_container_width=True)
    with col2:
        if not risk_df.empty:
            st.plotly_chart(chart_risk_pie(risk_df), use_container_width=True)

    # Charts row 2
    monthly_df = db.get_monthly_trend()
    col3, col4 = st.columns(2)
    with col3:
        if not monthly_df.empty:
            st.plotly_chart(chart_monthly_trend(monthly_df), use_container_width=True)
        else:
            st.info("No monthly trend data available.")
    with col4:
        st.plotly_chart(chart_avg_metrics(stats), use_container_width=True)

    # Recent Records
    st.markdown('<div class="section-title">🕐 Recent Records</div>', unsafe_allow_html=True)
    all_df = db.get_all_patients()
    if not all_df.empty:
        display = all_df.head(5)[["id", "name", "email", "risk_level", "glucose", "haemoglobin", "cholesterol", "created_at"]].copy()
        st.dataframe(display, use_container_width=True, hide_index=True)

    # High-Risk Summary
    if not all_df.empty:
        high_risk = all_df[all_df["risk_level"].isin(["High Risk", "Heart Disease Risk"])]
        if not high_risk.empty:
            st.markdown('<div class="section-title">🚨 High-Risk Patient Summary</div>', unsafe_allow_html=True)
            st.dataframe(
                high_risk[["id", "name", "email", "risk_level", "glucose", "haemoglobin", "cholesterol"]],
                use_container_width=True,
                hide_index=True,
            )


# ─────────────────────────────────────────────
# PAGE: Create Patient
# ─────────────────────────────────────────────

def page_create():
    st.markdown('<div class="section-title">➕ Create New Patient</div>', unsafe_allow_html=True)

    with st.form("create_form", clear_on_submit=True):
        col1, col2 = st.columns(2)
        with col1:
            name  = st.text_input("Full Name *", placeholder="John Doe")
            email = st.text_input("Email *", placeholder="john@example.com")
            glucose = st.number_input("Glucose (mg/dL) *", min_value=0.0, max_value=600.0, value=90.0, step=0.1)
        with col2:
            dob   = st.date_input("Date of Birth *", value=date(1990, 1, 1),
                                  min_value=date(1900, 1, 1), max_value=date.today())
            haemoglobin  = st.number_input("Haemoglobin (g/dL) *", min_value=0.0, max_value=25.0, value=14.0, step=0.1)
            cholesterol  = st.number_input("Cholesterol (mg/dL) *", min_value=0.0, max_value=600.0, value=180.0, step=0.1)

        # Normal range hints
        with st.expander("ℹ️ Normal Reference Ranges"):
            c1, c2, c3 = st.columns(3)
            c1.metric("Glucose",     "70–99 mg/dL")
            c2.metric("Haemoglobin", "12–17.5 g/dL")
            c3.metric("Cholesterol", "< 200 mg/dL")

        submitted = st.form_submit_button("🔬 Predict & Save", use_container_width=True)

    if submitted:
        # Validation
        errors = []
        if not name.strip():
            errors.append("Name is required.")
        if not _validate_email(email):
            errors.append("Invalid email address format.")
        if not _validate_dob(dob):
            errors.append("Date of birth cannot be in the future.")
        for val, label in [(glucose, "Glucose"), (haemoglobin, "Haemoglobin"), (cholesterol, "Cholesterol")]:
            err = _validate_positive(val, label)
            if err:
                errors.append(err)

        if errors:
            for e in errors:
                st.error(e)
            return

        # Prediction
        with st.spinner("🔬 Analysing blood values…"):
            risk = predict_risk(glucose, haemoglobin, cholesterol)
            proba = predict_risk_proba(glucose, haemoglobin, cholesterol)
            time.sleep(0.3)

        with st.spinner("🤖 Generating AI remarks…"):
            remarks = generate_ai_remarks(glucose, haemoglobin, cholesterol, risk)
            time.sleep(0.3)

        ok, msg = db.create_patient(
            name=name, dob=str(dob), email=email,
            glucose=glucose, haemoglobin=haemoglobin, cholesterol=cholesterol,
            risk_level=risk, remarks=remarks,
        )

        if ok:
            color = RISK_COLORS.get(risk, "#5c6bc0")
            icon  = RISK_ICONS.get(risk, "")
            st.success("✅ Patient record saved successfully!")
            st.markdown(
                f'<div style="background:{color}22;border:1.5px solid {color};'
                f'border-radius:12px;padding:1rem;">'
                f'<b style="color:{color};">{icon} Predicted Risk: {risk}</b>'
                f'<p style="margin-top:0.5rem;color:{"#e8eaf6" if st.session_state.theme=="dark" else "#1a1d2e"};">'
                f'{remarks}</p></div>',
                unsafe_allow_html=True,
            )
            st.plotly_chart(chart_probability_radar(proba), use_container_width=True)
        else:
            st.error(msg)


# ─────────────────────────────────────────────
# PAGE: View Patients
# ─────────────────────────────────────────────

def page_view():
    st.markdown('<div class="section-title">📋 Patient Records</div>', unsafe_allow_html=True)

    # Search + Filter row
    col_s, col_f, col_sort = st.columns([3, 2, 2])
    with col_s:
        search_q = st.text_input("🔍 Search by name or email", placeholder="Type to search…", label_visibility="collapsed")
    with col_f:
        risk_filter = st.selectbox("Filter by Risk", ["All"] + list(RISK_LABELS.values()), label_visibility="collapsed")
    with col_sort:
        sort_col = st.selectbox("Sort by", ["created_at", "name", "glucose", "cholesterol", "haemoglobin"], label_visibility="collapsed")

    # Fetch data
    if search_q:
        df = db.search_patients(search_q)
    else:
        df = db.get_all_patients()

    if df.empty:
        st.info("No patient records found.")
        return

    # Apply risk filter
    if risk_filter != "All":
        df = df[df["risk_level"] == risk_filter]

    # Sort
    if sort_col in df.columns:
        df = df.sort_values(sort_col, ascending=(sort_col == "name"))

    # CSV Export
    csv_bytes = df.to_csv(index=False).encode()
    st.download_button(
        label="⬇️ Export CSV",
        data=csv_bytes,
        file_name=f"patients_{datetime.now().strftime('%Y%m%d')}.csv",
        mime="text/csv",
    )

    # Pagination
    total = len(df)
    n_pages = max(1, (total - 1) // PAGE_SIZE + 1)
    col_p1, col_p2, col_p3 = st.columns([1, 3, 1])
    with col_p1:
        if st.button("◀ Prev") and st.session_state.view_page > 0:
            st.session_state.view_page -= 1
    with col_p2:
        st.markdown(
            f"<div style='text-align:center;padding-top:0.4rem;'>Page {st.session_state.view_page+1} / {n_pages} &nbsp;|&nbsp; {total} records</div>",
            unsafe_allow_html=True,
        )
    with col_p3:
        if st.button("Next ▶") and st.session_state.view_page < n_pages - 1:
            st.session_state.view_page += 1

    start = st.session_state.view_page * PAGE_SIZE
    page_df = df.iloc[start: start + PAGE_SIZE].copy()

    # Display dataframe
    display_cols = ["id", "name", "email", "dob", "glucose", "haemoglobin", "cholesterol", "risk_level", "created_at"]
    display_df = page_df[[c for c in display_cols if c in page_df.columns]]
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    # Expandable detail view
    with st.expander("📄 View Patient Details & Download Report"):
        ids = page_df["id"].tolist()
        names = page_df["name"].tolist()
        options = [f"ID {i} — {n}" for i, n in zip(ids, names)]
        selected = st.selectbox("Select patient", options)
        if selected:
            pid = int(selected.split(" ")[1])
            patient = db.get_patient_by_id(pid)
            if patient:
                c1, c2, c3 = st.columns(3)
                c1.metric("Glucose",     f"{patient['glucose']} mg/dL")
                c2.metric("Haemoglobin", f"{patient['haemoglobin']} g/dL")
                c3.metric("Cholesterol", f"{patient['cholesterol']} mg/dL")
                risk = patient.get("risk_level", "Unknown")
                color = RISK_COLORS.get(risk, "#5c6bc0")
                icon  = RISK_ICONS.get(risk, "")
                st.markdown(
                    f'<div style="background:{color}22;border:1.5px solid {color};'
                    f'border-radius:10px;padding:0.8rem;">'
                    f'<b style="color:{color};">{icon} {risk}</b><br>'
                    f'{patient.get("remarks","")}</div>',
                    unsafe_allow_html=True,
                )
                pdf_bytes = _generate_pdf_report(patient)
                if pdf_bytes:
                    st.download_button(
                        label="📥 Download PDF Report",
                        data=pdf_bytes,
                        file_name=f"patient_{pid}_report.pdf",
                        mime="application/pdf",
                    )


# ─────────────────────────────────────────────
# PAGE: Update Patient
# ─────────────────────────────────────────────

def page_update():
    st.markdown('<div class="section-title">✏️ Update Patient Record</div>', unsafe_allow_html=True)

    patients_list = db.get_patient_ids_and_names()
    if not patients_list:
        st.info("No patient records found.")
        return

    options = {f"ID {p['id']} — {p['name']} ({p['email']})": p["id"] for p in patients_list}
    selected_label = st.selectbox("Select patient to update", list(options.keys()))
    selected_id = options[selected_label]
    patient = db.get_patient_by_id(selected_id)

    if not patient:
        st.error("Patient not found.")
        return

    st.markdown("---")
    with st.form("update_form"):
        col1, col2 = st.columns(2)
        with col1:
            name  = st.text_input("Full Name *", value=patient["name"])
            email = st.text_input("Email *", value=patient.get("email", ""))
            try:
                dob_val = datetime.strptime(patient["dob"], "%Y-%m-%d").date()
            except Exception:
                dob_val = date(1990, 1, 1)
            dob = st.date_input("Date of Birth *", value=dob_val,
                                min_value=date(1900, 1, 1), max_value=date.today())
        with col2:
            glucose     = st.number_input("Glucose (mg/dL) *",     min_value=0.0, max_value=600.0, value=float(patient.get("glucose", 90)), step=0.1)
            haemoglobin = st.number_input("Haemoglobin (g/dL) *",  min_value=0.0, max_value=25.0,  value=float(patient.get("haemoglobin", 14)), step=0.1)
            cholesterol = st.number_input("Cholesterol (mg/dL) *", min_value=0.0, max_value=600.0, value=float(patient.get("cholesterol", 180)), step=0.1)

        submitted = st.form_submit_button("🔄 Recalculate & Update", use_container_width=True)

    if submitted:
        errors = []
        if not name.strip():
            errors.append("Name is required.")
        if not _validate_email(email):
            errors.append("Invalid email address.")
        if not _validate_dob(dob):
            errors.append("Date of birth cannot be in the future.")
        for val, label in [(glucose, "Glucose"), (haemoglobin, "Haemoglobin"), (cholesterol, "Cholesterol")]:
            err = _validate_positive(val, label)
            if err:
                errors.append(err)

        if errors:
            for e in errors:
                st.error(e)
            return

        with st.spinner("🔬 Recalculating risk…"):
            risk    = predict_risk(glucose, haemoglobin, cholesterol)
            remarks = generate_ai_remarks(glucose, haemoglobin, cholesterol, risk)

        ok, msg = db.update_patient(
            patient_id=selected_id, name=name, dob=str(dob), email=email,
            glucose=glucose, haemoglobin=haemoglobin, cholesterol=cholesterol,
            risk_level=risk, remarks=remarks,
        )
        if ok:
            st.success(msg)
            color = RISK_COLORS.get(risk, "#5c6bc0")
            icon  = RISK_ICONS.get(risk, "")
            st.markdown(
                f'<div style="background:{color}22;border:1.5px solid {color};'
                f'border-radius:10px;padding:0.8rem;">'
                f'<b style="color:{color};">{icon} Updated Risk: {risk}</b><br>'
                f'{remarks}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.error(msg)


# ─────────────────────────────────────────────
# PAGE: Delete Patient
# ─────────────────────────────────────────────

def page_delete():
    st.markdown('<div class="section-title">🗑️ Delete Patient Record</div>', unsafe_allow_html=True)

    patients_list = db.get_patient_ids_and_names()
    if not patients_list:
        st.info("No patient records found.")
        return

    options = {f"ID {p['id']} — {p['name']} ({p['email']})": p["id"] for p in patients_list}
    selected_label = st.selectbox("Select patient to delete", list(options.keys()))
    selected_id = options[selected_label]
    patient = db.get_patient_by_id(selected_id)

    if patient:
        st.markdown("---")
        col1, col2, col3 = st.columns(3)
        col1.metric("Name",        patient["name"])
        col2.metric("Risk Level",  patient.get("risk_level", "—"))
        col3.metric("Registered",  patient.get("created_at", "—")[:10] if patient.get("created_at") else "—")

        st.warning(
            f"⚠️ You are about to permanently delete the record for **{patient['name']}** (ID: {selected_id}). "
            f"This action cannot be undone."
        )

        confirm = st.checkbox("I understand this action is irreversible.")
        if confirm:
            if st.button("🗑️ Confirm Delete", type="primary"):
                ok, msg = db.delete_patient(selected_id)
                if ok:
                    st.success(msg)
                    st.session_state.delete_confirm = None
                    time.sleep(0.5)
                    st.rerun()
                else:
                    st.error(msg)


# ─────────────────────────────────────────────
# Main Router
# ─────────────────────────────────────────────

def main():
    _sidebar()
    page = st.session_state.page

    if page == "Dashboard":
        page_dashboard()
    elif page == "Create Patient":
        page_create()
    elif page == "View Patients":
        page_view()
    elif page == "Update Patient":
        page_update()
    elif page == "Delete Patient":
        page_delete()


if __name__ == "__main__":
    main()
