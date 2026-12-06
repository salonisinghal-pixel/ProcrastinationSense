"""
ProcrastinationSense — Streamlit Dashboard

Uses the existing Phase 12 GRU model and scaler. It does not retrain the model.
"""

from pathlib import Path
import json
import math
import warnings

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

import torch
import torch.nn as nn
import joblib

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "models" / "deep_learning" / "gru_best.pt"
SCALER_PATH = ROOT / "models" / "deep_learning" / "gru_scaler.joblib"

PREDICTIONS_PATH = (
    ROOT / "outputs" / "final_validation" /
    "final_validation_predictions.csv"
)
FINAL_METRICS_PATH = (
    ROOT / "outputs" / "final_validation" / "reports" /
    "final_validation_metrics.json"
)
CLASSIFICATION_REPORT_PATH = (
    ROOT / "outputs" / "final_validation" / "reports" /
    "classification_report.csv"
)
MODEL_COMPARISON_PATH = (
    ROOT / "outputs" / "evaluation" / "reports" /
    "evaluation_model_comparison.csv"
)
FINAL_GRAPHS_DIR = (
    ROOT / "outputs" / "final_validation" / "graphs"
)

DEFAULT_THRESHOLD = 0.4772321879863739
SEQUENCE_LENGTH = 30
DEVICE = torch.device("cpu")

st.set_page_config(
    page_title="ProcrastinationSense | Student Risk Analytics",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# 2. MODEL ARCHITECTURE — MATCHES src/train_gru.py
# ============================================================

class GRUClassifier(nn.Module):
    def __init__(
        self,
        input_size=1,
        hidden_size=32,
        num_layers=1,
        dropout=0.2,
    ):
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, 1)

    def forward(self, x):
        _, hidden = self.gru(x)
        final_hidden = self.dropout(hidden[-1])
        logits = self.classifier(final_hidden)
        return logits.squeeze(1)


# ============================================================
# 3. STYLING
# ============================================================

st.markdown(
    """
    <style>
    :root {
        --ps-ink: #24203D;
        --ps-purple: #7056C9;
        --ps-lavender: #A99AE8;
        --ps-emerald: #16856F;
        --ps-emerald-dark: #116B5A;
        --ps-mint: #E7F4EF;
        --ps-bg: #F5F7F5;
        --ps-card: #FFFFFF;
        --ps-muted: #69758A;
        --ps-border: #E1E9E4;
    }

    .stApp {
        background: linear-gradient(135deg, #F5F8F6 0%, #F5F3FB 100%);
        color: var(--ps-ink);
    }
    [data-testid="stHeader"] {
        background: rgba(245, 248, 246, 0.92);
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #17152D 0%, #202B38 58%, #123D37 100%);
        border-right: 1px solid rgba(169,154,232,.18);
    }
    [data-testid="stSidebar"] * { color: #F7F6FF; }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #C8C6D8;
    }
    [data-testid="stSidebar"] .stRadio label {
        border-radius: 9px;
        padding: 5px 8px;
    }
    [data-testid="stSidebar"] .stRadio label:hover {
        background: rgba(169,154,232,.13);
    }

    .main-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: #292344;
        letter-spacing: -0.8px;
        margin-bottom: .12rem;
    }
    .sub-title {
        color: #69758A;
        margin-bottom: 1.35rem;
    }
    h1, h2, h3, h4 { color: #292344; }
    .metric-card, div[data-testid="stMetric"] {
        background: rgba(255,255,255,.96);
        border: 1px solid var(--ps-border);
        border-radius: 15px;
        padding: 15px 17px;
        box-shadow: 0 5px 18px rgba(32,43,56,.055);
    }
    .metric-label { color: var(--ps-muted); font-size: .83rem; }
    .metric-value { color: #292344; font-size: 1.68rem; font-weight: 780; }
    .metric-help { color: #849184; font-size: .76rem; }
    .section-note { color: var(--ps-muted); font-size: .9rem; }

    div.stButton > button, div.stDownloadButton > button {
        background: linear-gradient(105deg, #16856F 0%, #7056C9 100%);
        color: white;
        border: 0;
        border-radius: 10px;
        font-weight: 650;
        padding: .55rem 1rem;
        box-shadow: 0 4px 12px rgba(22,133,111,.16);
    }
    div.stButton > button:hover, div.stDownloadButton > button:hover {
        color: white;
        border: 0;
        filter: brightness(1.06);
        box-shadow: 0 6px 16px rgba(112,86,201,.22);
    }
    div[data-baseweb="tab-list"] { gap: 8px; }
    button[data-baseweb="tab"] {
        border-radius: 9px 9px 0 0;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #16856F;
        border-bottom-color: #7056C9;
    }
    input:focus, textarea:focus {
        border-color: #7056C9 !important;
        box-shadow: 0 0 0 1px #7056C9 !important;
    }
    [data-testid="stDataFrame"] {
        border: 1px solid var(--ps-border);
        border-radius: 12px;
        overflow: hidden;
    }
    hr { border-color: #DDE7E1; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 4. HELPERS
# ============================================================

@st.cache_resource
def load_model_and_scaler():
    """Load the existing checkpoint and scaler once per app session."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"GRU checkpoint not found: {MODEL_PATH}")
    if not SCALER_PATH.exists():
        raise FileNotFoundError(f"GRU scaler not found: {SCALER_PATH}")

    # The checkpoint was saved as a dictionary containing model_state_dict
    # and architecture parameters in src/train_gru.py.
    try:
        checkpoint = torch.load(
            MODEL_PATH, map_location=DEVICE, weights_only=True
        )
    except TypeError:
        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
        input_size = int(checkpoint.get("input_size", 1))
        hidden_size = int(checkpoint.get("hidden_size", 32))
        num_layers = int(checkpoint.get("num_layers", 1))
        dropout = float(checkpoint.get("dropout", 0.2))
        sequence_length = int(checkpoint.get("sequence_length", 30))
    else:
        # Fallback for a checkpoint containing only a state dictionary.
        state_dict = checkpoint
        input_size, hidden_size, num_layers, dropout = 1, 32, 1, 0.2
        sequence_length = 30

    if sequence_length != SEQUENCE_LENGTH:
        raise ValueError(
            f"Checkpoint expects {sequence_length} days, but dashboard "
            f"is configured for {SEQUENCE_LENGTH}."
        )

    model = GRUClassifier(
        input_size=input_size,
        hidden_size=hidden_size,
        num_layers=num_layers,
        dropout=dropout,
    )
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    scaler = joblib.load(SCALER_PATH)
    return model, scaler


@st.cache_data
def load_historical_predictions():
    if not PREDICTIONS_PATH.exists():
        return pd.DataFrame()

    df = pd.read_csv(PREDICTIONS_PATH, low_memory=False)

    # Normalize IDs and numeric columns without silently inventing values.
    for col in [
        "id_student", "id_assessment", "expected_target", "actual_target",
        "predicted_target", "final_predicted_target", "late_probability",
        "final_threshold",
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "late_probability" in df.columns:
        df["late_probability"] = df["late_probability"].clip(0, 1)

    # Prefer the threshold-adjusted prediction where it exists.
    if "final_predicted_target" in df.columns:
        df["dashboard_prediction"] = df["final_predicted_target"]
    elif "predicted_target" in df.columns:
        df["dashboard_prediction"] = df["predicted_target"]
    else:
        df["dashboard_prediction"] = np.nan

    if "actual_target" not in df.columns and "expected_target" in df.columns:
        df["actual_target"] = df["expected_target"]

    return df


@st.cache_data
def load_json(path_string):
    path = Path(path_string)
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except (json.JSONDecodeError, OSError):
        return {}


def format_class(value):
    if pd.isna(value):
        return "Unavailable"
    try:
        return "LATE" if int(float(value)) == 1 else "TIMELY"
    except (ValueError, TypeError):
        return str(value)


def metric_card(label, value, help_text=""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-help">{help_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def probability_band(probability):
    if probability < 0.30:
        return "Low"
    if probability < 0.60:
        return "Moderate"
    return "High"


def make_prediction(raw_clicks, model, scaler, threshold):
    """Convert 30 raw daily click counts into a GRU late probability."""
    values = np.asarray(raw_clicks, dtype=np.float32)

    if values.shape != (SEQUENCE_LENGTH,):
        raise ValueError("Exactly 30 daily click values are required.")
    if not np.isfinite(values).all():
        raise ValueError("All click values must be valid finite numbers.")
    if (values < 0).any():
        raise ValueError("Daily clicks cannot be negative.")

    # Sequence generator stores log1p(daily clicks) in X.
    transformed = np.log1p(values).reshape(-1, 1)

    # Match the scaler fitted during GRU training.
    scaled = scaler.transform(transformed).reshape(
        1, SEQUENCE_LENGTH, 1
    ).astype(np.float32)

    tensor = torch.from_numpy(scaled).to(DEVICE)

    with torch.no_grad():
        logits = model(tensor)
        probability = torch.sigmoid(logits).item()

    prediction = int(probability >= threshold)
    return probability, prediction


def show_missing_files():
    required = {
        "GRU model": MODEL_PATH,
        "GRU scaler": SCALER_PATH,
        "Historical prediction CSV": PREDICTIONS_PATH,
    }
    missing = [f"{name}: {path}" for name, path in required.items()
               if not path.exists()]
    if missing:
        st.warning(
            "Some project files are missing. Check these paths:\n\n" +
            "\n".join(f"- `{item}`" for item in missing)
        )


def show_prediction_result(probability, prediction, threshold):
    label = "LATE" if prediction == 1 else "TIMELY"
    band = probability_band(probability)

    left, right = st.columns([1, 1])
    with left:
        if prediction == 1:
            st.error(f"### Prediction: {label}")
        else:
            st.success(f"### Prediction: {label}")
        st.metric("Late probability", f"{probability:.1%}")
        st.caption(f"Decision threshold: {threshold:.6f}")
    with right:
        st.metric("Risk band", band)
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            number={"suffix": "%"},
            title={"text": "Estimated late probability"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#dc2626" if prediction else "#16856F"},
                "steps": [
                    {"range": [0, 30], "color": "#dcfce7"},
                    {"range": [30, 60], "color": "#fef3c7"},
                    {"range": [60, 100], "color": "#fee2e2"},
                ],
                "threshold": {
                    "line": {"color": "#111827", "width": 3},
                    "thickness": 0.8,
                    "value": threshold * 100,
                },
            },
        ))
        fig.update_layout(height=240, margin=dict(l=15, r=15, t=45, b=5))
        st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "The risk band is a descriptive probability grouping "
        "(Low < 30%, Moderate 30–60%, High ≥ 60%). "
        "The TIMELY/LATE decision uses the selected model threshold."
    )


# ============================================================
# 5. LOAD PROJECT DATA
# ============================================================

st.sidebar.markdown("## 🎓 ProcrastinationSense")
st.sidebar.caption("Student Assessment Risk Analytics")
page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard Overview",
        "Student Explorer",
        "New Risk Prediction",
        "Risk Analytics",
        "Model Evaluation",
        "Reports & Downloads",
    ],
)
st.sidebar.divider()
st.sidebar.caption("Dataset: Open University Learning Analytics Dataset")
st.sidebar.caption("Selected model: GRU")
st.sidebar.caption(f"Decision threshold: {DEFAULT_THRESHOLD:.6f}")

show_missing_files()
history = load_historical_predictions()
metrics_json = load_json(str(FINAL_METRICS_PATH))

# The project selection JSON is authoritative if present.
selection_json_path = ROOT / "outputs" / "optimization" / "final_model_selection.json"
selection = load_json(str(selection_json_path))
selected_model = selection.get("selected_model", "GRU")
threshold = float(selection.get("selected_threshold", DEFAULT_THRESHOLD))

# Only the GRU is wired for live inference in this dashboard.
if selected_model != "GRU":
    st.sidebar.warning(
        f"Selection file names {selected_model}; live inference here is "
        "implemented for the GRU checkpoint."
    )

# Load model only when the new-prediction page is selected.
model = scaler = None
model_error = None
if page == "New Risk Prediction":
    try:
        model, scaler = load_model_and_scaler()
        st.sidebar.success("GRU model and scaler loaded")
    except Exception as exc:
        model_error = str(exc)
        st.sidebar.error("GRU model could not be loaded")


# ============================================================
# 6. HEADER
# ============================================================

st.markdown(
    '<div class="main-title">ProcrastinationSense</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="sub-title">Predicting student assessment procrastination '
    'through temporal learning and behavioural analytics</div>',
    unsafe_allow_html=True,
)

# ============================================================
# 7. DASHBOARD OVERVIEW
# ============================================================

if page == "Dashboard Overview":
    st.subheader("Dashboard Overview")
    st.markdown(
        '<p class="section-note">A consolidated view of historical model '
        'predictions and assessment risk patterns.</p>',
        unsafe_allow_html=True,
    )

    if history.empty:
        st.info(
            "Historical predictions are not available yet. Expected file: "
            f"`{PREDICTIONS_PATH}`"
        )
    else:
        total = len(history)
        students = history["id_student"].nunique() if "id_student" in history else 0
        assessments = history["id_assessment"].nunique() if "id_assessment" in history else 0
        late_count = (
            int((history["dashboard_prediction"] == 1).sum())
            if "dashboard_prediction" in history else 0
        )
        timely_count = (
            int((history["dashboard_prediction"] == 0).sum())
            if "dashboard_prediction" in history else 0
        )
        avg_probability = (
            history["late_probability"].mean()
            if "late_probability" in history else np.nan
        )

        cols = st.columns(5)
        with cols[0]:
            metric_card("Prediction records", f"{total:,}", "Historical evaluation rows")
        with cols[1]:
            metric_card("Students", f"{students:,}", "Unique student IDs")
        with cols[2]:
            metric_card("Assessments", f"{assessments:,}", "Unique assessment IDs")
        with cols[3]:
            metric_card("Predicted late", f"{late_count:,}", "Threshold-adjusted predictions")
        with cols[4]:
            metric_card(
                "Average late probability",
                f"{avg_probability:.1%}" if pd.notna(avg_probability) else "N/A",
                "Mean model probability",
            )

        st.divider()
        left, right = st.columns(2)

        with left:
            st.markdown("#### Predicted class distribution")
            dist = pd.DataFrame({
                "Class": ["TIMELY", "LATE"],
                "Records": [timely_count, late_count],
            })
            fig = px.pie(
                dist, names="Class", values="Records", hole=0.58,
                color="Class",
                color_discrete_map={"TIMELY": "#16856F", "LATE": "#ef4444"},
            )
            fig.update_layout(margin=dict(t=20, b=10), legend_title="")
            st.plotly_chart(fig, use_container_width=True)

        with right:
            st.markdown("#### Late probability distribution")
            if "late_probability" in history:
                valid = history["late_probability"].dropna()
                fig = px.histogram(
                    valid, x=valid, nbins=30,
                    labels={"x": "Late probability", "count": "Records"},
                    color_discrete_sequence=["#7056C9"],
                )
                fig.add_vline(
                    x=threshold, line_dash="dash", line_color="#7056C9",
                    annotation_text=f"Threshold {threshold:.3f}",
                )
                fig.update_layout(showlegend=False, margin=dict(t=20, b=10))
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("late_probability column not found.")

        st.markdown("#### Recent prediction records")
        display_cols = [
            c for c in [
                "id_student", "id_assessment", "actual_target",
                "late_probability", "dashboard_prediction",
                "prediction_status", "predicted_class",
            ] if c in history.columns
        ]
        st.dataframe(
            history[display_cols].head(15),
            use_container_width=True,
            hide_index=True,
        )

    st.divider()
    st.markdown("#### Selected model performance")
    posthoc = metrics_json.get("post_hoc_test_metrics", {})
    if posthoc:
        metric_cols = st.columns(4)
        metric_values = [
            ("Accuracy", posthoc.get("Accuracy")),
            ("Balanced accuracy", posthoc.get("Balanced Accuracy")),
            ("Late recall", posthoc.get("Recall Late")),
            ("PR-AUC", posthoc.get("PR AUC")),
        ]
        for col, (label, value) in zip(metric_cols, metric_values):
            with col:
                metric_card(
                    label,
                    f"{float(value):.1%}" if value is not None else "N/A",
                    "Post-hoc test evaluation",
                )
        st.caption(
            "These are the project's previously generated post-hoc test "
            "metrics, not a fresh independent test."
        )
    else:
        st.info("Final validation metrics JSON was not found or could not be read.")


# ============================================================
# 8. STUDENT EXPLORER
# ============================================================

elif page == "Student Explorer":
    st.subheader("Student Explorer")
    st.write(
        "Search historical predictions by student ID and optionally narrow "
        "the results to one assessment."
    )

    if history.empty or "id_student" not in history.columns:
        st.warning("Historical prediction data is unavailable.")
    else:
        student_values = sorted(
            history["id_student"].dropna().astype("int64").unique().tolist()
        )
        student_text = st.text_input(
            "Enter student ID",
            placeholder="e.g. 28400",
        )

        if student_text.strip():
            try:
                student_id = int(student_text.strip())
                student_rows = history[
                    history["id_student"] == student_id
                ].copy()

                if student_rows.empty:
                    st.warning("No historical records found for this student.")
                else:
                    if "id_assessment" in student_rows.columns:
                        assessment_values = sorted(
                            student_rows["id_assessment"].dropna()
                            .astype("int64").unique().tolist()
                        )
                        chosen_assessment = st.selectbox(
                            "Filter by assessment",
                            ["All assessments"] + assessment_values,
                        )
                        if chosen_assessment != "All assessments":
                            student_rows = student_rows[
                                student_rows["id_assessment"] == chosen_assessment
                            ]

                    st.markdown(f"### Student {student_id}")
                    total_rows = len(student_rows)
                    late_rows = (
                        int((student_rows["dashboard_prediction"] == 1).sum())
                        if "dashboard_prediction" in student_rows else 0
                    )
                    avg_prob = (
                        student_rows["late_probability"].mean()
                        if "late_probability" in student_rows else np.nan
                    )

                    c1, c2, c3 = st.columns(3)
                    c1.metric("Assessment records", f"{total_rows:,}")
                    c2.metric("Predicted late", f"{late_rows:,}")
                    c3.metric(
                        "Average late probability",
                        f"{avg_prob:.1%}" if pd.notna(avg_prob) else "N/A",
                    )

                    show_cols = [
                        c for c in [
                            "id_student", "id_assessment", "expected_target",
                            "actual_target", "late_probability",
                            "final_threshold", "dashboard_prediction",
                            "prediction_status", "predicted_class",
                        ] if c in student_rows.columns
                    ]
                    st.dataframe(
                        student_rows[show_cols].sort_values(
                            "id_assessment" if "id_assessment" in show_cols else show_cols[0]
                        ),
                        use_container_width=True,
                        hide_index=True,
                    )

                    if "late_probability" in student_rows.columns:
                        chart_df = student_rows.dropna(
                            subset=["late_probability"]
                        ).copy()
                        if not chart_df.empty:
                            chart_df["assessment_label"] = (
                                chart_df["id_assessment"].astype(str)
                                if "id_assessment" in chart_df else chart_df.index.astype(str)
                            )
                            fig = px.bar(
                                chart_df,
                                x="assessment_label",
                                y="late_probability",
                                color="late_probability",
                                color_continuous_scale="RdYlGn_r",
                                range_y=[0, 1],
                                labels={
                                    "assessment_label": "Assessment",
                                    "late_probability": "Late probability",
                                },
                            )
                            fig.add_hline(
                                y=threshold, line_dash="dash",
                                annotation_text="Decision threshold",
                            )
                            st.plotly_chart(fig, use_container_width=True)

                    st.download_button(
                        "Download this student's records",
                        data=student_rows.to_csv(index=False).encode("utf-8"),
                        file_name=f"student_{student_id}_history.csv",
                        mime="text/csv",
                    )
            except ValueError:
                st.error("Enter a valid numeric student ID.")
        else:
            st.info(
                f"Historical file contains {len(student_values):,} unique "
                "student IDs. Enter an ID above to search."
            )

# ============================================================
# 9. NEW RISK PREDICTION
# ============================================================

elif page == "New Risk Prediction":
    st.subheader("New Student Risk Prediction")
    st.write(
        "Provide exactly 30 consecutive daily VLE click totals. "
        "The trained GRU estimates the probability of a late assessment."
    )

    if model_error:
        st.error(f"Model loading error: {model_error}")
        st.code(
            "Expected model: models/deep_learning/gru_best.pt\n"
            "Expected scaler: models/deep_learning/gru_scaler.joblib"
        )
    elif model is not None and scaler is not None:
        st.info(
            "Input values must be raw daily click totals (zero is allowed). "
            "The dashboard applies log1p and the saved training scaler "
            "automatically."
        )

        with st.form("manual_prediction_form"):
            student_label = st.text_input(
                "Optional student reference",
                placeholder="e.g. New student / Student 001",
            )
            assessment_label = st.text_input(
                "Optional assessment reference",
                placeholder="e.g. Assessment 1752",
            )

            default_activity = pd.DataFrame({
                "Day": np.arange(1, SEQUENCE_LENGTH + 1),
                "Daily clicks": np.zeros(SEQUENCE_LENGTH, dtype=int),
            })

            st.markdown("#### Enter 30 days of activity")
            edited = st.data_editor(
                default_activity,
                use_container_width=True,
                hide_index=True,
                num_rows="fixed",
                disabled=["Day"],
                column_config={
                    "Daily clicks": st.column_config.NumberColumn(
                        "Daily clicks",
                        min_value=0,
                        max_value=1000000,
                        step=1,
                        format="%d",
                    )
                },
            )
            submitted = st.form_submit_button(
                "Predict assessment risk",
                type="primary",
                use_container_width=True,
            )

        if submitted:
            try:
                click_values = pd.to_numeric(
                    edited["Daily clicks"], errors="raise"
                ).to_numpy(dtype=float)

                if len(click_values) != SEQUENCE_LENGTH:
                    raise ValueError("Please provide exactly 30 daily values.")
                if not np.isfinite(click_values).all():
                    raise ValueError("All daily click values must be finite.")
                if (click_values < 0).any():
                    raise ValueError("Click totals cannot be negative.")
                if not np.equal(click_values, np.floor(click_values)).all():
                    raise ValueError("Daily click totals must be whole numbers.")

                probability, prediction = make_prediction(
                    click_values, model, scaler, threshold
                )

                st.session_state["last_manual_prediction"] = {
                    "student_reference": student_label,
                    "assessment_reference": assessment_label,
                    "probability": probability,
                    "prediction": prediction,
                    "threshold": threshold,
                    "clicks": click_values.tolist(),
                }
            except Exception as exc:
                st.error(f"Prediction could not be generated: {exc}")

        result = st.session_state.get("last_manual_prediction")
        if result:
            st.divider()
            st.markdown("### Prediction result")
            if result.get("student_reference"):
                st.caption(f"Student reference: {result['student_reference']}")
            if result.get("assessment_reference"):
                st.caption(f"Assessment reference: {result['assessment_reference']}")

            show_prediction_result(
                result["probability"],
                result["prediction"],
                result["threshold"],
            )

            result_df = pd.DataFrame({
                "day": np.arange(1, SEQUENCE_LENGTH + 1),
                "daily_clicks": result["clicks"],
            })
            fig = px.line(
                result_df, x="day", y="daily_clicks", markers=True,
                labels={"day": "Day in 30-day window", "daily_clicks": "Clicks"},
            )
            fig.update_traces(line=dict(color="#7056C9", width=3))
            st.plotly_chart(fig, use_container_width=True)

            export = pd.DataFrame([{
                "student_reference": result.get("student_reference"),
                "assessment_reference": result.get("assessment_reference"),
                "late_probability": result["probability"],
                "predicted_target": result["prediction"],
                "predicted_class": format_class(result["prediction"]),
                "threshold": result["threshold"],
                "sequence_length_days": SEQUENCE_LENGTH,
            }])
            st.download_button(
                "Download prediction result",
                data=export.to_csv(index=False).encode("utf-8"),
                file_name="procrastinationsense_new_prediction.csv",
                mime="text/csv",
            )

    else:
        st.warning("The GRU model is not loaded.")


# ============================================================
# 10. RISK ANALYTICS
# ============================================================

elif page == "Risk Analytics":
    st.subheader("Risk Analytics")

    if history.empty or "late_probability" not in history.columns:
        st.warning("Historical probability data is unavailable.")
    else:
        data = history.dropna(subset=["late_probability"]).copy()
        data["risk_band"] = data["late_probability"].apply(probability_band)

        c1, c2, c3 = st.columns(3)
        c1.metric("Low risk", f"{(data['risk_band'] == 'Low').sum():,}")
        c2.metric("Moderate risk", f"{(data['risk_band'] == 'Moderate').sum():,}")
        c3.metric("High risk", f"{(data['risk_band'] == 'High').sum():,}")

        left, right = st.columns(2)
        with left:
            risk_counts = (
                data["risk_band"].value_counts()
                .reindex(["Low", "Moderate", "High"], fill_value=0)
                .rename_axis("Risk band").reset_index(name="Records")
            )
            fig = px.bar(
                risk_counts, x="Risk band", y="Records", color="Risk band",
                color_discrete_map={
                    "Low": "#16856F",
                    "Moderate": "#f59e0b",
                    "High": "#dc2626",
                },
            )
            st.plotly_chart(fig, use_container_width=True)

        with right:
            fig = px.box(
                data, y="late_probability",
                points="outliers",
                labels={"late_probability": "Late probability"},
            )
            fig.add_hline(
                y=threshold, line_dash="dash", line_color="#7056C9",
                annotation_text=f"Model threshold {threshold:.3f}",
            )
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Highest predicted late probabilities")
        top = data.sort_values("late_probability", ascending=False).head(20)
        cols = [
            c for c in [
                "id_student", "id_assessment", "late_probability",
                "dashboard_prediction", "actual_target",
            ] if c in top.columns
        ]
        st.dataframe(top[cols], use_container_width=True, hide_index=True)

        st.download_button(
            "Download risk analytics data",
            data=data.to_csv(index=False).encode("utf-8"),
            file_name="procrastinationsense_risk_analytics.csv",
            mime="text/csv",
        )


# ============================================================
# 11. MODEL EVALUATION
# ============================================================

elif page == "Model Evaluation":
    st.subheader("Model Evaluation")
    st.caption(
        "Metrics shown here are the project's saved evaluation results. "
        "The final test metrics are post-hoc results from earlier phases."
    )

    posthoc = metrics_json.get("post_hoc_test_metrics", {})
    validation = metrics_json.get("validation_metrics", {})

    if posthoc:
        st.markdown("#### GRU post-hoc test metrics")
        metric_items = [
            ("Accuracy", "Accuracy"),
            ("Balanced accuracy", "Balanced Accuracy"),
            ("Precision — Late", "Precision Late"),
            ("Recall — Late", "Recall Late"),
            ("F1 — Late", "F1 Late"),
            ("ROC-AUC", "ROC AUC"),
            ("PR-AUC", "PR AUC"),
        ]
        metric_cols = st.columns(4)
        for index, (label, key) in enumerate(metric_items):
            value = posthoc.get(key)
            with metric_cols[index % 4]:
                metric_card(
                    label,
                    f"{float(value):.3f}" if value is not None else "N/A",
                    "Post-hoc test result",
                )

    if validation:
        st.markdown("#### GRU validation metrics")
        val_df = pd.DataFrame(
            [{"Metric": k, "Value": v} for k, v in validation.items()
             if k not in ["Model", "Threshold"]]
        )
        if not val_df.empty:
            fig = px.bar(
                val_df, x="Metric", y="Value",
                range_y=[0, 1],
                color="Value",
                color_continuous_scale="Blues",
            )
            fig.update_layout(xaxis_tickangle=-35)
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Saved evaluation graphs")
    graph_names = [
        ("final_confusion_matrix.png", "Confusion matrix"),
        ("final_roc_curve.png", "ROC curve"),
        ("final_precision_recall_curve.png", "Precision–Recall curve"),
        ("final_probability_distribution.png", "Probability distribution"),
    ]
    available_graphs = [
        (FINAL_GRAPHS_DIR / filename, title)
        for filename, title in graph_names
        if (FINAL_GRAPHS_DIR / filename).exists()
    ]

    if available_graphs:
        for start in range(0, len(available_graphs), 2):
            cols = st.columns(2)
            for col, (path, title) in zip(cols, available_graphs[start:start + 2]):
                with col:
                    st.markdown(f"**{title}**")
                    st.image(str(path), use_container_width=True)
    else:
        st.info(f"No saved evaluation images found in `{FINAL_GRAPHS_DIR}`.")

    if MODEL_COMPARISON_PATH.exists():
        st.markdown("#### Model comparison")
        comparison = pd.read_csv(MODEL_COMPARISON_PATH)
        st.dataframe(comparison, use_container_width=True, hide_index=True)
    else:
        st.info("Model comparison CSV was not found.")


# ============================================================
# 12. REPORTS AND DOWNLOADS
# ============================================================

elif page == "Reports & Downloads":
    st.subheader("Reports & Downloads")
    st.write("Download the outputs generated by the project pipeline.")

    download_items = [
        ("Historical final predictions", PREDICTIONS_PATH, "text/csv"),
        ("Final validation metrics", FINAL_METRICS_PATH, "application/json"),
        ("Classification report", CLASSIFICATION_REPORT_PATH, "text/csv"),
        ("Model comparison", MODEL_COMPARISON_PATH, "text/csv"),
    ]

    for label, path, mime in download_items:
        if path.exists():
            st.markdown(f"**{label}**")
            with open(path, "rb") as file:
                st.download_button(
                    f"Download {path.name}",
                    data=file.read(),
                    file_name=path.name,
                    mime=mime,
                    key=f"download_{path.name}",
                )
        else:
            st.caption(f"Not found: `{path}`")

    st.divider()
    st.markdown("#### Project model details")
    model_details = {
        "Project": "ProcrastinationSense",
        "Dataset": "OULAD",
        "Selected model": selected_model,
        "Sequence length": SEQUENCE_LENGTH,
        "Prediction horizon": "7 days before assessment deadline",
        "Decision threshold": threshold,
        "Live inference": "GRU",
        "Device": "CPU",
    }
    st.json(model_details)

    st.warning(
        "The manual prediction page expects 30 daily click totals in "
        "chronological order. It does not accept assessment scores, student "
        "IDs, or historical labels as model inputs."
    )