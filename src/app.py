# =============================================================================
# app.py  —  Streamlit Web Application
# Run: streamlit run app.py
# =============================================================================

import os
import json
import csv
import datetime
import io
import numpy as np
from PIL import Image
import torch
import streamlit as st

# Local modules
import sys
sys.path.insert(0, os.path.dirname(__file__))
from training   import build_model, load_checkpoint
from prediction import (predict, plot_gradcam,
                        CLASS_NAMES_BINARY, CLASS_NAMES_7)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Skin Cancer AI Detector",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Defaults — change these to match your trained model
DEFAULT_ARCH       = "resnet50"
DEFAULT_MODE       = "binary"     # "binary" or "multiclass"
DEFAULT_MODEL_PATH = "checkpoints/best_model_finetune.pth"
IMG_SIZE           = 224
HISTORY_FILE       = "prediction_history.csv"

RISK_COLORS = {
    "LOW":    "#2ecc71",
    "MEDIUM": "#f39c12",
    "HIGH":   "#e74c3c",
}

# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading AI model…")
def load_model(arch, mode, model_path):
    num_classes = 2 if mode == "binary" else 7
    model = build_model(arch=arch, num_classes=num_classes, pretrained=False)
    if os.path.exists(model_path):
        model = load_checkpoint(model, model_path, device="cpu")
    else:
        st.warning(f"⚠️ Model file not found at '{model_path}'. "
                   "Predictions will be random until a trained model is loaded.")
    model.eval()
    return model


def get_risk_color(risk_level: str) -> str:
    for key, color in RISK_COLORS.items():
        if key in risk_level.upper():
            return color
    return "#95a5a6"


def save_to_history(patient: dict, result: dict):
    """Append prediction to a CSV log file."""
    row = {
        "timestamp"  : datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "name"       : patient.get("name", ""),
        "age"        : patient.get("age", ""),
        "gender"     : patient.get("gender", ""),
        "prediction" : result["class_name"],
        "confidence" : f"{result['confidence_pct']:.1f}%",
        "risk_level" : result["risk_level"],
    }
    file_exists = os.path.exists(HISTORY_FILE)
    with open(HISTORY_FILE, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def load_history():
    if not os.path.exists(HISTORY_FILE):
        return []
    rows = []
    with open(HISTORY_FILE, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    return rows


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/3/33/"
             "DNA_Overview2.png/200px-DNA_Overview2.png",
             width=80)
    st.title("⚙️ Settings")
    st.divider()

    arch = st.selectbox(
        "Model Architecture",
        ["resnet50", "resnet18", "efficientnet_b3"],
        index=0,
        help="resnet50 = best balance | efficientnet_b3 = highest accuracy"
    )
    mode = st.selectbox(
        "Classification Mode",
        ["binary", "multiclass"],
        index=0,
        help="Binary = Benign / Malignant | Multiclass = 7 disease types"
    )
    model_path = st.text_input(
        "Model Checkpoint Path",
        value=DEFAULT_MODEL_PATH,
        help="Path to your .pth file after training"
    )
    img_size = st.slider("Image Size", 128, 512, IMG_SIZE, step=32)
    show_gradcam = st.checkbox("Show Grad-CAM Heatmap", value=True)

    st.divider()
    st.caption("📌 This tool is for **screening only**.\n"
               "Always consult a qualified dermatologist.")

# ─────────────────────────────────────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────────────────────────────────────

class_names = CLASS_NAMES_BINARY if mode == "binary" else CLASS_NAMES_7
model = load_model(arch, mode, model_path)
device = "cuda" if torch.cuda.is_available() else "cpu"

# ─────────────────────────────────────────────────────────────────────────────
# MAIN TABS
# ─────────────────────────────────────────────────────────────────────────────

tab_detect, tab_history, tab_about = st.tabs(
    ["🔬 Detection", "📋 History", "ℹ️ About"]
)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — DETECTION
# ══════════════════════════════════════════════════════════════════════════════
with tab_detect:
    st.title("🔬 Skin Cancer AI Detection System")
    st.caption("Upload a dermoscopy image to get an AI-powered risk assessment.")

    col_left, col_right = st.columns([1, 1], gap="large")

    # ── Left Column: Patient Info + Image Upload ─────────────────────────────
    with col_left:
        st.subheader("👤 Patient Details")
        p_name   = st.text_input("Patient Name", placeholder="e.g. John Doe")
        col_a, col_b = st.columns(2)
        with col_a:
            p_age = st.number_input("Age", min_value=1, max_value=120, value=35)
        with col_b:
            p_gender = st.selectbox("Gender", ["Male", "Female", "Other"])

        st.divider()
        st.subheader("🖼️ Upload Skin Lesion Image")
        uploaded = st.file_uploader(
            "Upload a dermoscopy or clinical image",
            type=["jpg", "jpeg", "png"],
            help="Supported formats: JPG, JPEG, PNG"
        )

        if uploaded:
            pil_image = Image.open(uploaded).convert("RGB")
            st.image(pil_image, caption="Uploaded Image",
                     use_column_width=True)

    # ── Right Column: Results ────────────────────────────────────────────────
    with col_right:
        st.subheader("📊 Analysis Results")

        if uploaded is None:
            st.info("👆 Please upload an image to begin analysis.")
        else:
            analyse_btn = st.button("🚀 Analyse Image", type="primary",
                                    use_container_width=True)

            if analyse_btn:
                patient = {"name": p_name, "age": p_age, "gender": p_gender}

                with st.spinner("🔍 Analysing image…"):
                    result = predict(
                        model, pil_image,
                        class_names=class_names,
                        device=device,
                        img_size=img_size,
                    )

                # ── Prediction Card ─────────────────────────────────────────
                risk_color = get_risk_color(result["risk_level"])
                st.markdown(
                    f"""
                    <div style="
                        background: {risk_color}22;
                        border-left: 6px solid {risk_color};
                        padding: 16px 20px;
                        border-radius: 8px;
                        margin-bottom: 16px;
                    ">
                        <h2 style="color:{risk_color}; margin:0;">
                            {result['risk_level']}
                        </h2>
                        <h3 style="margin:4px 0 0 0;">
                            {result['class_name']}
                        </h3>
                        <p style="font-size:14px; margin:4px 0 0 0;">
                            {result['risk_description']}
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # ── Confidence Gauge ────────────────────────────────────────
                conf = result["confidence_pct"]
                st.metric("Confidence Score",
                          f"{conf:.1f}%",
                          help="How certain the model is about this prediction")
                st.progress(int(conf))

                # ── Probability Bars ────────────────────────────────────────
                st.subheader("Class Probabilities")
                for name, prob in zip(result["class_names"],
                                      result["probabilities"]):
                    pct = prob * 100
                    st.write(f"**{name}** — {pct:.1f}%")
                    st.progress(int(pct))

                # ── Recommendation ──────────────────────────────────────────
                st.subheader("👨‍⚕️ Doctor Recommendation")
                st.info(result["recommendation"])

                # ── Risk Meter ──────────────────────────────────────────────
                risk_pct = result["risk_prob"] * 100
                st.subheader("🎯 Risk Score")
                col_r1, col_r2, col_r3 = st.columns(3)
                with col_r1:
                    st.markdown(
                        f"<div style='text-align:center; padding:10px; "
                        f"background:#2ecc7122; border-radius:8px;'>"
                        f"🟢<br><b>LOW</b><br>0–40%</div>",
                        unsafe_allow_html=True
                    )
                with col_r2:
                    st.markdown(
                        f"<div style='text-align:center; padding:10px; "
                        f"background:#f39c1222; border-radius:8px;'>"
                        f"🟡<br><b>MEDIUM</b><br>40–70%</div>",
                        unsafe_allow_html=True
                    )
                with col_r3:
                    st.markdown(
                        f"<div style='text-align:center; padding:10px; "
                        f"background:#e74c3c22; border-radius:8px;'>"
                        f"🔴<br><b>HIGH</b><br>70–100%</div>",
                        unsafe_allow_html=True
                    )
                st.markdown(
                    f"<div style='background:{risk_color}; height:8px; "
                    f"width:{risk_pct:.0f}%; border-radius:4px; margin-top:8px;'></div>",
                    unsafe_allow_html=True
                )
                st.caption(f"Current risk score: **{risk_pct:.1f}%**")

                # ── Grad-CAM ────────────────────────────────────────────────
                if show_gradcam:
                    st.subheader("🔥 Grad-CAM Heatmap")
                    st.caption(
                        "Red regions = areas the AI focused on most. "
                        "Verify the model is looking at the lesion, not background."
                    )
                    with st.spinner("Generating Grad-CAM…"):
                        try:
                            fig = plot_gradcam(model, pil_image, result,
                                               arch=arch, device=device)
                            st.pyplot(fig, use_container_width=True)
                        except Exception as e:
                            st.warning(f"Grad-CAM failed: {e}")

                # ── Save to History ─────────────────────────────────────────
                save_to_history(patient, result)
                st.success("✅ Result saved to history.")

                # ── Download Report ─────────────────────────────────────────
                report = {
                    "patient"   : patient,
                    "prediction": {
                        k: v for k, v in result.items()
                        if k != "probabilities"
                    },
                    "probabilities": dict(zip(result["class_names"],
                                             [f"{p*100:.2f}%"
                                              for p in result["probabilities"]])),
                    "generated_at": datetime.datetime.now().isoformat(),
                    "disclaimer"  : (
                        "This AI result is for screening purposes only "
                        "and does not constitute a medical diagnosis."
                    ),
                }
                st.download_button(
                    "📥 Download JSON Report",
                    data=json.dumps(report, indent=2),
                    file_name=f"skin_report_{p_name or 'patient'}.json",
                    mime="application/json",
                    use_container_width=True,
                )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — HISTORY
# ══════════════════════════════════════════════════════════════════════════════
with tab_history:
    st.title("📋 Prediction History")
    history = load_history()

    if not history:
        st.info("No predictions recorded yet. Run an analysis to see history.")
    else:
        import pandas as pd
        df = pd.DataFrame(history)
        st.dataframe(df, use_container_width=True)

        col_h1, col_h2, col_h3 = st.columns(3)
        col_h1.metric("Total Predictions", len(df))
        if "risk_level" in df.columns:
            high_risk = df["risk_level"].str.contains("HIGH").sum()
            col_h2.metric("High Risk Cases", int(high_risk))
            low_risk = df["risk_level"].str.contains("LOW").sum()
            col_h3.metric("Low Risk Cases", int(low_risk))

        # Download history CSV
        csv_bytes = df.to_csv(index=False).encode()
        st.download_button(
            "📥 Download Full History (CSV)",
            data=csv_bytes,
            file_name="prediction_history.csv",
            mime="text/csv",
        )

        if st.button("🗑️ Clear History", type="secondary"):
            if os.path.exists(HISTORY_FILE):
                os.remove(HISTORY_FILE)
            st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — ABOUT
# ══════════════════════════════════════════════════════════════════════════════
with tab_about:
    st.title("ℹ️ About This System")

    st.markdown("""
    ## 🔬 Skin Cancer AI Detection System

    This application uses **Deep Learning** (Transfer Learning with ResNet / EfficientNet)
    trained on the **HAM10000 dataset** to screen dermoscopy images for potential malignancy.

    ---

    ### 🏥 Disease Classes

    | Mode | Classes |
    |------|---------|
    | **Binary** | Benign · Malignant |
    | **Multi-class** | Melanoma · Melanocytic Nevi · Basal Cell Carcinoma · Actinic Keratoses · Benign Keratosis · Dermatofibroma · Vascular Lesions |

    ---

    ### 📊 Risk Assessment Scale

    | Risk Level | Confidence Range | Action |
    |-----------|-----------------|--------|
    | 🟢 LOW | 0 – 40% | Monitor, annual check |
    | 🟡 MEDIUM | 40 – 70% | Dermatologist within 2–4 weeks |
    | 🔴 HIGH | 70 – 100% | Urgent specialist referral |

    ---

    ### 🤖 Explainable AI (Grad-CAM)
    The heatmap overlay shows **which pixels the model focused on** when making its decision.
    Red = high attention. This helps clinicians verify whether the AI is analysing the lesion correctly.

    ---

    ### ⚠️ Disclaimer
    > This tool is designed as a **clinical decision support system**, not a replacement for
    > professional medical advice. All results must be verified by a qualified dermatologist
    > or oncologist. **Do not make treatment decisions based solely on this output.**

    ---
    Built with ❤️ using PyTorch · Streamlit · Grad-CAM · HAM10000
    """)
