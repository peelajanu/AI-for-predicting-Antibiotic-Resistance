# app_gui.py (NEW UI)
import joblib
import numpy as np
import pandas as pd
from io import StringIO
from pathlib import Path

import streamlit as st


# ===========================
# Helper: load custom CSS
# ===========================
def load_css(file_name: str = "styles.css"):
    css_path = Path(__file__).parent / file_name
    if css_path.exists():
        with open(css_path, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    else:
        st.warning(f"Custom style file '{file_name}' not found. UI will use default theme.")


# ===========================
# Page Configuration
# ===========================
st.set_page_config(
    page_title="AI for Predicting Antibiotic Resistance Evolution",
    page_icon="🧬",
    layout="wide",
)

load_css()

# ===========================
# Load trained artifacts
# ===========================
model = joblib.load("antibiotic_resistance_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")
label_encoder = joblib.load("label_encoder.pkl")
n_classes = len(label_encoder.classes_)

# ===========================
# Top Navigation (PharmaChain-style)
# ===========================
st.markdown(
    """
<div class="top-nav">
  <div class="nav-left">
    <div class="nav-logo-badge">🧬</div>
    <div>
      <div class="nav-title-main">ResistAI</div>
      <div class="nav-title-sub">Antibiotic Resistance Evolution Lab</div>
    </div>
  </div>

  <div class="nav-links">
    <a href="#home">Home</a>
    <a href="#predict">Predict</a>
    <a href="#batch">Batch</a>
  </div>

  <div class="nav-actions">
    <button class="btn-outline" onclick="window.location.hash='#predict'">Try Demo</button>
    <button class="btn-primary" onclick="window.location.hash='#batch'">Batch Mode</button>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

# Anchor for Home
st.markdown('<a name="home"></a>', unsafe_allow_html=True)

# ===========================
# HERO SECTION
# ===========================
hero = st.container()
with hero:
    left, right = st.columns([1.7, 1.1])

    with left:
        st.markdown(
            """
<div class="hero-badge">
    <span>🧪 AI-Assisted Antibiotic Stewardship</span>
</div>
""",
            unsafe_allow_html=True,
        )

        st.markdown(
            """
<div class="hero-title">
AI for Predicting Antibiotic<br/>Resistance Evolution
</div>
""",
            unsafe_allow_html=True,
        )

        st.markdown(
            """
<div class="hero-subtitle">
Turn gene, protein, or resistance mechanism descriptions into instant predictions of
likely antibiotic resistance classes — to support surveillance, research,
and safer treatment decisions.
</div>
""",
            unsafe_allow_html=True,
        )

        c1, c2 = st.columns(2)
        with c1:
            st.markdown(
                f"""<div class="hero-meta"><b>{n_classes}</b> resistance classes learned</div>""",
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                """<div class="hero-meta">Input: free-text, FASTA, or plain text files</div>""",
                unsafe_allow_html=True,
            )

    with right:
        st.markdown(
            """
<div class="hero-card">
  <div class="hero-card-title">Model snapshot</div>
  <div class="hero-chip-row">
    <div class="hero-chip">Random Forest classifier</div>
    <div class="hero-chip">TF-IDF text features</div>
    <div class="hero-chip">CARD knowledge base</div>
  </div>
  <p style="font-size:0.78rem; line-height:1.5; margin-bottom:0.6rem;">
    Enter a gene or mechanism description and get:
  </p>
  <ul style="font-size:0.75rem; line-height:1.5; padding-left:1.1rem;">
    <li>Predicted resistance class label</li>
    <li>Top-K class confidence profile</li>
    <li>Batch mode for FASTA / text files</li>
  </ul>
  <p style="font-size:0.74rem; opacity:0.9; margin-top:0.4rem;">
    Built for research & teaching — not yet for direct clinical use.
  </p>
</div>
""",
            unsafe_allow_html=True,
        )

st.write("")  # small spacer

# ===========================
# MAIN INTERACTION AREA (Tabs)
# ===========================
st.markdown('<a name="predict"></a>', unsafe_allow_html=True)

tabs = st.tabs(["🔍 Single Description", "📁 Batch from File"])

# ---------- TAB 1: Single Prediction ----------
with tabs[0]:
    st.markdown(
        """
<div class="section-card">
  <h3 style="margin-top:0; color:#708993">Predict from Text Description</h3>
  <p style="font-size:0.85rem; color:#4b5563;">
    Paste a description of a gene, protein, or resistance mechanism. The model will
    infer the most likely antibiotic resistance <b>class</b> and show confidence scores
    across the top predicted classes.
  </p>
</div>
""",
        unsafe_allow_html=True,
    )

    st.write("")  # tiny gap

    with st.container():
        user_input = st.text_area(
            "Description",
            placeholder=(
                "Example: Multidrug efflux pump that exports tetracycline and "
                "fluoroquinolones out of the cell."
            ),
            height=140,
        )

        col_btn, col_info = st.columns([0.3, 0.7])
        with col_btn:
            predict_single = st.button("🔮 Run Prediction", type="primary")
        with col_info:
            st.caption(
                "Tip: Use mechanism-rich descriptions (efflux pump, target modification, enzymatic inactivation, etc.)"
            )

        if predict_single:
            if not user_input.strip():
                st.warning("Please enter a valid description before predicting.")
            else:
                X = vectorizer.transform([user_input])
                y_pred = model.predict(X)
                y_proba = model.predict_proba(X)[0]

                predicted_label = label_encoder.inverse_transform(y_pred)[0]
                confidence = float(np.max(y_proba) * 100)

                # Pretty result card
                st.markdown(
                    f"""
<div class="section-card" style="margin-top:0.9rem; background:rgba(240,253,250,0.9); border-color:rgba(16,185,129,0.45);color:#708993">
  <div class="result-pill">
    <span>✅ Predicted Resistance Class</span>
    <strong>{predicted_label}</strong>
  </div>
  <div class="confidence-text">
    Model confidence: <b>{confidence:.2f}%</b>
  </div>
</div>
""",
                    unsafe_allow_html=True,
                )

                # Confidence chart
                top_indices = np.argsort(y_proba)[::-1][:5]
                top_classes = label_encoder.inverse_transform(top_indices)
                top_probs = y_proba[top_indices]

                st.markdown("#### Top-5 class confidence profile")
                st.bar_chart(
                    {
                        "Resistance Class": top_classes,
                        "Confidence (%)": top_probs * 100,
                    }
                )

# ---------- TAB 2: Batch Prediction ----------
with tabs[1]:
    st.markdown('<a name="batch"></a>', unsafe_allow_html=True)

    st.markdown(
        """
<div class="section-card">
  <h3 style="margin-top:0;color:#708993">Batch Prediction from FASTA / Text File</h3>
  <p style="font-size:0.85rem; color:#4b5563;">
    Upload a file containing one or more gene / protein descriptions.
    We support:
  </p>
  <ul style="font-size:0.8rem; color:#4b5563; padding-left:1.1rem; margin-top:-0.4rem;">
    <li>FASTA (<code>.fasta</code>, <code>.fa</code>) — descriptions taken from header lines (<code>&gt;...</code>).</li>
    <li>Plain text (<code>.txt</code>) — one description per line.</li>
  </ul>
</div>
""",
        unsafe_allow_html=True,
    )

    st.write("")

    uploaded_file = st.file_uploader(
        "Upload FASTA (.fasta, .fa) or Text (.txt) file:",
        type=["fasta", "fa", "txt"],
    )

    if uploaded_file is not None:
        file_content = uploaded_file.read().decode("utf-8")
        st.success("✅ File uploaded successfully!")

        # Try parsing FASTA or text lines
        lines = [line.strip() for line in StringIO(file_content) if line.strip()]
        descriptions = []

        for line in lines:
            if line.startswith(">"):  # FASTA header line
                desc = line[1:].strip()
                descriptions.append(desc)
            elif not line.startswith(">") and len(line.split()) > 2:
                # plain text line with gene/protein description
                descriptions.append(line)

        if not descriptions:
            st.warning("No valid gene/protein descriptions found in the file.")
        else:
            st.info(f"Found **{len(descriptions)}** descriptions. Running predictions...")

            X_batch = vectorizer.transform(descriptions)
            y_preds = model.predict(X_batch)
            y_probas = model.predict_proba(X_batch)

            decoded_labels = label_encoder.inverse_transform(y_preds)
            confidences = np.max(y_probas, axis=1) * 100

            df_results = pd.DataFrame(
                {
                    "Description": descriptions,
                    "Predicted Resistance Class": decoded_labels,
                    "Confidence (%)": np.round(confidences, 2),
                }
            )

            st.markdown("#### Batch results")
            st.dataframe(df_results, use_container_width=True)

            # Allow download of results
            csv = df_results.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Download results as CSV",
                data=csv,
                file_name="resistance_predictions.csv",
                mime="text/csv",
            )


# ===========================
# FOOTER
# ===========================
st.markdown(
    """
<div class="footer-note">
  Developed as part of the <i>AI for Predicting Antibiotic Resistance Evolution</i> research project.<br/>
  Not intended for direct clinical decision-making without expert review.
</div>
""",
    unsafe_allow_html=True,
)

def load_css(file_name: str = "styles.css"):
    css_path = Path(__file__).parent / file_name
    st.write("🔍 Looking for CSS at:", css_path)   # TEMP debug
    if css_path.exists():
        with open(css_path, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
    else:
        st.warning(f"Custom style file '{file_name}' not found. UI will use default theme.")
