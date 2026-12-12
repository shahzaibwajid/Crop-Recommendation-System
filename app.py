import json
import time
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from src.database import fetch_history, init_db, save_recommendation
from src.explainer import LABELS_FRIENDLY, explain_crop_fit, validate_inputs
from src.train_pipeline import (
    DATA_PATH,
    FEATURES,
    METRICS_FILE,
    MODEL_FILE,
    run_training,
)
from src.weather_api import fetch_live_weather

st.set_page_config(
    page_title="Crop Recommendation System",
    page_icon="🌱",
    layout="wide",
)

init_db()


@st.cache_resource
def load_artifacts():
    if not MODEL_FILE.exists():
        run_training()
    artifact = joblib.load(MODEL_FILE)
    metrics = json.loads(METRICS_FILE.read_text(encoding="utf-8")) if METRICS_FILE.exists() else {}
    return artifact, metrics


st.title("🌱 Intelligent Crop Recommendation System")
st.caption("Machine Learning Soil & Climate Crop Suitability Advisor — CUST AI Project")

if not DATA_PATH.exists() and not MODEL_FILE.exists():
    st.error(
        "Dataset missing! Place `Crop_recommendation.csv` inside `data/`, "
        "or upload it in the **Admin & Model Evaluation** tab."
    )
    st.stop()

artifact, metrics = load_artifacts()
model = artifact["model"]
le = artifact["label_encoder"]
crop_profiles = artifact["crop_profiles"]
feat_importance = artifact["feature_importance"]

tab_farmer, tab_history, tab_admin = st.tabs(
    ["🚜 Farmer Recommendation", "📜 Recommendation History", "🛠️ Admin & Model Evaluation"]
)

# ==========================================
# TAB 1: FARMER / USER INTERFACE (UC1 - UC4)
# ==========================================
with tab_farmer:
    st.subheader("Step 1: Optional Live Weather Auto-Fill (UC2)")
    col_city, col_key, col_btn = st.columns([2, 2, 1])
    with col_city:
        city_input = st.text_input("City Name", placeholder="e.g., Islamabad, Lahore, Multan")
    with col_key:
        api_key_input = st.text_input(
            "OpenWeatherMap API Key (Optional)",
            type="password",
            help="Leave blank if using OPENWEATHER_API_KEY environment variable or manual entry.",
        )
    with col_btn:
        st.write("")
        st.write("")
        fetch_clicked = st.button("Fetch Weather", use_container_width=True)

    if "weather_temp" not in st.session_state:
        st.session_state.weather_temp = 24.0
    if "weather_hum" not in st.session_state:
        st.session_state.weather_hum = 80.0
    if "resolved_city" not in st.session_state:
        st.session_state.resolved_city = "Manual Entry"

    if fetch_clicked:
        weather = fetch_live_weather(city_input, api_key_input)
        if weather["success"]:
            st.session_state.weather_temp = weather["temperature"]
            st.session_state.weather_hum = weather["humidity"]
            st.session_state.resolved_city = weather["resolved_city"]
            st.success(
                f"Fetched live weather for **{weather['resolved_city']}**: "
                f"{weather['temperature']} °C, {weather['humidity']}% humidity."
            )
        else:
            st.warning(weather["error"])

    st.divider()
    st.subheader("Step 2: Enter Soil & Climate Parameters (UC1)")

    with st.form("crop_form"):
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            N = st.number_input("Nitrogen (N) [kg/ha]", min_value=0.0, max_value=200.0, value=80.0, step=1.0)
            temperature = st.number_input(
                "Temperature (°C)", min_value=-5.0, max_value=55.0, value=float(st.session_state.weather_temp), step=0.5
            )
        with c2:
            P = st.number_input("Phosphorus (P) [kg/ha]", min_value=0.0, max_value=200.0, value=48.0, step=1.0)
            humidity = st.number_input(
                "Humidity (%)", min_value=5.0, max_value=100.0, value=float(st.session_state.weather_hum), step=1.0
            )
        with c3:
            K = st.number_input("Potassium (K) [kg/ha]", min_value=0.0, max_value=250.0, value=40.0, step=1.0)
            ph = st.number_input("Soil pH", min_value=3.0, max_value=10.0, value=6.4, step=0.1)
        with c4:
            rainfall = st.number_input("Rainfall (mm)", min_value=0.0, max_value=500.0, value=230.0, step=1.0)
            st.write("")
            submitted = st.form_submit_button("🌾 Recommend Top 3 Crops", type="primary", use_container_width=True)

    if submitted:
        start_time = time.perf_counter()
        user_inputs = {
            "N": N,
            "P": P,
            "K": K,
            "temperature": temperature,
            "humidity": humidity,
            "ph": ph,
            "rainfall": rainfall,
        }
        validation_errors = validate_inputs(user_inputs)
        if validation_errors:
            for err in validation_errors:
                st.error(err)
        else:
            X_query = pd.DataFrame([user_inputs])[FEATURES]
            probs = model.predict_proba(X_query)[0]
            top3_idx = np.argsort(probs)[::-1][:3]

            top3_results = []
            for idx in top3_idx:
                crop_label = le.inverse_transform([idx])[0]
                top3_results.append(
                    {
                        "crop": crop_label,
                        "confidence": round(float(probs[idx]) * 100, 2),
                    }
                )

            elapsed_ms = (time.perf_counter() - start_time) * 1000
            save_recommendation(user_inputs, top3_results, st.session_state.resolved_city)

            st.success(
                f"Recommendation generated in **{elapsed_ms:.1f} ms** using **{artifact['best_model_name']}**"
            )

            cols = st.columns(3)
            medals = ["🥇 Best Match", "🥈 Second Choice", "🥉 Third Choice"]
            for i, res in enumerate(top3_results):
                with cols[i]:
                    st.metric(
                        label=medals[i],
                        value=res["crop"].title(),
                        delta=f"{res['confidence']}% confidence",
                    )

            col_exp, col_chart = st.columns([1.2, 1])
            with col_exp:
                st.markdown(f"#### Why **{top3_results[0]['crop'].title()}** Fits Your Land (UC4)")
                for bullet in explain_crop_fit(top3_results[0]["crop"], user_inputs, crop_profiles):
                    st.markdown(f"- {bullet}")

            with col_chart:
                st.markdown("#### Model Feature Importance (UC4)")
                fi_df = pd.DataFrame(
                    {
                        "Feature": [LABELS_FRIENDLY[k] for k in feat_importance.keys()],
                        "Importance (%)": list(feat_importance.values()),
                    }
                ).sort_values("Importance (%)", ascending=True)

                fig, ax = plt.subplots(figsize=(5, 3))
                ax.barh(fi_df["Feature"], fi_df["Importance (%)"], color="#2e7d32")
                ax.set_xlabel("Relative Importance (%)")
                ax.spines["top"].set_visible(False)
                ax.spines["right"].set_visible(False)
                st.pyplot(fig)

# ==========================================
# TAB 2: RECOMMENDATION HISTORY (UC5)
# ==========================================
with tab_history:
    st.subheader("Past Crop Recommendations (UC5)")
    records = fetch_history(limit=100)
    if not records:
        st.info("No recommendations recorded yet. Submit soil parameters in the first tab.")
    else:
        hist_df = pd.DataFrame(records)
        st.dataframe(hist_df, use_container_width=True, hide_index=True)

# ==========================================
# TAB 3: ADMINISTRATOR & EVALUATION (UC6 - UC7)
# ==========================================
with tab_admin:
    st.subheader("Model Comparison & Evaluation Report (UC7)")
    if metrics and "models" in metrics:
        m1, m2, m3 = st.columns(3)
        best_m = metrics["best_model"]
        best_stats = metrics["models"][best_m]
        m1.metric("Selected Best Model", best_m)
        m2.metric("5-Fold CV Accuracy", f"{best_stats['cv_accuracy']}%")
        m3.metric("Top-3 Test Accuracy", f"{best_stats['top3_accuracy']}%")

        comp_rows = []
        for name, s in metrics["models"].items():
            comp_rows.append(
                {
                    "Algorithm": name,
                    "5-Fold CV Acc (%)": s["cv_accuracy"],
                    "Test Acc (%)": s["test_accuracy"],
                    "Top-3 Acc (%)": s["top3_accuracy"],
                    "Precision (%)": s["precision"],
                    "Recall (%)": s["recall"],
                    "F1-Score (%)": s["f1_score"],
                }
            )
        st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)

        with st.expander("View Confusion Matrix & Feature Correlation Heatmap"):
            cm = np.array(best_stats["confusion_matrix"])
            fig_cm, ax_cm = plt.subplots(figsize=(11, 8))
            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Greens",
                xticklabels=metrics["classes"],
                yticklabels=metrics["classes"],
                ax=ax_cm,
            )
            ax_cm.set_xlabel("Predicted Crop")
            ax_cm.set_ylabel("Actual Crop")
            ax_cm.set_title(f"Confusion Matrix — {best_m}")
            st.pyplot(fig_cm)

    st.divider()
    st.subheader("Upload New Dataset & Retrain Model (UC6)")
    uploaded_csv = st.file_uploader(
        "Upload CSV with columns: N, P, K, temperature, humidity, ph, rainfall, label",
        type=["csv"],
    )
    if uploaded_csv is not None:
        if st.button("Save Dataset & Retrain All 6 Models", type="primary"):
            with st.spinner("Cleaning data, running 5-fold GridSearchCV across 6 classifiers..."):
                DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
                DATA_PATH.write_bytes(uploaded_csv.getvalue())
                run_training(DATA_PATH)
                st.cache_resource.clear()
            st.success("Models retrained and saved! Reloading updated metrics...")
            st.rerun()
