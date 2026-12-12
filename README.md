# Intelligent Crop Recommendation System

**Course:** Artificial Intelligence (Fall 2026)  
**Institution:** Department of Computing, Capital University of Science and Technology (CUST), Islamabad  
**Submitted to:** Dr. Aamer Nadeem  
**Team:**
- M. Shayaan Tariq (`BSE241017`)
- Shahzaib Wajid (`BSE241009`)
- Uzair Khan (`BSE241016`)

---

## Project Overview
A machine learning web application that takes soil characteristics (**Nitrogen, Phosphorus, Potassium, pH**) and climate parameters (**Temperature, Humidity, Rainfall**) and recommends the **top 3 most suitable crops** ranked by confidence score.

### Key Features Implemented
- **Top-3 Ranked Crop Recommendations** using `predict_proba` confidence scores.
- **Live Weather Auto-Fill (UC2 / FR4)** via OpenWeatherMap API with safe manual fallback.
- **Agronomic Input Validation (FR2)** rejecting out-of-range measurements.
- **Transparent Explanations & Feature Importance Charts (FR5)** showing why the recommended crop fits the user's soil and weather.
- **SQLite Recommendation History (FR6)** persisting past queries for later review.
- **Admin Model Evaluation & Retraining Panel (UC6 / UC7)** comparing all 6 classifiers (KNN, Gaussian Naive Bayes, Decision Tree, RBF SVM, Random Forest, XGBoost) with 5-fold `GridSearchCV`, confusion matrix heatmap, and live CSV dataset upload/retraining.

---

## Quick Start (Windows / macOS / Linux)

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Launch the Streamlit Web App (pre-trained model is already included in `models/`):**
   ```bash
   streamlit run app.py
   ```

3. *(Optional)* **Re-run training pipeline from terminal:**
   ```bash
   python -m src.train_pipeline
   ```
