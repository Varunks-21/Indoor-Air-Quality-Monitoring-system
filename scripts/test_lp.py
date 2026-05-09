# ==========================================================
# AIR QUALITY HAZARD TEST SCRIPT
# ==========================================================

import numpy as np
import pickle
import os

# ---------------------------
# 1) CONFIG
# ---------------------------
FEATURES = [
    'CO2_ppm', 'CO_ppm', 'SO2_ppb', 'NO2_ppb', 'CH4_ppm',
    'Temperature_C', 'Humidity_pct',
    'PM2_5_ugm3'
]

MODEL_DIR = "models"

# ---------------------------
# 2) LOAD SAVED MODELS
# ---------------------------
rf_model_path = os.path.join(MODEL_DIR, "rf_model.pkl")
hgb_model_path = os.path.join(MODEL_DIR, "hgb_model.pkl")
le_path = os.path.join(MODEL_DIR, "label_encoder.pkl")
scaler_path = os.path.join(MODEL_DIR, "scaler.pkl")

with open(rf_model_path, "rb") as f:
    rf_model = pickle.load(f)

with open(hgb_model_path, "rb") as f:
    hgb_model = pickle.load(f)

with open(le_path, "rb") as f:
    le = pickle.load(f)

with open(scaler_path, "rb") as f:
    scaler = pickle.load(f)

print("✅ Models and scaler loaded successfully.")

# ---------------------------
# 3) SAMPLE PREDICTION FUNCTION
# ---------------------------
def predict_air_quality(sample, model="rf"):
    """
    Predict hazard level for a single sample.
    
    sample: dict with FEATURE keys
    model: "rf" or "hgb"
    """
    # Ensure order of features
    row = np.array([sample[f] for f in FEATURES]).reshape(1, -1)

    if model == "rf":
        probs = rf_model.predict_proba(row)[0]
        pred_class = np.argmax(probs)
        print("\n[Random Forest Prediction]")
    elif model == "hgb":
        # Scale features
        row_s = scaler.transform(row)
        probs = hgb_model.predict_proba(row_s)[0]
        pred_class = np.argmax(probs)
        print("\n[HistGradientBoosting Prediction]")
    else:
        raise ValueError("Model must be 'rf' or 'hgb'")

    print("Prediction probabilities:")
    for lbl, p in zip(le.classes_, probs):
        print(f"{lbl}: {p*100:.2f}%")
    
    print("Final Prediction:", le.classes_[pred_class])

# ---------------------------
# 4) EXAMPLE USAGE
# ---------------------------
if __name__ == "__main__":
    sample = {
        'CO2_ppm': 799, 'CO_ppm': 5, 'SO2_ppb': 20, 'NO2_ppb': 29,
        'CH4_ppm': 1.1, 'Temperature_C': 26, 'Humidity_pct': 44,
        'PM2_5_ugm3': 24
    }

    predict_air_quality(sample, model="rf")
    predict_air_quality(sample, model="hgb")
