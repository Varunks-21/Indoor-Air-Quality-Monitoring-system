# ==========================================================
# AIR QUALITY HAZARD TEST (MANUAL INPUT)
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
with open(os.path.join(MODEL_DIR, "rf_model.pkl"), "rb") as f:
    rf_model = pickle.load(f)

with open(os.path.join(MODEL_DIR, "hgb_model.pkl"), "rb") as f:
    hgb_model = pickle.load(f)

with open(os.path.join(MODEL_DIR, "label_encoder.pkl"), "rb") as f:
    le = pickle.load(f)

with open(os.path.join(MODEL_DIR, "scaler.pkl"), "rb") as f:
    scaler = pickle.load(f)

print("✅ Models and scaler loaded successfully.\n")

# ---------------------------
# 3) PREDICTION FUNCTION
# ---------------------------
def predict_air_quality(sample, model="rf"):
    """
    Predict hazard level for a single sample.
    
    sample: dict with FEATURE keys
    model: "rf" or "hgb"
    """
    row = np.array([sample[f] for f in FEATURES]).reshape(1, -1)

    if model == "rf":
        probs = rf_model.predict_proba(row)[0]
        pred_class = np.argmax(probs)
        print("\n[Random Forest Prediction]")
    elif model == "hgb":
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
# 4) MANUAL INPUT LOOP
# ---------------------------
if __name__ == "__main__":
    print("Enter air quality sensor values:\n")
    sample = {}
    for f in FEATURES:
        while True:
            try:
                val = float(input(f"{f}: "))
                sample[f] = val
                break
            except ValueError:
                print("Please enter a valid number.")

    # Run predictions
    predict_air_quality(sample, model="rf")
    predict_air_quality(sample, model="hgb")
