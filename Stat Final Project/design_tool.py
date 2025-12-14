
"""
design_tool.py

Design tool that uses the trained PCA + GPR surrogate to predict
the annual (8760-hour) heat pump entering fluid temperature profile
for a given outer diameter and pipe length, and exports the results
to a CSV file.

Requirements:
    - x_scaler.pkl, pca.pkl, gpr_models.pkl in the same directory
      (created by train_surrogate.py).
"""

import numpy as np
import pandas as pd
from joblib import load


SCALER_FILE = "x_scaler.pkl"
PCA_FILE = "pca.pkl"
GPRS_FILE = "gpr_models.pkl"


def load_models():
    x_scaler = load(SCALER_FILE)
    pca = load(PCA_FILE)
    gpr_models = load(GPRS_FILE)
    return x_scaler, pca, gpr_models


def predict_annual_profile(d_outer_m, L_pipe_m, x_scaler, pca, gpr_models):
    """
    Predict full 8760-hour HP entering fluid temperature profile
    for given outer diameter and pipe length.
    """
    X_new = np.array([[d_outer_m, L_pipe_m]])
    X_scaled = x_scaler.transform(X_new)

    # Predict PCA scores
    z = np.array([gpr.predict(X_scaled)[0] for gpr in gpr_models])

    # Reconstruct full annual time series
    profile = pca.inverse_transform(z.reshape(1, -1))[0]
    return profile


def main():
    print("=== Mine-Source Heat Pump Surrogate Design Tool ===")
    d_outer = float(input("Enter outer diameter [m] (e.g. 0.042): ").strip())
    L_pipe = float(input("Enter pipe length [m] (e.g. 200): ").strip())

    print("\nLoading models...")
    x_scaler, pca, gpr_models = load_models()

    print("Predicting annual 8760-hour temperature profile...")
    profile = predict_annual_profile(d_outer, L_pipe, x_scaler, pca, gpr_models)

    hours = np.arange(1, profile.size + 1)
    df_out = pd.DataFrame({
        "hour": hours,
        "T_hp_in_C": profile
    })

    out_name = f"predicted_profile_D{d_outer:.4f}_L{L_pipe:.1f}.csv"
    # Replace problematic characters in filename if any
    out_name = out_name.replace(" ", "").replace(",", "_")

    df_out.to_csv(out_name, index=False)
    print(f"\nSaved predicted profile to: {out_name}")


if __name__ == "__main__":
    main()
