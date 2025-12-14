
"""
train_surrogate.py

Train a PCA + Gaussian Process Regression (GPR) surrogate model for
annual (8760-hour) heat pump entering fluid temperature.

Expected input CSV (hp_annual_data.csv):
    - Columns:
        D_outer_m, L_pipe_m, h1, h2, ..., h8760
    - Each row:
        one configuration (outer diameter, length) with hourly temps.

This script will:
    - Read the data
    - Split into train/test sets
    - Fit StandardScaler on inputs
    - Apply PCA to compress 8760-hour outputs
    - Fit one GPR per PCA component
    - Evaluate on the test set and print RSS and MSE
    - Save the trained scaler, PCA, and GPR models to .pkl files
"""

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
from sklearn.metrics import mean_squared_error
from joblib import dump


DATA_FILE = "hp_annual_data.csv"  # filled version of the template CSV


def main():

    # 1. Load data

    df = pd.read_csv(DATA_FILE)

    feature_cols = ["D_outer_m", "L_pipe_m"]
    time_cols = [c for c in df.columns if c not in feature_cols]

    if len(time_cols) == 0:
        raise ValueError(
            "No hourly columns found. Make sure hp_annual_data.csv has "
            "columns h1..h8760 filled with simulation data."
        )

    X = df[feature_cols].values  # (n_samples, 2)
    Y = df[time_cols].values     # (n_samples, 8760)


    # 2. Train/test split

    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.2, random_state=42
    )


    # 3. Scale input features (optional but recommended)

    x_scaler = StandardScaler()
    X_train_scaled = x_scaler.fit_transform(X_train)
    X_test_scaled = x_scaler.transform(X_test)


    # 4. PCA on output (8760-hour series)

    # Keep enough components to explain 99.5% of variance
    pca = PCA(0.995)
    Y_train_pca = pca.fit_transform(Y_train)
    Y_test_pca = pca.transform(Y_test)

    print(f"PCA components retained: {pca.n_components_}")


    # 5. Train a GPR model for each PCA component

    gpr_models = []

    for i in range(pca.n_components_):
        print(f"Training GPR {i+1}/{pca.n_components_}...")
        kernel = C(1.0, (1e-3, 1e3)) * RBF(
            length_scale=[1.0, 1.0],
            length_scale_bounds=(1e-3, 1e3)
        )
        gpr = GaussianProcessRegressor(
            kernel=kernel,
            n_restarts_optimizer=5,
            alpha=1e-6,
            normalize_y=True,
        )
        gpr.fit(X_train_scaled, Y_train_pca[:, i])
        gpr_models.append(gpr)


    # 6. Evaluate on the test set

    # Predict PCA scores
    Y_pred_pca = np.column_stack(
        [gpr.predict(X_test_scaled) for gpr in gpr_models]
    )

    # Reconstruct full 8760-hour time series
    Y_pred = pca.inverse_transform(Y_pred_pca)

    # Compute residuals
    # --------------------------------------------------------------
    # Extra metrics & diagnostics for surrogate accuracy
    # --------------------------------------------------------------


    from sklearn.metrics import mean_absolute_error, r2_score

    # --- Global residuals and basic metrics ---
    residuals = Y_test - Y_pred

    # RSS: sum of squared residuals
    rss = np.sum(residuals ** 2)

    # MSE: mean squared error over all samples and hours
    mse = rss / residuals.size

    # RMSE: root mean squared error
    rmse = np.sqrt(mse)

    print("\nGlobal metrics (all test configs, all hours):")
    print(f"  RSS (sum of squared residuals): {rss:.6f}")
    print(f"  MSE (mean squared error):       {mse:.6f}")
    print(f"  RMSE (root mean squared error): {rmse:.6f} °C")

    # --- Additional global metrics: MAE and R² ---
    y_true_flat = Y_test.ravel()
    y_pred_flat = Y_pred.ravel()

    mae = mean_absolute_error(y_true_flat, y_pred_flat)
    r2 = r2_score(y_true_flat, y_pred_flat)

    print("\nAdditional global metrics:")
    print(f"  MAE  (mean absolute error):     {mae:.6f} °C")
    print(f"  R^2  (coefficient of determ.):  {r2:.6f}")

    # --- Per-configuration RMSE (one value per test row) ---
    per_config_rmse = np.sqrt(np.mean((Y_test - Y_pred) ** 2, axis=1))

    print("\nPer-configuration RMSE over 8760 hours (°C):")
    print(f"  min   : {per_config_rmse.min():.4f}")
    print(f"  median: {np.median(per_config_rmse):.4f}")
    print(f"  max   : {per_config_rmse.max():.4f}")

    # Report the worst few configurations
    worst_idx = np.argsort(per_config_rmse)[-3:]  # 3 worst
    print("\nWorst 3 configurations in the test set:")
    for idx in worst_idx:
        print(f"  RMSE={per_config_rmse[idx]:.4f} °C, "
              f"D_outer={X_test[idx, 0]:.4f} m, L_pipe={X_test[idx, 1]:.1f} m")

    # --- Hour-by-hour RMSE (one value per hour across all configs) ---
    hourly_rmse = np.sqrt(np.mean((Y_test - Y_pred) ** 2, axis=0))

    print("\nHourly RMSE across all test configurations (°C):")
    print(f"  min   : {hourly_rmse.min():.4f}")
    print(f"  median: {np.median(hourly_rmse):.4f}")
    print(f"  max   : {hourly_rmse.max():.4f}")

    worst_hour = np.argmax(hourly_rmse) + 1  # +1 because hours start at 1
    print(f"  worst hour: {worst_hour} with RMSE={hourly_rmse.max():.4f} °C")

    # Optionally save hourly RMSE for plotting
    hourly_rmse_df = pd.DataFrame({
        "hour": np.arange(1, Y_test.shape[1] + 1),
        "RMSE_C": hourly_rmse
    })
    hourly_rmse_df.to_csv("hourly_rmse.csv", index=False)
    print("\nSaved hourly RMSE to 'hourly_rmse.csv'.")

    # --- Decompose error: PCA-only vs full surrogate (PCA + GPR) ---
    # PCA-only reconstruction (no GPR error, just compression error)
    Y_test_pca_back = pca.inverse_transform(Y_test_pca)
    pca_only_residuals = Y_test - Y_test_pca_back

    pca_only_rss = np.sum(pca_only_residuals ** 2)
    pca_only_mse = pca_only_rss / pca_only_residuals.size
    pca_only_rmse = np.sqrt(pca_only_mse)

    print("\nError decomposition:")
    print(f"  PCA-only RMSE (compression):    {pca_only_rmse:.6f} °C")
    print(f"  Full surrogate RMSE (PCA+GPR):  {rmse:.6f} °C")

    # --- PCA variance explained (nice for reports) ---
    cum_var = np.cumsum(pca.explained_variance_ratio_)
    print("\nPCA cumulative variance explained:")
    for i, v in enumerate(cum_var, start=1):
        print(f"  First {i:2d} components: {v * 100:6.2f}% of variance")

if __name__ == "__main__":
    main()
