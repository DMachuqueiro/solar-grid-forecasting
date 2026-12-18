"""Refit the four regressors using the daily snapshot."""
from pathlib import Path

import numpy as np
import pandas as pd




from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


OUTPUT_DIR = Path("results")
OUTPUT_DIR.mkdir(exist_ok=True)
model_daily = pd.read_csv("daily.csv", parse_dates=["data"])
time_features = [
    "ano",
    "mes",
    "dayofyear",
    "dayofweek",
    "is_weekend",
    "dayofyear_sin",
    "dayofyear_cos",
]
forecast_weather_features = [
    "n_horas_sol_prev",
    "prev_shortwave_radiation_sum",
    "prev_shortwave_radiation_mean",
    "prev_shortwave_radiation_max",
    "prev_cloud_cover_mean",
    "prev_temperature_2m_mean",
    "prev_relative_humidity_2m_mean",
    "prev_precipitation_sum",
    "prev_wind_speed_10m_mean",
]
lag_features = [
    "lag_1d_fotovoltaica_kwh",
    "lag_7d_fotovoltaica_kwh",
    "lag_14d_fotovoltaica_kwh",
    "rolling_mean_7d_fotovoltaica_kwh",
    "rolling_mean_14d_fotovoltaica_kwh",
]
model_features = time_features + forecast_weather_features + lag_features

cutoff_2026 = pd.Timestamp("2026-01-01")
if (model_daily["data"] >= cutoff_2026).sum() >= 14:
    train_mask_daily = model_daily["data"] < cutoff_2026
    test_mask_daily = model_daily["data"] >= cutoff_2026
    split_description = "train before 2026, test in 2026"
else:
    split_index = int(len(model_daily) * 0.8)
    train_mask_daily = model_daily.index < split_index
    test_mask_daily = model_daily.index >= split_index
    split_description = "first 80% train, final 20% test"

X_train_daily = model_daily.loc[train_mask_daily, model_features]
y_train_daily = model_daily.loc[train_mask_daily, "fotovoltaica_kwh"]
X_test_daily = model_daily.loc[test_mask_daily, model_features]
y_test_daily = model_daily.loc[test_mask_daily, "fotovoltaica_kwh"]

daily_split_summary = pd.DataFrame(
    {
        "split": ["train", "test"],
        "rows": [len(X_train_daily), len(X_test_daily)],
        "start": [model_daily.loc[train_mask_daily, "data"].min(), model_daily.loc[test_mask_daily, "data"].min()],
        "end": [model_daily.loc[train_mask_daily, "data"].max(), model_daily.loc[test_mask_daily, "data"].max()],
    }
)

print("Split:", split_description)
print(daily_split_summary)

def log_target_model(regressor):
    return TransformedTargetRegressor(
        regressor=regressor,
        func=np.log1p,
        inverse_func=np.expm1,
    )


def adapted_mape_percent(y_true, y_pred, threshold):
    denominator = np.maximum(np.asarray(y_true), threshold)
    return np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred)) / denominator) * 100


daily_scaled_preprocessor = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

daily_models = {
    "Ridge Regression": Pipeline(
        steps=[
            ("preprocess", daily_scaled_preprocessor),
            ("model", Ridge(alpha=10.0)),
        ]
    ),
    "SVR RBF": Pipeline(
        steps=[
            ("preprocess", daily_scaled_preprocessor),
            # scikit-learn SVR with RBF kernel is the closest equivalent to Weka SMOreg RBF.
            ("model", log_target_model(SVR(kernel="rbf", C=30.0, epsilon=0.10, gamma="scale"))),
        ]
    ),
    "Random Forest": Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=400,
                    min_samples_leaf=3,
                    n_jobs=-1,
                    random_state=42,
                ),
            ),
        ]
    ),
    "HistGradientBoosting": Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            (
                "model",
                log_target_model(
                    HistGradientBoostingRegressor(
                        max_iter=350,
                        learning_rate=0.05,
                        max_leaf_nodes=31,
                        l2_regularization=0.10,
                        random_state=42,
                    )
                ),
            ),
        ]
    ),
}

mape_threshold = max(1.0, y_train_daily.max() * 0.01)
daily_metrics = []
daily_prediction_frames = []

for model_name, pipeline in daily_models.items():
    print(f"Training {model_name}...")
    pipeline.fit(X_train_daily, y_train_daily)
    y_pred = np.clip(pipeline.predict(X_test_daily), a_min=0, a_max=None)

    daily_metrics.append(
        {
            "model": model_name,
            "mae_kwh": mean_absolute_error(y_test_daily, y_pred),
            "rmse_kwh": np.sqrt(mean_squared_error(y_test_daily, y_pred)),
            "mape_adaptado_pct": adapted_mape_percent(y_test_daily, y_pred, mape_threshold),
            "r2": r2_score(y_test_daily, y_pred),
        }
    )

    model_predictions = model_daily.loc[test_mask_daily, ["data", "fotovoltaica_kwh", "n_horas_sol_prev"]].copy()
    model_predictions["model"] = model_name
    model_predictions["prediction_kwh"] = y_pred
    model_predictions["absolute_error_kwh"] = np.abs(model_predictions["fotovoltaica_kwh"] - y_pred)
    daily_prediction_frames.append(model_predictions)

daily_model_metrics = pd.DataFrame(daily_metrics).sort_values("rmse_kwh")
daily_model_predictions = pd.concat(daily_prediction_frames, ignore_index=True)

daily_model_metrics.to_csv(OUTPUT_DIR / "fotovoltaica_diaria_horas_sol_model_metrics.csv", index=False)
daily_model_predictions.to_csv(OUTPUT_DIR / "fotovoltaica_diaria_horas_sol_model_predictions.csv", index=False)

print(daily_model_metrics)

baseline = mean_absolute_error(y_test_daily, X_test_daily['lag_1d_fotovoltaica_kwh'])
print(f'Persistence MAE: {baseline / 1000:.2f} MWh')
