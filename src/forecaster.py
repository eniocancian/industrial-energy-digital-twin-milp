from pathlib import Path
from typing import Dict, Tuple
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error


def _build_features(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    """Cria features cíclicas e defasagens (lags) seguras para horizonte de 24h."""
    feat = pd.DataFrame(index=df.index)
    feat["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24.0)
    feat["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24.0)
    feat["is_weekend"] = df["is_weekend"].astype(float)
    feat["lag_24"] = df[target_col].shift(24)
    feat["lag_48"] = df[target_col].shift(48)
    feat["rolling_mean_24"] = df[target_col].shift(24).rolling(24).mean()
    return feat


def _train_and_predict_target(
    df: pd.DataFrame,
    target_col: str,
    horizon: int = 24,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Avalia o modelo nos últimos `horizon` registros (holdout temporal) e
    retreina com todos os dados para prever as próximas `horizon` horas.
    """
    features = _build_features(df, target_col)
    valid_mask = features.notna().all(axis=1)

    X = features.loc[valid_mask]
    y = df.loc[valid_mask, target_col]

    # Validação temporal (últimas 24h como teste)
    X_train, X_val = X.iloc[:-horizon], X.iloc[-horizon:]
    y_train, y_val = y.iloc[:-horizon], y.iloc[-horizon:]

    val_model = Ridge(alpha=1.0)
    val_model.fit(X_train, y_train)
    y_val_pred = val_model.predict(X_val)

    metrics = {
        "mae": round(float(mean_absolute_error(y_val, y_val_pred)), 3),
        "rmse": round(float(root_mean_squared_error(y_val, y_val_pred)), 3),
    }

    # Retreino final com 100% do histórico válido
    final_model = Ridge(alpha=1.0)
    final_model.fit(X, y)

    # Construção das features futuras (próximas 24h)
    last_ts = pd.to_datetime(df["timestamp"].iloc[-1])
    future_ts = pd.date_range(start=last_ts + pd.Timedelta(hours=1), periods=horizon, freq="h")

    future_feat = pd.DataFrame(
        {
            "hour_sin": np.sin(2 * np.pi * future_ts.hour / 24.0),
            "hour_cos": np.cos(2 * np.pi * future_ts.hour / 24.0),
            "is_weekend": (future_ts.dayofweek >= 5).astype(float),
            "lag_24": df[target_col].iloc[-horizon:].to_numpy(),
            "lag_48": df[target_col].iloc[-2 * horizon : -horizon].to_numpy(),
            "rolling_mean_24": np.full(horizon, df[target_col].iloc[-horizon:].mean()),
        }
    )

    preds = np.clip(final_model.predict(future_feat), 0.1, None).round(2)
    return preds, metrics


def forecast_next_24h(history_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Dict[str, float]]]:
    """Prevê a demanda térmica (MWt) e elétrica (MWe) para as próximas 24 horas."""
    df = history_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    thermal_preds, thermal_metrics = _train_and_predict_target(df, "thermal_demand_mwt", horizon=24)
    electric_preds, electric_metrics = _train_and_predict_target(df, "electric_demand_mwe", horizon=24)

    last_ts = df["timestamp"].iloc[-1]
    future_ts = pd.date_range(start=last_ts + pd.Timedelta(hours=1), periods=24, freq="h")

    forecast_df = pd.DataFrame(
        {
            "timestamp": future_ts,
            "hour": future_ts.hour,
            "day_of_week": future_ts.dayofweek,
            "is_weekend": (future_ts.dayofweek >= 5).astype(int),
            "thermal_demand_mwt": thermal_preds,
            "electric_demand_mwe": electric_preds,
        }
    )

    all_metrics = {
        "thermal_demand_mwt": thermal_metrics,
        "electric_demand_mwe": electric_metrics,
    }
    return forecast_df, all_metrics


if __name__ == "__main__":
    df_hist = pd.read_csv("data/raw/plant_demand_history.csv")
    df_forecast, eval_metrics = forecast_next_24h(df_hist)

    out_path = Path("data/processed/forecast_24h.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df_forecast.to_csv(out_path, index=False)

    print("Métricas de Validação (Holdout 24h):")
    for target, m in eval_metrics.items():
        print(f"  - {target}: MAE = {m['mae']} | RMSE = {m['rmse']}")

    print(f"\nPrevisão salva em: {out_path}")
    print(df_forecast.head())