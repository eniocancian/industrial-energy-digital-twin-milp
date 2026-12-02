from pathlib import Path
import numpy as np
import pandas as pd


def generate_plant_demand(
    days: int = 30,
    start_date: str = "2026-11-01",
    seed: int = 42,
) -> pd.DataFrame:
    """
    Gera séries horárias sintéticas realistas de demanda térmica (vapor em MWt)
    e elétrica (MWe) para uma planta industrial de processos contínuos.
    """
    rng = np.random.default_rng(seed)
    total_hours = days * 24
    timestamps = pd.date_range(start=start_date, periods=total_hours, freq="h")

    hour = timestamps.hour.to_numpy()
    day_of_week = timestamps.dayofweek.to_numpy()

    # Sazonalidade diária: maior carga nos turnos comerciais/produtivos (07h-19h)
    daily_thermal_cycle = 4.5 * np.sin(2 * np.pi * (hour - 6) / 24)
    daily_electric_cycle = 1.8 * np.sin(2 * np.pi * (hour - 7) / 24)

    # Redução moderada de carga nos fins de semana (sábado=5, domingo=6)
    weekend_factor = np.where(day_of_week >= 5, 0.85, 1.0)

    # Demanda base + ciclo + ruído gaussiano autocorrelacionado (AR1 simples)
    thermal_noise = np.zeros(total_hours)
    electric_noise = np.zeros(total_hours)
    for t in range(1, total_hours):
        thermal_noise[t] = 0.65 * thermal_noise[t - 1] + rng.normal(0, 0.65)
        electric_noise[t] = 0.60 * electric_noise[t - 1] + rng.normal(0, 0.25)

    thermal_demand_mwt = (22.0 + daily_thermal_cycle) * weekend_factor + thermal_noise
    electric_demand_mwe = (7.5 + daily_electric_cycle) * weekend_factor + electric_noise

    # Garantir limites físicos positivos compatíveis com a planta
    thermal_demand_mwt = np.clip(thermal_demand_mwt, 10.0, 38.0).round(2)
    electric_demand_mwe = np.clip(electric_demand_mwe, 3.0, 14.0).round(2)

    # Temperatura ambiente simulada (variável exógena útil para o forecaster)
    ambient_temp_c = (
        23.0 + 5.0 * np.sin(2 * np.pi * (hour - 9) / 24) + rng.normal(0, 0.8, total_hours)
    ).round(1)

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "hour": hour,
            "day_of_week": day_of_week,
            "is_weekend": (day_of_week >= 5).astype(int),
            "ambient_temp_c": ambient_temp_c,
            "thermal_demand_mwt": thermal_demand_mwt,
            "electric_demand_mwe": electric_demand_mwe,
        }
    )


def save_simulated_data(output_path: str = "data/raw/plant_demand_history.csv", days: int = 30) -> Path:
    """Gera e salva o dataset histórico em CSV."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_plant_demand(days=days)
    df.to_csv(path, index=False)
    return path


if __name__ == "__main__":
    saved_file = save_simulated_data()
    df_preview = pd.read_csv(saved_file)
    print(f"Dataset salvo em: {saved_file} ({len(df_preview)} registros horários)")
    print(df_preview.head())