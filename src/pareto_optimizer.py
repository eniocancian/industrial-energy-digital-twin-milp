import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

from src.optimizer import compute_pareto_frontier, optimize_dispatch
from src.schemas import DispatchResult, PlantConfig


class ContinuousParetoOptimizer:
    """Implementa uma aproximação contínua da Fronteira de Pareto."""

    def __init__(self, demand_df: pd.DataFrame, config: PlantConfig | None = None):
        self.demand_df = demand_df
        self.config = config or PlantConfig()
        self.pareto_df = pd.DataFrame()
        self.interpolator = None
        self.fit_pareto_frontier()

    def fit_pareto_frontier(self, steps: int = 10):
        """Calcula a fronteira discreta e cria a função de interpolação."""
        self.pareto_df = compute_pareto_frontier(
            self.demand_df, self.config, steps=steps
        )
        emissions = self.pareto_df["total_emissions_tco2"].values
        costs = self.pareto_df["total_cost_brl"].values

        # Garante ordem estritamente crescente para interpolação
        sort_idx = np.argsort(emissions)
        emissions = emissions[sort_idx]
        costs = costs[sort_idx]

        # Cria função contínua Custo = f(Emissões)
        self.interpolator = interp1d(
            emissions,
            costs,
            kind="linear",
            fill_value="extrapolate",
        )

    def estimate_cost_for_emissions(self, emissions_tco2: float) -> float:
        """Estima o custo operacional para uma meta de emissão específica."""
        if self.interpolator is None:
            raise RuntimeError("Otimizador contínuo não foi ajustado.")
        return float(self.interpolator(emissions_tco2))

    def optimize_dynamic_target(
        self, target_emissions_cap: float
    ) -> DispatchResult:
        """
        Executa o despacho MILP ajustado para um teto de emissão dinâmico,
        validando a estimativa contínua.
        """
        dynamic_cfg = self.config.model_copy(
            update={"max_daily_emissions_tco2": target_emissions_cap}
        )
        return optimize_dispatch(self.demand_df, dynamic_cfg)


if __name__ == "__main__":
    df_hist = pd.read_csv("data/raw/plant_demand_history.csv")
    sample_24h = df_hist.tail(24)

    print("=== Inicializando Otimizador Contínuo de Pareto ===")
    continuous_opt = ContinuousParetoOptimizer(sample_24h)

    print("\nTabela da Fronteira Discreta:")
    print(
        continuous_opt.pareto_df[
            ["scenario", "total_emissions_tco2", "total_cost_brl"]
        ].to_string(index=False)
    )

    # Simula uma meta intermediária arbitrária (ex: média entre extremos)
    min_e = continuous_opt.pareto_df["total_emissions_tco2"].min()
    max_e = continuous_opt.pareto_df["total_emissions_tco2"].max()
    mid_target = (min_e + max_e) / 2.0

    estimated_cost = continuous_opt.estimate_cost_for_emissions(mid_target)
    print(
        f"\nMeta Alvo de Emissão: {mid_target:.2f} tCO2e | Custo Estimado: R$ {estimated_cost:,.2f}"
    )

    # Executa o despacho real para validar o ponto contínuo
    validation_result = continuous_opt.optimize_dynamic_target(mid_target)
    print(f"Status do Despacho Otimizado: {validation_result.status}")
    print(
        f"Custo Real do Despacho: R$ {validation_result.total_cost_brl:,.2f}"
    )
    print(
        f"Emissões Reais do Despacho: {validation_result.total_emissions_tco2:.2f} tCO2e"
    )