import numpy as np
import pytest

from src.metrics import calculate_kpis
from src.optimizer import compute_pareto_frontier, optimize_dispatch
from src.schemas import PlantConfig
from src.simulator import generate_plant_demand


@pytest.fixture
def sample_24h_df():
    return generate_plant_demand(days=2, seed=42).tail(24).reset_index(drop=True)


def test_optimize_dispatch_satisfies_energy_balances(sample_24h_df):
    cfg = PlantConfig()
    res = optimize_dispatch(sample_24h_df, cfg)

    assert res.status == "Optimal"
    assert len(res.hourly_schedule) == 24

    for row in res.hourly_schedule:
        assert np.isclose(row["q_gas_mwt"] + row["q_bio_mwt"], row["thermal_demand_mwt"], atol=1e-2)
        net_elec = row["p_cogen_mwe"] + row["p_grid_mwe"] + row["p_bess_discharge_mwe"] - row["p_bess_charge_mwe"]
        assert np.isclose(net_elec, row["electric_demand_mwe"], atol=1e-2)


def test_optimize_dispatch_respects_ramp_rates(sample_24h_df):
    cfg = PlantConfig()
    res = optimize_dispatch(sample_24h_df, cfg)
    sched = res.hourly_schedule

    for t in range(1, len(sched)):
        assert abs(sched[t]["q_gas_mwt"] - sched[t - 1]["q_gas_mwt"]) <= cfg.gas_boiler.ramp_rate_mwt_per_h + 1e-2
        assert abs(sched[t]["q_bio_mwt"] - sched[t - 1]["q_bio_mwt"]) <= cfg.biomass_boiler.ramp_rate_mwt_per_h + 1e-2


def test_biomass_stock_limit_is_respected(sample_24h_df):
    cfg = PlantConfig(max_daily_biomass_mwt=200.0)
    res = optimize_dispatch(sample_24h_df, cfg)
    assert res.status == "Optimal"
    total_bio = sum(r["q_bio_mwt"] for r in res.hourly_schedule)
    assert total_bio <= 200.0 + 1e-2


def test_impossible_emissions_cap_returns_infeasible(sample_24h_df):
    cfg = PlantConfig(max_daily_emissions_tco2=0.01)
    res = optimize_dispatch(sample_24h_df, cfg)
    assert res.status == "Infeasible"


def test_pareto_frontier_with_green_premium(sample_24h_df):
    cfg = PlantConfig()
    cfg.biomass_boiler.fuel_cost_per_mwh = 245.0
    pareto_df = compute_pareto_frontier(sample_24h_df, cfg, steps=5)

    assert len(pareto_df) >= 2
    assert pareto_df["total_emissions_tco2"].iloc[0] >= pareto_df["total_emissions_tco2"].iloc[-1]


def test_metrics_calculation(sample_24h_df):
    cfg = PlantConfig()
    res = optimize_dispatch(sample_24h_df, cfg)
    kpis = calculate_kpis(res, cfg)
    assert kpis["global_thermal_efficiency_pct"] > 50.0