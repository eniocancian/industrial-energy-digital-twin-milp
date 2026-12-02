import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from src.schemas import DispatchResult, PlantConfig


def optimize_dispatch(
    demand_df: pd.DataFrame,
    config: PlantConfig | None = None,
    minimize_emissions: bool = False,
) -> DispatchResult:
    """
    Resolve o despacho horário ótimo (MILP via HiGHS) integrando:
    - Caldeiras (Gás Natural + Biomassa) com limites de rampa e estoque diário
    - Cogeração e Rede Elétrica (tarifação ponta/fora-ponta)
    - Bateria Industrial (BESS) com dinâmica de estado de carga (SoC)
    - Margem de segurança robusta para incerteza de previsão
    """
    if config is None:
        config = PlantConfig()

    df = demand_df.reset_index(drop=True)
    T = len(df)
    n_vars = 9 * T  # q_gas, q_bio, p_cogen, p_grid, u_gas, u_bio, p_chg, p_dis, soc

    # Índices das variáveis
    i_qgas = np.arange(0, T)
    i_qbio = np.arange(T, 2 * T)
    i_pcog = np.arange(2 * T, 3 * T)
    i_pgrd = np.arange(3 * T, 4 * T)
    i_ugas = np.arange(4 * T, 5 * T)
    i_ubio = np.arange(5 * T, 6 * T)
    i_pchg = np.arange(6 * T, 7 * T)
    i_pdis = np.arange(7 * T, 8 * T)
    i_soc = np.arange(8 * T, 9 * T)

    margin = 1.0 + (config.uncertainty_margin_pct / 100.0)
    d_th = df["thermal_demand_mwt"].to_numpy(dtype=float) * margin
    d_el = df["electric_demand_mwe"].to_numpy(dtype=float) * margin
    hours = df["hour"].to_numpy(dtype=int)

    # Fatores unitários
    gas_ef = config.gas_boiler.emission_factor_tco2_per_mwh / config.gas_boiler.efficiency
    bio_ef = config.biomass_boiler.emission_factor_tco2_per_mwh / config.biomass_boiler.efficiency
    grid_ef = config.grid.emission_factor_tco2_per_mwh

    gas_unit_cost = config.gas_boiler.fuel_cost_per_mwh / config.gas_boiler.efficiency
    bio_unit_cost = config.biomass_boiler.fuel_cost_per_mwh / config.biomass_boiler.efficiency

    # Função Objetivo
    c = np.zeros(n_vars)
    for t in range(T):
        tariff = (
            config.grid.peak_tariff_brl_mwh
            if hours[t] in config.grid.peak_hours
            else config.grid.off_peak_tariff_brl_mwh
        )
        if minimize_emissions:
            c[i_qgas[t]] = gas_ef
            c[i_qbio[t]] = bio_ef
            c[i_pgrd[t]] = grid_ef
            c[i_pchg[t]] = 1e-4
            c[i_pdis[t]] = 1e-4
        else:
            c[i_qgas[t]] = gas_unit_cost + config.carbon_tax_brl_per_tco2 * gas_ef
            c[i_qbio[t]] = bio_unit_cost + config.carbon_tax_brl_per_tco2 * bio_ef
            c[i_pgrd[t]] = tariff + config.carbon_tax_brl_per_tco2 * grid_ef
            c[i_pchg[t]] = config.bess.degradation_cost_brl_mwh
            c[i_pdis[t]] = config.bess.degradation_cost_brl_mwh

    # Limites (Bounds) e Integralidade
    lb = np.zeros(n_vars)
    ub = np.zeros(n_vars)
    integrality = np.zeros(n_vars, dtype=int)

    ub[i_qgas] = config.gas_boiler.max_load_mwt
    ub[i_qbio] = config.biomass_boiler.max_load_mwt
    ub[i_pcog] = config.cogen_turbine.max_power_mwe
    ub[i_pgrd] = config.grid.max_import_mwe
    ub[i_ugas] = 1.0
    ub[i_ubio] = 1.0
    integrality[i_ugas] = 1
    integrality[i_ubio] = 1

    if config.bess.enabled:
        ub[i_pchg] = config.bess.max_power_mwe
        ub[i_pdis] = config.bess.max_power_mwe
        lb[i_soc] = config.bess.min_soc_mwh
        ub[i_soc] = config.bess.capacity_mwh

    rows, lhs, rhs = [], [], []

    def add_con(coeffs: dict[int, float], lo: float, hi: float):
        row = np.zeros(n_vars)
        for idx, val in coeffs.items():
            row[idx] = val
        rows.append(row)
        lhs.append(lo)
        rhs.append(hi)

    for t in range(T):
        # 1. Balanço Térmico
        add_con({i_qgas[t]: 1.0, i_qbio[t]: 1.0}, d_th[t], d_th[t])

        # 2. Balanço Elétrico (com BESS)
        add_con(
            {i_pcog[t]: 1.0, i_pgrd[t]: 1.0, i_pdis[t]: 1.0, i_pchg[t]: -1.0},
            d_el[t],
            d_el[t],
        )

        # 3. Carga Mínima e Máxima das Caldeiras
        add_con({i_qgas[t]: 1.0, i_ugas[t]: -config.gas_boiler.max_load_mwt}, -np.inf, 0.0)
        add_con({i_qgas[t]: 1.0, i_ugas[t]: -config.gas_boiler.min_load_mwt}, 0.0, np.inf)
        add_con({i_qbio[t]: 1.0, i_ubio[t]: -config.biomass_boiler.max_load_mwt}, -np.inf, 0.0)
        add_con({i_qbio[t]: 1.0, i_ubio[t]: -config.biomass_boiler.min_load_mwt}, 0.0, np.inf)

        # 4. Acoplamento da Cogeração
        r_cogen = config.cogen_turbine.power_to_heat_ratio
        add_con({i_pcog[t]: 1.0, i_qgas[t]: -r_cogen, i_qbio[t]: -r_cogen}, -np.inf, 0.0)

        # 5. Rampas
        if t > 0:
            rg = config.gas_boiler.ramp_rate_mwt_per_h
            rb = config.biomass_boiler.ramp_rate_mwt_per_h
            add_con({i_qgas[t]: 1.0, i_qgas[t - 1]: -1.0}, -rg, rg)
            add_con({i_qbio[t]: 1.0, i_qbio[t - 1]: -1.0}, -rb, rb)

        # 6. Dinâmica da Bateria (SoC)
        if config.bess.enabled:
            eta_c = config.bess.charge_efficiency
            eta_d = config.bess.discharge_efficiency
            if t == 0:
                add_con(
                    {i_soc[t]: 1.0, i_pchg[t]: -eta_c, i_pdis[t]: 1.0 / eta_d},
                    config.bess.initial_soc_mwh,
                    config.bess.initial_soc_mwh,
                )
            else:
                add_con(
                    {i_soc[t]: 1.0, i_soc[t - 1]: -1.0, i_pchg[t]: -eta_c, i_pdis[t]: 1.0 / eta_d},
                    0.0,
                    0.0,
                )

    # 7. Limite de Estoque Diário de Biomassa
    if config.max_daily_biomass_mwt is not None:
        add_con({i_qbio[t]: 1.0 for t in range(T)}, 0.0, config.max_daily_biomass_mwt)

    # 8. Teto Diário de Emissões (ε-constraint)
    if config.max_daily_emissions_tco2 is not None:
        emis_coeffs = {}
        for t in range(T):
            emis_coeffs[i_qgas[t]] = gas_ef
            emis_coeffs[i_qbio[t]] = bio_ef
            emis_coeffs[i_pgrd[t]] = grid_ef
        add_con(emis_coeffs, 0.0, config.max_daily_emissions_tco2)

    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(np.vstack(rows), lhs, rhs),
    )

    if not res.success:
        return DispatchResult(
            status="Infeasible",
            total_cost_brl=0.0,
            total_emissions_tco2=0.0,
            hourly_schedule=[],
        )

    x = res.x
    schedule = []
    total_cost = 0.0
    total_emis = 0.0

    for t in range(T):
        tariff = (
            config.grid.peak_tariff_brl_mwh
            if hours[t] in config.grid.peak_hours
            else config.grid.off_peak_tariff_brl_mwh
        )
        qg, qb = float(x[i_qgas[t]]), float(x[i_qbio[t]])
        pc, pg = float(x[i_pcog[t]]), float(x[i_pgrd[t]])
        pchg, pdis, soc = float(x[i_pchg[t]]), float(x[i_pdis[t]]), float(x[i_soc[t]])

        h_emis = qg * gas_ef + qb * bio_ef + pg * grid_ef
        h_cost = (
            qg * gas_unit_cost
            + qb * bio_unit_cost
            + pg * tariff
            + config.carbon_tax_brl_per_tco2 * h_emis
            + config.bess.degradation_cost_brl_mwh * (pchg + pdis)
        )
        total_cost += h_cost
        total_emis += h_emis

        schedule.append(
            {
                "hour": int(hours[t]),
                "thermal_demand_mwt": round(float(d_th[t]), 3),
                "electric_demand_mwe": round(float(d_el[t]), 3),
                "q_gas_mwt": round(qg, 3),
                "q_bio_mwt": round(qb, 3),
                "p_cogen_mwe": round(pc, 3),
                "p_grid_mwe": round(pg, 3),
                "p_bess_charge_mwe": round(pchg, 3),
                "p_bess_discharge_mwe": round(pdis, 3),
                "bess_soc_mwh": round(soc, 3),
                "hourly_cost_brl": round(h_cost, 2),
                "hourly_emissions_tco2": round(h_emis, 4),
            }
        )

    return DispatchResult(
        status="Optimal",
        total_cost_brl=round(total_cost, 2),
        total_emissions_tco2=round(total_emis, 4),
        hourly_schedule=schedule,
    )


def compute_pareto_frontier(
    demand_df: pd.DataFrame,
    config: PlantConfig | None = None,
    steps: int = 6,
) -> pd.DataFrame:
    """Gera a Fronteira de Pareto via método ε-constraint."""
    cfg = (config or PlantConfig()).model_copy(deep=True)
    cfg.max_daily_emissions_tco2 = None

    anchor_cost = optimize_dispatch(demand_df, cfg, minimize_emissions=False)
    anchor_emis = optimize_dispatch(demand_df, cfg, minimize_emissions=True)

    if anchor_cost.status != "Optimal" or anchor_emis.status != "Optimal":
        return pd.DataFrame()

    e_max = anchor_cost.total_emissions_tco2
    e_min = anchor_emis.total_emissions_tco2

    caps = np.linspace(e_max, e_min, steps)
    records = []

    for idx, cap in enumerate(caps, start=1):
        step_cfg = cfg.model_copy(update={"max_daily_emissions_tco2": float(cap) + 1e-3})
        res = optimize_dispatch(demand_df, step_cfg, minimize_emissions=False)
        if res.status == "Optimal":
            records.append(
                {
                    "scenario": f"Pareto_{idx}",
                    "emissions_cap_tco2": round(float(cap), 4),
                    "total_emissions_tco2": res.total_emissions_tco2,
                    "total_cost_brl": res.total_cost_brl,
                }
            )

    pareto_df = pd.DataFrame(records).drop_duplicates(subset=["total_emissions_tco2"]).reset_index(drop=True)
    mac = [0.0]
    for i in range(1, len(pareto_df)):
        dc = pareto_df.loc[i, "total_cost_brl"] - pareto_df.loc[i - 1, "total_cost_brl"]
        de = pareto_df.loc[i - 1, "total_emissions_tco2"] - pareto_df.loc[i, "total_emissions_tco2"]
        mac.append(round(dc / de, 2) if de > 1e-4 else 0.0)
    pareto_df["marginal_abatement_cost_brl_tco2"] = mac
    return pareto_df