from src.schemas import DispatchResult, PlantConfig


def calculate_kpis(result: DispatchResult, config: PlantConfig) -> dict:
    """
    Calcula KPIs econômicos, operacionais e de ESG comparando o despacho
    otimizado contra um cenário Baseline (100% Gás Natural + 100% Rede Elétrica).
    """
    if not result.hourly_schedule:
        return {
            "total_cost_brl": 0.0,
            "total_emissions_tco2": 0.0,
            "cost_savings_vs_baseline_brl": 0.0,
            "emissions_avoided_vs_baseline_tco2": 0.0,
            "biomass_thermal_share_pct": 0.0,
            "global_thermal_efficiency_pct": 0.0,
        }

    gas_unit_cost = config.gas_boiler.fuel_cost_per_mwh / config.gas_boiler.efficiency
    gas_ef = config.gas_boiler.emission_factor_tco2_per_mwh / config.gas_boiler.efficiency
    grid_ef = config.grid.emission_factor_tco2_per_mwh

    total_q_gas = 0.0
    total_q_bio = 0.0
    baseline_cost = 0.0
    baseline_emis = 0.0

    for row in result.hourly_schedule:
        d_th = row["thermal_demand_mwt"]
        d_el = row["electric_demand_mwe"]
        hour = row["hour"]

        tariff = (
            config.grid.peak_tariff_brl_mwh
            if hour in config.grid.peak_hours
            else config.grid.off_peak_tariff_brl_mwh
        )

        # Baseline: 100% demanda térmica no Gás Natural + 100% elétrica na Rede (sem BESS/Cogen)
        h_base_emis = d_th * gas_ef + d_el * grid_ef
        h_base_cost = (
            d_th * gas_unit_cost
            + d_el * tariff
            + config.carbon_tax_brl_per_tco2 * h_base_emis
        )

        baseline_cost += h_base_cost
        baseline_emis += h_base_emis

        total_q_gas += row["q_gas_mwt"]
        total_q_bio += row["q_bio_mwt"]

    total_thermal = total_q_gas + total_q_bio
    fuel_input_mwh = (
        (total_q_gas / config.gas_boiler.efficiency)
        + (total_q_bio / config.biomass_boiler.efficiency)
    )

    biomass_share = (total_q_bio / total_thermal * 100.0) if total_thermal > 0 else 0.0
    global_eff = (total_thermal / fuel_input_mwh * 100.0) if fuel_input_mwh > 0 else 0.0

    return {
        "total_cost_brl": round(result.total_cost_brl, 2),
        "total_emissions_tco2": round(result.total_emissions_tco2, 4),
        "cost_savings_vs_baseline_brl": round(baseline_cost - result.total_cost_brl, 2),
        "emissions_avoided_vs_baseline_tco2": round(baseline_emis - result.total_emissions_tco2, 4),
        "biomass_thermal_share_pct": round(biomass_share, 2),
        "global_thermal_efficiency_pct": round(global_eff, 2),
    }