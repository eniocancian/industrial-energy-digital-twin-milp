import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.metrics import calculate_kpis
from src.optimizer import optimize_dispatch
from src.pareto_optimizer import ContinuousParetoOptimizer
from src.schemas import PlantConfig
from src.simulator import generate_plant_demand

st.set_page_config(
    page_title="Industrial Energy Digital Twin (MILP)",
    page_icon="⚡",
    layout="wide",
)

st.title("⚡ Industrial Energy Digital Twin — MILP, BESS & Pareto Contínuo")
st.markdown(
    "Despacho horário ótimo de utilidades industriais com **Armazenamento em Bateria (BESS)**, "
    "**Estoque de Biomassa**, **Margem Robusta** e **Fronteira de Pareto Interativa**."
)


@st.cache_data
def load_demand_data() -> pd.DataFrame:
    forecast_path = ROOT_DIR / "data" / "processed" / "forecast_24h.csv"
    if forecast_path.exists():
        return pd.read_csv(forecast_path)
    return generate_plant_demand(days=2, seed=42).tail(24).reset_index(drop=True)


# --- Sidebar: Parâmetros Econômicos, Físicos e Incerteza ---
st.sidebar.header("⚙️ Parâmetros da Planta")
gas_cost = st.sidebar.slider("Custo Gás Natural (R$/MWh)", 100.0, 350.0, 210.0, step=5.0)
bio_cost = st.sidebar.slider("Custo Biomassa (R$/MWh)", 80.0, 350.0, 245.0, step=5.0)
peak_tariff = st.sidebar.slider("Tarifa Elétrica Ponta (R$/MWh)", 400.0, 1200.0, 780.0, step=20.0)
carbon_tax = st.sidebar.slider("Taxa de Carbono (R$/tCO₂e)", 0.0, 600.0, 0.0, step=25.0)

st.sidebar.divider()
st.sidebar.header("🔋 BESS, Estoque & Incerteza")
bess_enabled = st.sidebar.toggle("Habilitar Bateria Industrial (BESS)", value=True)
bio_stock_limit = st.sidebar.slider("Estoque Diário Biomassa (MWt·h)", 100.0, 600.0, 500.0, step=25.0)
uncertainty_margin = st.sidebar.slider("Margem Robusta de Demanda (%)", 0.0, 15.0, 0.0, step=1.0)

config = PlantConfig()
config.gas_boiler.fuel_cost_per_mwh = gas_cost
config.biomass_boiler.fuel_cost_per_mwh = bio_cost
config.grid.peak_tariff_brl_mwh = peak_tariff
config.carbon_tax_brl_per_tco2 = carbon_tax
config.bess.enabled = bess_enabled
config.max_daily_biomass_mwt = bio_stock_limit
config.uncertainty_margin_pct = uncertainty_margin

demand_df = load_demand_data()
continuous_opt = ContinuousParetoOptimizer(demand_df, config)

if continuous_opt.pareto_df.empty:
    st.error("Otimização inviável com os parâmetros atuais. Aumente o estoque de biomassa ou reduza restrições.")
    st.stop()

# --- Controle Dinâmico da Fronteira de Pareto (conectado a TODOS os gráficos) ---
min_e = float(continuous_opt.pareto_df["total_emissions_tco2"].min())
max_e = float(continuous_opt.pareto_df["total_emissions_tco2"].max())

st.subheader("🎯 Controle de Operação na Fronteira de Pareto")
if np.isclose(min_e, max_e, atol=1e-2):
    active_result = optimize_dispatch(demand_df, config)
    st.info("Ótimo Único: a biomassa já é simultaneamente mais barata e mais limpa que o gás natural.")
else:
    target_cap = st.slider(
        "Selecione a Meta de Emissões Diárias (tCO₂e) — atualiza todos os gráficos abaixo em tempo real:",
        min_value=min_e,
        max_value=max_e,
        value=round((min_e + max_e) / 2.0, 2),
        step=0.2,
    )
    active_result = continuous_opt.optimize_dynamic_target(target_cap)

if active_result.status != "Optimal":
    st.error("Ponto selecionado inviável. Ajuste a meta de emissões.")
    st.stop()

kpis = calculate_kpis(active_result, config)
sched_df = pd.DataFrame(active_result.hourly_schedule)

# --- Linha 1: KPIs Principais ---
c1, c2, c3, c4 = st.columns(4)
c1.metric(
    "Custo Total (24h)",
    f"R$ {kpis['total_cost_brl']:,.2f}",
    f"Economia vs. Base: R$ {kpis['cost_savings_vs_baseline_brl']:,.2f}",
)
c2.metric(
    "Emissões Totais (24h)",
    f"{kpis['total_emissions_tco2']:.2f} tCO₂e",
    f"-{kpis['emissions_avoided_vs_baseline_tco2']:.2f} tCO₂e vs. Base",
    delta_color="inverse",
)
c3.metric("Participação Biomassa (Vapor)", f"{kpis['biomass_thermal_share_pct']:.1f}%")
c4.metric("Eficiência Térmica Global", f"{kpis['global_thermal_efficiency_pct']:.1f}%")

st.divider()

# --- Linha 2: Despacho Térmico e Elétrico + BESS ---
col_left, col_right = st.columns(2)

with col_left:
    st.subheader("🔥 Despacho Térmico Horário (MWt)")
    fig_thermal = go.Figure()
    fig_thermal.add_trace(go.Bar(x=sched_df["hour"], y=sched_df["q_bio_mwt"], name="Biomassa", marker_color="#2ca02c"))
    fig_thermal.add_trace(go.Bar(x=sched_df["hour"], y=sched_df["q_gas_mwt"], name="Gás Natural", marker_color="#ff7f0e"))
    fig_thermal.add_trace(
        go.Scatter(x=sched_df["hour"], y=sched_df["thermal_demand_mwt"], name="Demanda Térmica", mode="lines+markers", line=dict(color="#1f77b4", width=2))
    )
    fig_thermal.update_layout(barmode="stack", xaxis_title="Hora", yaxis_title="MWt", height=360)
    st.plotly_chart(fig_thermal, width="stretch")

with col_right:
    st.subheader("⚡ Despacho Elétrico & BESS (MWe)")
    fig_elec = go.Figure()
    fig_elec.add_trace(go.Bar(x=sched_df["hour"], y=sched_df["p_cogen_mwe"], name="Cogeração", marker_color="#17becf"))
    fig_elec.add_trace(go.Bar(x=sched_df["hour"], y=sched_df["p_grid_mwe"], name="Rede (SIN)", marker_color="#7f7f7f"))
    fig_elec.add_trace(go.Bar(x=sched_df["hour"], y=sched_df["p_bess_discharge_mwe"], name="BESS Descarga", marker_color="#9467bd"))
    fig_elec.add_trace(go.Bar(x=sched_df["hour"], y=-sched_df["p_bess_charge_mwe"], name="BESS Carga", marker_color="#e377c2"))
    fig_elec.add_trace(
        go.Scatter(x=sched_df["hour"], y=sched_df["electric_demand_mwe"], name="Demanda Elétrica", mode="lines+markers", line=dict(color="#d62728", width=2))
    )
    fig_elec.update_layout(barmode="relative", xaxis_title="Hora", yaxis_title="MWe", height=360)
    st.plotly_chart(fig_elec, width="stretch")

st.divider()

# --- Linha 3: Fronteira de Pareto + Comparativo Baseline vs. Otimizado ---
p_col1, p_col2 = st.columns([3, 2])

with p_col1:
    st.subheader("🌱 Fronteira de Pareto Contínua")
    fig_pareto = go.Figure()
    if not np.isclose(min_e, max_e, atol=1e-2):
        interp_x = np.linspace(min_e, max_e, 100)
        interp_y = [continuous_opt.estimate_cost_for_emissions(x) for x in interp_x]
        fig_pareto.add_trace(go.Scatter(x=interp_x, y=interp_y, mode="lines", name="Curva Contínua", line=dict(color="#2ca02c", width=2)))
    fig_pareto.add_trace(
        go.Scatter(
            x=continuous_opt.pareto_df["total_emissions_tco2"],
            y=continuous_opt.pareto_df["total_cost_brl"],
            mode="markers",
            name="Pontos MILP",
            marker=dict(size=9, color="#1f77b4"),
        )
    )
    fig_pareto.add_trace(
        go.Scatter(
            x=[active_result.total_emissions_tco2],
            y=[active_result.total_cost_brl],
            mode="markers",
            name="Operação Atual",
            marker=dict(size=14, color="#d62728", symbol="star"),
        )
    )
    fig_pareto.update_layout(xaxis_title="Emissões (tCO₂e / 24h)", yaxis_title="Custo (R$ / 24h)", height=360)
    st.plotly_chart(fig_pareto, width="stretch")

with p_col2:
    st.subheader("📊 Baseline vs. Otimizado")
    base_cost = kpis["total_cost_brl"] + kpis["cost_savings_vs_baseline_brl"]
    base_emis = kpis["total_emissions_tco2"] + kpis["emissions_avoided_vs_baseline_tco2"]
    fig_comp = go.Figure(
        data=[
            go.Bar(name="Baseline (100% Gás+Rede)", x=["Custo (k R$)", "Emissões (tCO₂e)"], y=[base_cost / 1000, base_emis], marker_color="#7f7f7f"),
            go.Bar(name="Digital Twin (Otimizado)", x=["Custo (k R$)", "Emissões (tCO₂e)"], y=[kpis["total_cost_brl"] / 1000, kpis["total_emissions_tco2"]], marker_color="#2ca02c"),
        ]
    )
    fig_comp.update_layout(barmode="group", height=360)
    st.plotly_chart(fig_comp, width="stretch")

# --- Exportação da Ordem de Despacho ---
st.divider()
csv_bytes = sched_df.to_csv(index=False).encode("utf-8")
st.download_button(
    label="📥 Exportar Ordem de Despacho Horário (.CSV)",
    data=csv_bytes,
    file_name="ordem_despacho_milp_24h.csv",
    mime="text/csv",
)