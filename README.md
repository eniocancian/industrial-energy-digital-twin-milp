# ⚡🏭 Industrial Energy Digital Twin: Otimização Multiobjetivo de Utilidades Industriais via MILP, BESS e Fronteira de Pareto Contínua 🌱🚀

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![SciPy HiGHS](https://img.shields.io/badge/Solver-SciPy%20HiGHS%20(MILP)-orange.svg)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B.svg)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

---

## 📄 1. Resumo (Abstract) ✨

Este trabalho apresenta o desenvolvimento e a validação de um **Gêmeo Digital de Energia Industrial** ⚡🏭 voltado à otimização do despacho horário (horizonte de 24 horas ⏱️) de centrais de utilidades térmicas 🔥 e elétricas 🔌. O sistema integra **Programação Linear Inteira Mista (MILP)** 🧮 via solver HiGHS, armazenamento de energia em bateria industrial (**BESS** 🔋), restrições físicas de rampa 📈 e estoque de biomassa 🪵, margem de segurança robusta 🛡️ contra incerteza de demanda e uma aproximação contínua da **Fronteira de Pareto** 📊 pelo método $\epsilon$-constraint. Nos cenários avaliados, a otimização demonstrou capacidade de reduzir as emissões diárias de carbono em até **69,0%** 🌍📉 (de 92,90 para 28,78 tCO₂e/dia) com quantificação explícita do *green premium* 💚💰, além de gerar economias operacionais superiores a **R$ 30.691,02/dia** 💸 frente à operação convencional (*baseline*) por meio de cogeração ⚙️ e arbitragem tarifária no horário de ponta ⏰.

---

## 🎯 2. Introdução e Problema de Negócio 🏭💼

Plantas industriais de processo operam sob forte acoplamento entre utilidades térmicas (vapor 💨) e elétricas ⚡, enfrentando simultaneamente volatilidade nos preços de combustíveis ⛽, estruturas tarifárias horossazonais (ponta 🔴 vs. fora-ponta 🟢) e metas corporativas de descarbonização (Escopos 1 e 2 🌱). Decisões manuais ou baseadas apenas em regras heurísticas 🧠 costumam subutilizar a cogeração, ignorar oportunidades de arbitragem com armazenamento 🔋 e falhar em quantificar o custo marginal real de cada tonelada de CO₂ abatida ⚖️.

O objetivo deste projeto é construir uma arquitetura modular e reproduzível 🧩 — composta por motor de otimização 🧮, API REST 🌐, painel interativo 📊 e suíte de testes automatizados ✅ — capaz de transformar restrições termodinâmicas 🌡️, operacionais ⚙️ e ambientais 🌿 em ordens de despacho horárias ótimas 🚀.

---

## 🔬 3. Metodologia 🧪

### 🏗️ 3.1. Arquitetura do Sistema

O projeto foi estruturado seguindo princípios de separação de responsabilidades 🧱 e validação estrita de contratos físicos 🛡️:

```text
industrial-energy-digital-twin-milp/
├── api/
│   └── main.py                  # 🌐 Interface REST (FastAPI) para integração em produção
├── app/
│   └── streamlit_app.py         # 📊 Painel interativo (Plotly + Pareto contínuo + Exportação CSV)
├── src/
│   ├── schemas.py               # 🛡️ Contratos de engenharia e validação física (Pydantic)
│   ├── simulator.py             # 📈 Gerador sintético de curvas horárias de demanda
│   ├── optimizer.py             # 🧮 Formulação MILP (SciPy HiGHS) e método ε-constraint
│   ├── pareto_optimizer.py      # 🎯 Interpolação contínua da Fronteira de Pareto
│   └── metrics.py               # 📏 Cálculo de KPIs econômicos, termodinâmicos e ESG
├── tests/
│   ├── test_optimizer.py        # ✅ Verificação de balanços, rampas, estoque, BESS e Pareto
│   └── test_schemas.py          # 🧪 Testes unitários de fronteiras físicas
└── .github/workflows/
    └── ci.yml                   # 🤖 Integração Contínua (Pytest via GitHub Actions)
```

### 📐 3.2. Formulação Matemática (MILP) 🧮

O problema de despacho horário ($t \in \{1, \dots, 24\}$) ⏱️ é modelado como um programa linear inteiro misto com variáveis contínuas de fluxo energético ($Q_{\mathrm{gas},t}, Q_{\mathrm{bio},t}, P_{\mathrm{cogen},t}, P_{\mathrm{grid},t}, P^{\mathrm{chg}}_t, P^{\mathrm{dis}}_t, SoC_t$) e variáveis binárias de *unit commitment* ($u_{\mathrm{gas},t}, u_{\mathrm{bio},t} \in \{0, 1\}$) 🔀.

💰 **Função Objetivo (Minimização de OPEX + Carbono + Degradação):**

```math
\min \sum_{t=1}^{24} \left( \frac{c_{\mathrm{gas}}}{\eta_{\mathrm{gas}}} Q_{\mathrm{gas},t} + \frac{c_{\mathrm{bio}}}{\eta_{\mathrm{bio}}} Q_{\mathrm{bio},t} + \tau_t P_{\mathrm{grid},t} + c_{\mathrm{CO2}} E_t + c_{\mathrm{deg}} \left(P^{\mathrm{chg}}_t + P^{\mathrm{dis}}_t\right) \right)
```

🌍 Onde $E_t$ representa as emissões horárias totais (Escopo 1 das caldeiras 🔥 + Escopo 2 da rede elétrica 🔌):

```math
E_t = \frac{f_{\mathrm{gas}}}{\eta_{\mathrm{gas}}} Q_{\mathrm{gas},t} + \frac{f_{\mathrm{bio}}}{\eta_{\mathrm{bio}}} Q_{\mathrm{bio},t} + f_{\mathrm{grid}} P_{\mathrm{grid},t}
```

🔒 **Principais Restrições Físicas e Operacionais:**

🔥 **1. Balanço Térmico com Margem Robusta ($\delta_{\mathrm{robusta}}$):**

```math
Q_{\mathrm{gas},t} + Q_{\mathrm{bio},t} = D^{\mathrm{th}}_t \cdot (1 + \delta_{\mathrm{robusta}})
```

⚡ **2. Balanço Elétrico Integrado ao BESS:**

```math
P_{\mathrm{cogen},t} + P_{\mathrm{grid},t} + P^{\mathrm{dis}}_t - P^{\mathrm{chg}}_t = D^{\mathrm{el}}_t \cdot (1 + \delta_{\mathrm{robusta}})
```

⚙️ **3. Acoplamento de Cogeração (Razão Potência/Calor $r_{\mathrm{cogen}}$):**

```math
P_{\mathrm{cogen},t} \le r_{\mathrm{cogen}} \cdot \left(Q_{\mathrm{gas},t} + Q_{\mathrm{bio},t}\right)
```

🔋 **4. Dinâmica do Estado de Carga do BESS ($SoC_t$):**

```math
SoC_t = SoC_{t-1} + \eta_{\mathrm{chg}} P^{\mathrm{chg}}_t - \frac{1}{\eta_{\mathrm{dis}}} P^{\mathrm{dis}}_t, \quad SoC_{\min} \le SoC_t \le SoC_{\max}
```

📈 **5. Limites de Carga Mínima/Máxima e Taxas de Rampa ($R_k$):**

```math
u_{k,t} Q_{k,\min} \le Q_{k,t} \le u_{k,t} Q_{k,\max}, \quad |Q_{k,t} - Q_{k,t-1}| \le R_k \quad \forall k \in \{\mathrm{gas}, \mathrm{bio}\}
```

🪵🌱 **6. Estoque Diário de Biomassa e Teto de Emissões ($\epsilon$-constraint):**

```math
\sum_{t=1}^{24} Q_{\mathrm{bio},t} \le S_{\mathrm{bio}}, \quad \sum_{t=1}^{24} E_t \le \epsilon_{\mathrm{CO2}}
```

### 🎯 3.3. Aproximação Contínua da Fronteira de Pareto 📉

A partir das duas soluções-âncora ⚓ (mínimo custo econômico 💰 e mínima emissão absoluta 🌱), o algoritmo aplica o método $\epsilon$-constraint em $N$ níveis discretos de teto de carbono. Sobre os pontos ótimos resultantes, ajusta-se uma função contínua $C = f(E)$ via interpolação linear por partes (`scipy.interpolate.interp1d`) 📈, permitindo estimar instantaneamente o OPEX para qualquer meta intermediária de emissões e validar o ponto escolhido executando o solver MILP em tempo real ⚡.

### 🌡️ 3.4. Avaliação Termodinâmica e Validação ✅

Os ganhos econômicos e ambientais são mensurados contra um cenário **Baseline** 🏚️ (100% demanda térmica em gás natural e 100% demanda elétrica importada da rede, sem cogeração ou BESS). A eficiência térmica global respeita estritamente a Primeira Lei da Termodinâmica ($\eta_{\mathrm{global}} = \frac{\sum Q_{\mathrm{util}}}{\sum E_{\mathrm{combustivel}}}$) 🔬. A integridade do modelo é garantida por uma suíte automatizada em `pytest` 🧪 verificando balanços de massa/energia, rampas, limites de estoque, infeasibilidade e contratos Pydantic 🛡️.

---

## 📊 4. Resultados e Discussões 💡

### 🌱 4.1. Análise de Trade-off na Fronteira de Pareto (OPEX 💰 vs. ESG 🌍)

No cenário de referência com *green premium* na biomassa (Gás Natural a R$ 210,00/MWh 🔥, Biomassa a R$ 245,00/MWh 🪵 e Tarifa Ponta a R$ 780,00/MWh ⚡), a varredura da Fronteira de Pareto em 10 cenários evidenciou um trade-off estritamente monotônico entre custo operacional e intensidade de carbono:

| 🎯 Cenário | 🌍 Emissões Totais (tCO₂e / 24h) | 💰 Custo Total (R$ / 24h) | ⚙️ Perfil Operacional |
| :--- | :---: | :---: | :--- |
| 🟠 **Pareto_1 (Extremo Econômico)** | 92,90 | R$ 163.900,13 | 🔥 Máxima participação de gás natural |
| 🔵 **Ponto Intermediário (Alvo Dinâmico)** | 60,84 | R$ 176.696,05 | ⚖️ Mix balanceado gás/biomassa |
| 🟢 **Pareto_10 (Extremo ESG)** | 28,78 | R$ 189.941,97 | 🌿 Máxima descarbonização via biomassa |

* 📉 **Redução Máxima de Emissões:** A transição do extremo econômico (`Pareto_1`) ao extremo ESG (`Pareto_10`) abate **64,12 tCO₂e/dia** (**-69,0%** 🌍) a um acréscimo de OPEX de **R$ 26.041,84/dia**, resultando em um custo médio de abatimento de aproximadamente **R$ 406,14 / tCO₂e** 💵.
* 🎯 **Aderência da Curva Contínua:** A validação do ponto dinâmico (meta de 60,84 tCO₂e) via execução direta do MILP coincidiu exatamente sobre a curva interpolada (R$ 176.696,05), confirmando a precisão da aproximação contínua para suporte à decisão em tempo real ⚡.

### 🔋 4.2. Arbitragem Tarifária com BESS e Operação sob Margem Robusta 🛡️

Em teste de estresse operacional combinando **BESS habilitado** 🔋, **estoque de biomassa limitado a 500 MWt·h** 🪵 e **margem robusta de +15% sobre a demanda** 🛡️, o otimizador manteve a factibilidade física em todas as 24 horas ⏱️:

* 💸 **Desempenho Econômico e ESG:** Custo total de **R$ 190.760,47/24h** com **91,04 tCO₂e**, representando uma **economia de R$ 30.691,02/dia** 💰 e redução de **64,05 tCO₂e/dia** 🌱 em comparação ao cenário *baseline* (participação de 42,2% de biomassa no vapor 💨).
* ⚡ **Comportamento do BESS:** O solver executou arbitragem tarifária de forma autônoma 🤖, concentrando o carregamento da bateria em janelas fora de ponta (11h–12h 🟢) e descarregando a energia armazenada exatamente durante o horário de ponta (18h–20h 🔴), mitigando a importação da rede a R$ 780,00/MWh 🔌.

### ✅ 4.3. Verificação Automatizada 🧪

Todos os testes unitários e de integração da suíte `pytest` foram executados com sucesso (**100% de aprovação** 🟢), confirmando o cumprimento exato dos balanços térmico e elétrico, respeito às taxas de rampa, obediência ao teto de estoque de biomassa e detecção correta de cenários inviáveis 🛡️.

---

## 🏁 5. Conclusões e Trabalhos Futuros 🚀

O Gêmeo Digital desenvolvido comprova que a modelagem MILP 🧮 acoplada à interpolação contínua da Fronteira de Pareto 📊 é uma ferramenta eficaz para traduzir metas ESG abstratas 🌱 em decisões horárias concretas de engenharia 🏭. A integração de BESS 🔋 e margem robusta 🛡️ eleva o realismo operacional, protegendo a planta tanto contra picos tarifários ⚡ quanto contra desvios de previsão de demanda 📈.

🔮 **Próximos passos sugeridos para evolução da pesquisa:**
* ⏱️ Incorporação de restrições de tempo mínimo ligada/desligada (*Min Up/Down Time*) e custos de partida (*startup costs*) para caldeiras industriais.
* 🎲 Expansão para programação estocástica em dois estágios (*Two-Stage Stochastic Programming*) utilizando cenários probabilísticos (P10/P50/P90) derivados de modelos de previsão de séries temporais.
* 🔌 Integração com historiadores industriais (ex: OPC-UA / PI System) via endpoint `/optimize` do FastAPI 🌐.

---

## 🚀 6. Reprodutibilidade e Execução 💻

### 📦 1. Instalar dependências
```bash
pip install numpy pandas scipy pydantic pytest fastapi uvicorn streamlit plotly
```

### 📊 2. Executar o Dashboard Interativo (Streamlit)
```bash
streamlit run app/streamlit_app.py
```

### 🌐 3. Executar a API REST (FastAPI)
```bash
uvicorn api.main:app --reload
```
📖 Documentação interativa (Swagger UI) em `[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)`.

### 🧪 4. Rodar a Suíte de Testes
```bash
pytest -v
```

---

## 👤 Autor 👨‍💻

**Ênio Fernando Cancian Júnior**  
🧪 Engenheiro Químico | 📊 MBA em Data Science, Analytics & IA (USP/Esalq)  
🔗 [GitHub](https://github.com/eniocancian)