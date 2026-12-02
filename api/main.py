from typing import List
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from src.metrics import calculate_kpis
from src.optimizer import optimize_dispatch
from src.schemas import DispatchResult, PlantConfig

app = FastAPI(
    title="Industrial Energy Digital Twin API",
    description="API MILP para despacho ótimo de utilidades industriais, BESS e ESG.",
    version="2.0.0",
)


class HourlyDemandItem(BaseModel):
    hour: int
    thermal_demand_mwt: float
    electric_demand_mwe: float


class OptimizeRequest(BaseModel):
    demand: List[HourlyDemandItem]
    config: PlantConfig = PlantConfig()


class OptimizeResponse(BaseModel):
    result: DispatchResult
    kpis: dict


@app.get("/health")
def health_check():
    return {"status": "ok", "solver": "HiGHS (SciPy MILP)"}


@app.post("/optimize", response_model=OptimizeResponse)
def run_optimization(payload: OptimizeRequest):
    demand_df = pd.DataFrame([item.model_dump() for item in payload.demand])
    result = optimize_dispatch(demand_df, payload.config)
    if result.status != "Optimal":
        raise HTTPException(status_code=422, detail=f"Otimização inviável: {result.status}")
    kpis = calculate_kpis(result, payload.config)
    return OptimizeResponse(result=result, kpis=kpis)