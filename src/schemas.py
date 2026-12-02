from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, model_validator


class BoilerSpec(BaseModel):
    name: str
    min_load_mwt: float = Field(..., ge=0.0)
    max_load_mwt: float = Field(..., gt=0.0)
    efficiency: float = Field(..., gt=0.0, le=1.0)
    fuel_cost_per_mwh: float = Field(..., ge=0.0)
    emission_factor_tco2_per_mwh: float = Field(..., ge=0.0)
    ramp_rate_mwt_per_h: float = Field(..., gt=0.0)

    @model_validator(mode="after")
    def check_loads(self) -> "BoilerSpec":
        if self.min_load_mwt >= self.max_load_mwt:
            raise ValueError("min_load_mwt deve ser menor que max_load_mwt.")
        return self


class CogenTurbineSpec(BaseModel):
    max_power_mwe: float = Field(default=6.0, gt=0.0)
    power_to_heat_ratio: float = Field(default=0.22, gt=0.0, le=1.0)


class GridSpec(BaseModel):
    max_import_mwe: float = Field(default=15.0, gt=0.0)
    off_peak_tariff_brl_mwh: float = Field(default=320.0, ge=0.0)
    peak_tariff_brl_mwh: float = Field(default=780.0, ge=0.0)
    peak_hours: List[int] = Field(default=[18, 19, 20])
    emission_factor_tco2_per_mwh: float = Field(default=0.085, ge=0.0)


class BatterySpec(BaseModel):
    enabled: bool = Field(default=True)
    capacity_mwh: float = Field(default=4.0, gt=0.0)
    max_power_mwe: float = Field(default=2.0, gt=0.0)
    min_soc_mwh: float = Field(default=0.4, ge=0.0)
    initial_soc_mwh: float = Field(default=1.0, ge=0.0)
    charge_efficiency: float = Field(default=0.95, gt=0.0, le=1.0)
    discharge_efficiency: float = Field(default=0.95, gt=0.0, le=1.0)
    degradation_cost_brl_mwh: float = Field(default=10.0, ge=0.0)


class PlantConfig(BaseModel):
    gas_boiler: BoilerSpec = Field(
        default_factory=lambda: BoilerSpec(
            name="Caldeira Gás Natural",
            min_load_mwt=4.0,
            max_load_mwt=30.0,
            efficiency=0.88,
            fuel_cost_per_mwh=210.0,
            emission_factor_tco2_per_mwh=0.202,
            ramp_rate_mwt_per_h=12.0,
        )
    )
    biomass_boiler: BoilerSpec = Field(
        default_factory=lambda: BoilerSpec(
            name="Caldeira Biomassa",
            min_load_mwt=5.0,
            max_load_mwt=22.0,
            efficiency=0.78,
            fuel_cost_per_mwh=185.0,
            emission_factor_tco2_per_mwh=0.015,
            ramp_rate_mwt_per_h=6.0,
        )
    )
    cogen_turbine: CogenTurbineSpec = Field(default_factory=CogenTurbineSpec)
    grid: GridSpec = Field(default_factory=GridSpec)
    bess: BatterySpec = Field(default_factory=BatterySpec)
    carbon_tax_brl_per_tco2: float = Field(default=0.0, ge=0.0)
    max_daily_emissions_tco2: Optional[float] = Field(default=None, ge=0.0)
    max_daily_biomass_mwt: Optional[float] = Field(default=None, ge=0.0)
    uncertainty_margin_pct: float = Field(default=0.0, ge=0.0, le=30.0)


class DispatchResult(BaseModel):
    status: str
    total_cost_brl: float
    total_emissions_tco2: float
    hourly_schedule: List[Dict[str, Any]]