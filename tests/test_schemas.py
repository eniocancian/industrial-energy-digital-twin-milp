import pytest
from pydantic import ValidationError

from src.schemas import BoilerSpec, PlantConfig


def test_default_plant_config_is_valid():
    cfg = PlantConfig()
    assert cfg.gas_boiler.max_load_mwt > cfg.gas_boiler.min_load_mwt
    assert cfg.biomass_boiler.max_load_mwt > cfg.biomass_boiler.min_load_mwt
    assert cfg.cogen_turbine.max_power_mwe == 6.0


def test_boiler_min_load_greater_than_max_raises_error():
    with pytest.raises(ValidationError):
        BoilerSpec(
            name="Caldeira Inválida",
            min_load_mwt=30.0,
            max_load_mwt=20.0,
            efficiency=0.85,
            fuel_cost_per_mwh=200.0,
            emission_factor_tco2_per_mwh=0.2,
            ramp_rate_mwt_per_h=10.0,
        )


def test_boiler_invalid_efficiency_raises_error():
    with pytest.raises(ValidationError):
        BoilerSpec(
            name="Caldeira Eficiência > 1",
            min_load_mwt=5.0,
            max_load_mwt=20.0,
            efficiency=1.2,
            fuel_cost_per_mwh=200.0,
            emission_factor_tco2_per_mwh=0.2,
            ramp_rate_mwt_per_h=10.0,
        )