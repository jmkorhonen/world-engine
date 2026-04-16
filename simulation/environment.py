"""
World Engine — Environment Simulation Layer

Advances the environment state each seasonal tick.

Core equations:

    Potential NPP:
        NPP_pot = f(solar_irradiance, temperature, precipitation, biome)
        
        Following the Miami model (Lieth 1975) simplified:
        NPP_pot = NPP_max × min(f_temp(T), f_precip(P)) × solar_factor
        
        where:
            f_temp(T)    = 1 / (1 + exp(1.315 - 0.119 × T))    [logistic]
            f_precip(P)  = 1 - exp(-0.000664 × P)                [exponential saturation]
            solar_factor = solar_irradiance                       [linear]
            NPP_max      = biome-specific maximum (tonnes dry biomass / ha / year)

    Actual NPP:
        NPP_act = NPP_pot × soil_modifier × vegetation_modifier × water_modifier
        
        where each modifier = stock^elasticity (elasticity ~0.3–0.5)

    Ecosystem stock dynamics (per year, applied as 1/4 per season):
        dS/dt = regeneration(S) - degradation(HANPP_ratio, S)
        
        Regeneration follows logistic growth:
            regen(S) = r × S × (1 - S)     [r = intrinsic rate]
        
        Degradation is nonlinear in HANPP ratio:
            degrad(h, S) = d × h^2 × S     [quadratic in appropriation]
        
        This produces:
            - Low HANPP: regen > degrad, stocks recover
            - Moderate HANPP: equilibrium
            - High HANPP: degrad > regen, stocks decline
            - Very high HANPP + low S: accelerating collapse

    Resilience:
        R = mean(soil, forest, water) × (1 - HANPP_ratio)
        When R < R_crit (~0.2), regime shift risk activates.

    Regime shift:
        If R < R_crit, each season there is a probability:
            P(shift) = (R_crit - R) / R_crit × severity_factor
        A shift rapidly degrades one or more stocks and changes biome type.

References:
    - Lieth (1975): Miami model for NPP estimation
    - Haberl et al. (2007): HANPP framework
    - Scheffer et al. (2001): regime shifts in ecosystems
    - Smil (2017): Energy and Civilization (energy budget estimates)
"""

from __future__ import annotations

import math
import numpy as np
from typing import Optional

from world_engine.enums import Season, BiomeType
from world_engine.models.environment import EnvironmentState, ClimateParams
from world_engine.models.world import WorldState, Event


# =============================================================================
# Parameters — imported from calibration module
# =============================================================================

from world_engine.calibration import (
    BIOME_NPP_MAX, REGEN_RATES, DEGRAD_RATES, RESILIENCE_CRITICAL,
    NPP_PER_FOOD_TONNE, NPP_PER_TIMBER_TONNE,
)

# NPP response elasticities to ecosystem stocks
NPP_STOCK_ELASTICITY = {
    "soil": 0.4,
    "forest": 0.3,
    "water": 0.3,
}

# Seasonal NPP distribution (fraction of annual NPP per season)
# ASSUMPTION: Temperate pattern. Tropical regions are more even.
SEASONAL_NPP_FRACTION = {
    BiomeType.TROPICAL_FOREST: [0.25, 0.25, 0.25, 0.25],
    BiomeType.TEMPERATE_FOREST: [0.20, 0.40, 0.25, 0.15],
    BiomeType.BOREAL_FOREST: [0.10, 0.50, 0.30, 0.10],
    BiomeType.GRASSLAND: [0.20, 0.40, 0.25, 0.15],
    BiomeType.SAVANNA: [0.15, 0.35, 0.30, 0.20],
    BiomeType.SHRUBLAND: [0.20, 0.35, 0.25, 0.20],
    BiomeType.WETLAND: [0.20, 0.35, 0.25, 0.20],
    BiomeType.DESERT: [0.25, 0.25, 0.25, 0.25],
    BiomeType.TUNDRA: [0.05, 0.55, 0.30, 0.10],
    BiomeType.ALPINE: [0.10, 0.50, 0.30, 0.10],
}


# =============================================================================
# Core NPP calculation
# =============================================================================

def compute_temperature_factor(temp_c: float) -> float:
    """Miami model temperature response (Lieth 1975).
    
    Logistic curve: near-zero below ~0°C, saturates above ~30°C.
    
    Args:
        temp_c: Mean temperature in degrees Celsius.
    Returns:
        Factor in [0, 1].
    """
    return 1.0 / (1.0 + math.exp(1.315 - 0.119 * temp_c))


def compute_precipitation_factor(precip_mm: float) -> float:
    """Miami model precipitation response (Lieth 1975).
    
    Exponential saturation: near-zero at 0 mm, approaches 1.0
    above ~2000 mm.
    
    Args:
        precip_mm: Precipitation in mm (annual or scaled seasonal).
    Returns:
        Factor in [0, 1].
    """
    return 1.0 - math.exp(-0.000664 * precip_mm)


def compute_potential_npp(
    climate: ClimateParams,
    biome: BiomeType,
    season: Season,
    area_hectares: float,
    rng: np.random.Generator,
) -> float:
    """Compute potential NPP for a region in a given season.
    
    Args:
        climate: Region's climate parameters.
        biome: Current biome type.
        season: Current season.
        area_hectares: Total region area.
        rng: Random number generator for weather variability.
    
    Returns:
        Potential NPP in tonnes dry biomass for this season.
    """
    npp_max = BIOME_NPP_MAX.get(biome, 5.0)

    # Seasonal temperature and precipitation
    temp = climate.temp_by_season[season.value]
    precip = climate.precip_by_season[season.value]

    # Add weather variability
    temp += rng.normal(0, climate.variability * 3)  # ~±0.3°C at default
    precip *= max(0.1, 1.0 + rng.normal(0, climate.variability))

    # Miami model factors
    f_temp = compute_temperature_factor(temp)
    f_precip = compute_precipitation_factor(precip * 4)  # Annualise for the formula
    f_solar = climate.solar_irradiance

    # Annual potential, then seasonal fraction
    annual_potential = npp_max * min(f_temp, f_precip) * f_solar
    seasonal_fraction = SEASONAL_NPP_FRACTION.get(
        biome, [0.25, 0.25, 0.25, 0.25]
    )[season.value]

    return annual_potential * seasonal_fraction * area_hectares


def compute_actual_npp(
    potential_npp: float,
    soil_fertility: float,
    forest_cover: float,
    water_availability: float,
) -> float:
    """Compute actual NPP from potential and ecosystem health.
    
    Actual = Potential × soil^e_soil × forest^e_forest × water^e_water
    
    This means degraded ecosystems produce less even if climate
    hasn't changed — the key HANPP feedback mechanism.
    """
    soil_mod = max(0.01, soil_fertility) ** NPP_STOCK_ELASTICITY["soil"]
    forest_mod = max(0.01, forest_cover) ** NPP_STOCK_ELASTICITY["forest"]
    water_mod = max(0.01, water_availability) ** NPP_STOCK_ELASTICITY["water"]

    return potential_npp * soil_mod * forest_mod * water_mod


# =============================================================================
# Ecosystem stock dynamics
# =============================================================================

def update_ecosystem_stock(
    stock: float,
    hanpp_ratio: float,
    regen_rate: float,
    degrad_rate: float,
    dt: float = 0.25,  # One season = 1/4 year
) -> float:
    """Update a single ecosystem stock for one season.
    
    dS/dt = regen_rate × S × (1 - S) - degrad_rate × h² × S
    
    where S is the stock (0–1) and h is the HANPP ratio.
    
    Uses simple Euler integration (adequate for the slow dynamics).
    
    Args:
        stock: Current stock level (0–1).
        hanpp_ratio: HANPP / Actual NPP (0–1+).
        regen_rate: Intrinsic regeneration rate (per year).
        degrad_rate: Degradation sensitivity (per year).
        dt: Time step in years (0.25 for seasonal).
    
    Returns:
        Updated stock level, clamped to [0, 1].
    """
    h = max(0.0, hanpp_ratio)
    regeneration = regen_rate * stock * (1.0 - stock)
    degradation = degrad_rate * (h ** 2) * stock

    new_stock = stock + (regeneration - degradation) * dt
    return max(0.02, min(1.0, new_stock))  # Floor at 0.02: ecosystems never fully die


def compute_resilience(
    soil: float,
    forest: float,
    water: float,
    hanpp_ratio: float,
) -> float:
    """Compute ecosystem resilience.
    
    R = mean(stocks) × (1 - HANPP_ratio)
    
    Low resilience = close to regime shift threshold.
    """
    mean_stock = (soil + forest + water) / 3.0
    return mean_stock * max(0.0, 1.0 - hanpp_ratio)


def check_regime_shift(
    resilience: float,
    rng: np.random.Generator,
    critical_threshold: float = RESILIENCE_CRITICAL,
) -> Optional[str]:
    """Check whether a regime shift occurs this season.
    
    Below the critical resilience threshold, there is a probability
    of regime shift proportional to how far below the threshold.
    
    Returns:
        Type of regime shift ("desertification", "fishery_collapse",
        "erosion_cascade") or None.
    """
    if resilience >= critical_threshold:
        return None

    # Probability increases as resilience drops below threshold
    p_shift = (critical_threshold - resilience) / critical_threshold * 0.1
    # Cap at 10% per season — regime shifts are still uncommon events
    p_shift = min(0.1, p_shift)

    if rng.random() < p_shift:
        # Choose shift type based on which stock is lowest
        # (simplified; a fuller model would condition on specific stocks)
        return rng.choice([
            "desertification", "erosion_cascade", "ecosystem_degradation"
        ])

    return None


def apply_regime_shift(
    env: EnvironmentState,
    shift_type: str,
) -> str:
    """Apply a regime shift to the environment state.
    
    Regime shifts rapidly degrade stocks and may change biome type.
    Recovery is very slow (decades to centuries).
    
    Returns:
        Description of the shift for event logging.
    """
    if shift_type == "desertification":
        env.soil_fertility *= 0.5
        env.forest_cover *= 0.4
        env.water_availability *= 0.6
        env.ecosystem_resilience = 0.1
        if env.biome in (BiomeType.GRASSLAND, BiomeType.SAVANNA,
                         BiomeType.SHRUBLAND):
            env.biome = BiomeType.DESERT
        return "Severe desertification: soil and vegetation declining rapidly"

    elif shift_type == "erosion_cascade":
        env.soil_fertility *= 0.6
        env.water_availability *= 0.7
        env.ecosystem_resilience = 0.12
        return "Erosion cascade: topsoil loss accelerating"

    else:  # generic ecosystem_degradation
        env.soil_fertility *= 0.7
        env.forest_cover *= 0.6
        env.ecosystem_resilience = 0.15
        return "Ecosystem degradation: productivity declining"


# =============================================================================
# Water system coupling
# =============================================================================

def apply_upstream_effects(
    env: EnvironmentState,
    upstream_envs: list[EnvironmentState],
):
    """Apply upstream environmental effects to this region.
    
    Upstream deforestation → downstream flooding/siltation risk
    Upstream irrigation → downstream water reduction
    
    This is a simplified coupling; a hydrological model would be
    more accurate but much more complex.
    """
    if not upstream_envs:
        return

    # Average upstream forest cover affects downstream water quality
    avg_upstream_forest = np.mean([e.forest_cover for e in upstream_envs])

    # Low upstream forest cover → downstream water problems
    # ASSUMPTION: Linear coupling, moderate strength.
    # If upstream forest is at 50%, no effect. Below that, water
    # availability in this region is reduced.
    if avg_upstream_forest < 0.5:
        reduction = (0.5 - avg_upstream_forest) * 0.2  # Max 10% reduction
        env.water_availability = max(
            0.1, env.water_availability - reduction * 0.25  # Per season
        )

    # Upstream water use reduces downstream availability
    avg_upstream_hanpp = np.mean([e.hanpp_ratio for e in upstream_envs])
    if avg_upstream_hanpp > 0.5:
        reduction = (avg_upstream_hanpp - 0.5) * 0.15
        env.water_availability = max(
            0.1, env.water_availability - reduction * 0.25
        )


# =============================================================================
# Hydropower calculation
# =============================================================================

def compute_hydropower_potential(env: EnvironmentState) -> float:
    """Compute hydropower potential from terrain and hydrology.
    
    Simplified: proportional to elevation × river flow × water availability.
    
    Returns:
        Hydropower potential in GJ/season (rough equivalent).
        
    ASSUMPTION: Scaling factor calibrated so that a large river
    with significant elevation drop produces ~1000 GJ/season,
    roughly equivalent to powering several water mills.
    """
    if env.river_flow_index <= 0:
        return 0.0

    # Scale: elevation gradient × flow × water availability
    raw = (env.elevation_mean / 500.0) * env.river_flow_index * env.water_availability
    # Convert to GJ/season (rough scaling)
    return raw * 500.0  # ASSUMPTION: Needs calibration


# =============================================================================
# Main environment tick
# =============================================================================

def tick_environment(
    world: WorldState,
    rng: np.random.Generator,
) -> list[Event]:
    """Advance environment layer for all regions by one season.
    
    Args:
        world: Current world state (mutated in place).
        rng: Random number generator.
    
    Returns:
        List of environment-related events.
    """
    events = []
    season = world.season

    for region_id, region in world.regions.items():
        env = region.environment

        # --- 1. Compute potential NPP ---
        env.potential_npp = compute_potential_npp(
            env.climate, env.biome, season, env.area_hectares, rng
        )

        # --- 2. Compute actual NPP ---
        env.actual_npp = compute_actual_npp(
            env.potential_npp,
            env.soil_fertility,
            env.forest_cover,
            env.water_availability,
        )

        # --- 3. Update HANPP ratio ---
        # HANPP was set by the economy layer in the previous tick.
        # On first tick, it's 0. Ratio is the sustainability indicator.
        if env.actual_npp > 0:
            env.hanpp_ratio = env.hanpp / env.actual_npp
        else:
            env.hanpp_ratio = 0.0

        # --- 4. Update ecosystem stocks ---
        env.soil_fertility = update_ecosystem_stock(
            env.soil_fertility, env.hanpp_ratio,
            REGEN_RATES["soil"], DEGRAD_RATES["soil"]
        )
        env.forest_cover = update_ecosystem_stock(
            env.forest_cover, env.hanpp_ratio,
            REGEN_RATES["forest"], DEGRAD_RATES["forest"]
        )
        env.water_availability = update_ecosystem_stock(
            env.water_availability, env.hanpp_ratio,
            REGEN_RATES["water"], DEGRAD_RATES["water"]
        )
        if env.is_coastal and env.marine_ecosystem_health > 0:
            # Marine degradation driven by fishing pressure (simplified:
            # use HANPP ratio as proxy for now)
            env.marine_ecosystem_health = update_ecosystem_stock(
                env.marine_ecosystem_health, env.hanpp_ratio * 0.5,
                REGEN_RATES["marine"], DEGRAD_RATES["marine"]
            )

        # --- 5. Upstream/downstream coupling ---
        upstream_envs = [
            world.regions[uid].environment
            for uid in env.upstream_region_ids
            if uid in world.regions
        ]
        apply_upstream_effects(env, upstream_envs)

        # --- 6. Update resilience ---
        env.ecosystem_resilience = compute_resilience(
            env.soil_fertility, env.forest_cover,
            env.water_availability, env.hanpp_ratio,
        )

        # --- 7. Check for regime shift ---
        shift = check_regime_shift(env.ecosystem_resilience, rng)
        if shift:
            description = apply_regime_shift(env, shift)
            events.append(Event(
                year=world.year, season=season,
                category="environment",
                severity="catastrophe",
                region_id=region_id,
                summary=f"Regime shift in {region.name}: {shift}",
                detail=description,
                tags=["regime_shift", shift],
                data={"resilience": env.ecosystem_resilience},
            ))

        # --- 8. Hydropower ---
        env.hydropower_potential = compute_hydropower_potential(env)

        # --- 9. Stress warning events ---
        if env.hanpp_ratio > 0.7 and env.ecosystem_resilience < 0.4:
            events.append(Event(
                year=world.year, season=season,
                category="environment",
                severity="warning",
                region_id=region_id,
                summary=f"Environmental stress in {region.name}: "
                        f"HANPP ratio {env.hanpp_ratio:.0%}, "
                        f"resilience {env.ecosystem_resilience:.2f}",
                tags=["environmental_stress"],
            ))

    return events
