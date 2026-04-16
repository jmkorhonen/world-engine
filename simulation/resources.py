"""
World Engine — Resource Simulation Layer

Advances non-renewable resource dynamics each year:

    Metals:
        Each metal pool loses a fraction per use cycle.
        Loss is applied annually as: stock *= (1 - L)^(1/τ)
        where L = per-cycle loss, τ = cycle length in years.
        
        Iron and aluminum have geological backstops — when stock
        falls below a threshold, low-grade extraction kicks in
        at higher energy cost.
        
        Metal availability feeds back into the economy:
        - Low iron → reduced manufacturing output
        - Low copper → reduced trade efficiency (no telegraph/cable)
        - Low alloying metals → reduced military equipment quality

    Phosphorus:
        P_soil += (P_collected + P_weathering - P_leakage - P_crop_uptake) / 4
        
        P_crop_uptake = agricultural_output × P_per_tonne_crop
        P_collected = P_crop_uptake × collection_efficiency
        P_leakage = P_soil × leakage_rate / 4
        P_weathering = hectares × weathering_rate / 4 / 1000
        
        Phosphorus adequacy modifies agricultural productivity.

Source: [CAL3] Resources and Bioengineering at 10,000 CE
"""

from __future__ import annotations

import numpy as np

from world_engine.enums import Season, Industry
from world_engine.models.world import WorldState, Event
from world_engine.models.region import Region
from world_engine.models.resources import (
    MetalType, METAL_LOSS_PER_CYCLE, METAL_CYCLE_YEARS,
    METAL_HAS_BACKSTOP, METAL_BACKSTOP_ENERGY_MULT,
)


# =============================================================================
# Parameters
# =============================================================================

# Phosphorus per tonne of crop output (tonnes P / tonne food)
# Crops contain ~0.3–0.5% P by dry weight; grain ~0.35%
P_PER_TONNE_CROP = 0.004  # 4 kg P per tonne grain

# Threshold below which metal scarcity bites
# When availability < 1.0, manufacturing/military are constrained
METAL_SCARCITY_THRESHOLD = {
    MetalType.IRON: 500.0,       # Below 500t regional stock → scarcity
    MetalType.COPPER: 50.0,
    MetalType.PRECIOUS: 0.5,
    MetalType.ALLOYING: 30.0,
}

# Backstop extraction rate (tonnes/year per unit of mining output)
BACKSTOP_EXTRACTION_RATE = 0.02  # Slow: 2% of mining capacity goes to new ore

# Urban mining extraction rate (fraction of remaining per year)
URBAN_MINING_RATE = 0.05  # 5% of remaining ruins excavated per year


# =============================================================================
# Metal dynamics
# =============================================================================

def update_metals(region: Region, rng: np.random.Generator) -> list[Event]:
    """Apply dissipative losses and backstop extraction to metal pools."""
    events = []
    res = region.resources
    econ = region.economy

    for metal in MetalType:
        mv = metal.value
        stock = res.metal_stocks.get(mv, 0)

        # Annual dissipative loss: stock *= (1 - L)^(1/τ)
        loss_per_cycle = METAL_LOSS_PER_CYCLE[metal]
        cycle_years = METAL_CYCLE_YEARS[metal]
        annual_loss_rate = 1.0 - (1.0 - loss_per_cycle) ** (1.0 / cycle_years)

        # Apply loss (proportional to economic activity using that metal)
        # More manufacturing = more metal cycling = more dissipation
        manuf_output = econ.industries[Industry.MANUFACTURING.value].output
        activity_factor = min(2.0, 0.5 + manuf_output / 50.0)
        loss = stock * annual_loss_rate * activity_factor

        stock -= loss

        # Backstop extraction for iron (low-grade ore from soil/laterite)
        if METAL_HAS_BACKSTOP[metal] and stock < METAL_SCARCITY_THRESHOLD[metal] * 2:
            mining_output = econ.industries[Industry.MINING.value].output
            extraction = mining_output * BACKSTOP_EXTRACTION_RATE
            # Energy penalty: backstop costs more energy
            energy_cost = extraction * METAL_BACKSTOP_ENERGY_MULT[metal]
            res.backstop_extraction[mv] = extraction
            stock += extraction

        # Urban mining (declining windfall)
        if res.urban_mining_remaining > 0:
            mined = res.urban_mining_remaining * URBAN_MINING_RATE
            # Urban mining yields mixed metals — distribute proportionally
            if metal == MetalType.IRON:
                stock += mined * 0.70  # 70% of ruins is iron/steel
            elif metal == MetalType.COPPER:
                stock += mined * 0.15
            elif metal == MetalType.ALLOYING:
                stock += mined * 0.10
            elif metal == MetalType.PRECIOUS:
                stock += mined * 0.002

        stock = max(0.0, stock)
        res.metal_stocks[mv] = stock

        # Compute availability index (1.0 = abundant, approaches 0 at scarcity)
        threshold = METAL_SCARCITY_THRESHOLD[metal]
        if threshold > 0:
            availability = min(1.0, stock / threshold)
        else:
            availability = 1.0
        res.metal_availability[mv] = availability

        # Scarcity events
        if availability < 0.3:
            events.append(Event(
                year=0, season=Season.SPRING,
                category="economy", severity="warning",
                region_id=region.id,
                summary=f"{metal.name} scarcity in {region.name}: "
                        f"{stock:.0f}t ({availability:.0%} availability)",
                tags=["resource_scarcity", metal.name.lower()],
                data={"metal": metal.name, "stock": stock,
                      "availability": availability},
            ))

    # Deplete urban mining stock (once per year, not per metal)
    if res.urban_mining_remaining > 0:
        res.urban_mining_remaining *= (1.0 - URBAN_MINING_RATE)
        if res.urban_mining_remaining < 1.0:
            res.urban_mining_remaining = 0.0

    return events


# =============================================================================
# Phosphorus cycling
# =============================================================================

def update_phosphorus(region: Region) -> list[Event]:
    """Update the phosphorus cycle for one season (1/4 year)."""
    events = []
    res = region.resources
    econ = region.economy
    pop = region.population

    # Crop uptake: agricultural output extracts P from soil
    ag_output = econ.industries[Industry.AGRICULTURE.value].output
    p_crop_uptake = ag_output * P_PER_TONNE_CROP  # tonnes P per season

    # Collection: fraction of consumed P returned to soil
    # Includes human waste, animal manure, crop residues
    p_collected = p_crop_uptake * res.phosphorus_collection_efficiency

    # Leakage: soil P lost to waterways (erosion, runoff)
    p_leakage = res.soil_phosphorus * res.phosphorus_leakage_rate / 4.0

    # Natural weathering input (very slow)
    hectares = region.environment.land_agriculture
    p_weathering = hectares * res.phosphorus_weathering_rate / 4.0 / 1000.0

    # Net change
    p_net = p_collected + p_weathering - p_leakage - p_crop_uptake
    res.soil_phosphorus += p_net
    res.soil_phosphorus = max(0.0, res.soil_phosphorus)

    # Phosphorus adequacy: ratio of actual to needed soil P
    # At 20 kg P/ha in healthy soil and current hectares
    needed_p = hectares * 20.0 / 1000.0  # tonnes
    if needed_p > 0:
        res.phosphorus_adequacy = min(1.5, res.soil_phosphorus / needed_p)
    else:
        res.phosphorus_adequacy = 1.0

    # Warning if P is depleting
    if res.phosphorus_adequacy < 0.5:
        events.append(Event(
            year=0, season=Season.SPRING,
            category="environment", severity="warning",
            region_id=region.id,
            summary=f"Phosphorus depletion in {region.name}: "
                    f"soil P at {res.phosphorus_adequacy:.0%} of target",
            tags=["phosphorus_depletion"],
            data={"soil_p": res.soil_phosphorus,
                  "adequacy": res.phosphorus_adequacy},
        ))

    return events


# =============================================================================
# Feed resource constraints into economy
# =============================================================================

def apply_resource_constraints(region: Region):
    """Modify economic output based on resource availability.
    
    Iron scarcity → manufacturing, construction, military constrained
    Copper scarcity → reduced trade efficiency
    Alloying scarcity → reduced military equipment quality
    Phosphorus → agricultural productivity modifier
    """
    res = region.resources
    econ = region.economy

    # Iron constrains manufacturing, construction, military
    iron_avail = res.metal_availability.get(MetalType.IRON.value, 1.0)
    if iron_avail < 1.0:
        penalty = 0.5 + 0.5 * iron_avail  # At 0% iron → 50% output
        econ.industries[Industry.MANUFACTURING.value].output *= penalty
        econ.industries[Industry.CONSTRUCTION.value].output *= penalty
        econ.industries[Industry.MILITARY.value].output *= penalty

    # Copper constrains manufacturing (precision instruments, wiring)
    copper_avail = res.metal_availability.get(MetalType.COPPER.value, 1.0)
    if copper_avail < 1.0:
        penalty = 0.7 + 0.3 * copper_avail
        econ.industries[Industry.MANUFACTURING.value].output *= penalty

    # Alloying metals affect military equipment quality
    alloy_avail = res.metal_availability.get(MetalType.ALLOYING.value, 1.0)
    # (This feeds into military sync via equipment condition — leave for now)

    # Phosphorus constrains agriculture
    p_adequacy = res.phosphorus_adequacy
    if p_adequacy < 1.0:
        # Below target: agricultural output scales with sqrt(adequacy)
        # At 25% P → 50% ag output; at 0% → near-zero
        ag_penalty = max(0.1, p_adequacy ** 0.5)
        econ.industries[Industry.AGRICULTURE.value].output *= ag_penalty


# =============================================================================
# Main tick
# =============================================================================

def tick_resources(world: WorldState, rng: np.random.Generator) -> list[Event]:
    """Advance resource dynamics. Metals updated annually, P each season."""
    events = []

    for rid, region in world.regions.items():
        # Phosphorus: every season
        p_events = update_phosphorus(region)
        for e in p_events:
            e.year = world.year
            e.season = world.season
        # Only emit P warnings annually (winter) to avoid spam
        if world.season == Season.WINTER:
            events.extend(p_events)

        # Metals: annually (winter tick)
        if world.season == Season.WINTER:
            m_events = update_metals(region, rng)
            for e in m_events:
                e.year = world.year
                e.season = world.season
            events.extend(m_events)

        # Apply constraints to economy (every season)
        apply_resource_constraints(region)

    return events
