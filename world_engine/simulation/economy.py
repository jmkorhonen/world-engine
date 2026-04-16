"""
World Engine — Economy Simulation Layer (v0.4: Multi-Resource Trade)

Major addition: trade now covers 6 commodity categories, not just food.
Each commodity has production, consumption, surplus/deficit, and
gravity-model trade flows. Import dependency constrains production
when critical inputs can't be sourced.

Commodity categories:
    FOOD         — Agriculture + fisheries → population consumption
    TIMBER       — Forestry → fuel, construction, shipbuilding
    METALS       — Mining → tools, weapons, machinery
    MANUFACTURES — Manufacturing → tools, goods, military equipment
    CHEMICALS    — Energy/refining → fuels, dyes, medicines, explosives
    LUXURIES     — Specialty cultivars, rare metals, fine crafts

Trade dynamics:
    - Gravity model per commodity: surplus × deficit / friction^β
    - Transport cost varies by commodity (metals heavy, luxuries light)
    - Trade value varies (manufactures worth more per tonne than food)
    - Import dependency: if a region needs metals but can't source them,
      its manufacturing output is constrained
    - Trade income = Σ(exports × value) - Σ(imports × value)
"""

from __future__ import annotations

import numpy as np

from world_engine.enums import (
    Season, Industry, EnergySource, Commodity, NUM_INDUSTRIES,
    NUM_COMMODITIES, COMMODITY_VALUE, COMMODITY_TRANSPORT_COST,
)
from world_engine.models.world import WorldState, Event
from world_engine.models.region import Region
from world_engine.calibration import (
    HUMAN_POWER_GJ_SEASON, ANIMAL_POWER_GJ_SEASON, BIOMASS_GJ_PER_TONNE,
    FOOD_PER_CAPITA_SEASON, FOOD_SPOILAGE_RATE, FUEL_PER_CAPITA_SEASON,
    GENERAL_SPOILAGE_RATE,
    AGRI_BASE_OUTPUT, FORESTRY_BASE_OUTPUT, FISH_BASE_OUTPUT,
    MINING_BASE_OUTPUT, GENERIC_BASE_OUTPUT,
    NPP_PER_FOOD_TONNE, NPP_PER_TIMBER_TONNE,
    TRADE_GRAVITY_CONSTANT, TRADE_DISTANCE_EXPONENT,
    CAPITAL_DEPRECIATION_RATE_SEASON,
)

# Industry → Commodity mapping: which commodity each industry produces
INDUSTRY_COMMODITY = {
    Industry.AGRICULTURE: Commodity.FOOD,
    Industry.FORESTRY:    Commodity.TIMBER,
    Industry.FISHERIES:   Commodity.FOOD,
    Industry.MINING:      Commodity.METALS,
    Industry.ENERGY:      Commodity.CHEMICALS,
    Industry.MANUFACTURING: Commodity.MANUFACTURES,
    Industry.CONSTRUCTION: None,  # Consumed locally (capital formation)
    Industry.SERVICES:     None,  # Non-tradeable
    Industry.MILITARY:     None,  # Non-tradeable
}

# Commodity consumption requirements per industry (input needs).
# Maps: consuming_industry → {required_commodity: fraction_of_output_needed}
# E.g., Manufacturing needs 0.15 of its output-equivalent in METALS
# and 0.10 in TIMBER.
# ASSUMPTION: These are rough estimates of material input requirements.
INDUSTRY_INPUT_NEEDS = {
    Industry.MANUFACTURING: {Commodity.METALS: 0.15, Commodity.TIMBER: 0.10,
                             Commodity.CHEMICALS: 0.05},
    Industry.CONSTRUCTION:  {Commodity.TIMBER: 0.20, Commodity.METALS: 0.10,
                             Commodity.MANUFACTURES: 0.10},
    Industry.MILITARY:      {Commodity.MANUFACTURES: 0.20, Commodity.FOOD: 0.15,
                             Commodity.CHEMICALS: 0.05},
    Industry.ENERGY:        {Commodity.TIMBER: 0.25},
}


# =============================================================================
# Energy budget (unchanged)
# =============================================================================

def compute_energy_budget(region: Region, season: Season) -> dict[int, float]:
    """Compute available energy by source (GJ/season)."""
    env = region.environment
    pop = region.population
    econ = region.economy
    energy = {s.value: 0.0 for s in EnergySource}

    energy[EnergySource.HUMAN_LABOUR.value] = pop.labour_force * HUMAN_POWER_GJ_SEASON
    ag_workers = econ.industries[Industry.AGRICULTURE.value].employment
    energy[EnergySource.ANIMAL_LABOUR.value] = (ag_workers // 8) * ANIMAL_POWER_GJ_SEASON
    forestry_output = econ.industries[Industry.FORESTRY.value].output
    energy[EnergySource.BIOMASS_COMBUSTION.value] = forestry_output * 0.6 * BIOMASS_GJ_PER_TONNE
    energy[EnergySource.HYDROPOWER.value] = env.hydropower_potential
    energy_capital = econ.industries[Industry.ENERGY.value].capital_stock
    wind_infra = min(1.0, energy_capital / 500.0)
    energy[EnergySource.WIND.value] = env.climate.wind_strength * wind_infra * 100.0
    if region.technology.has_capability("solar_concentrators"):
        energy[EnergySource.SOLAR_THERMAL.value] = env.climate.solar_irradiance * 200.0
    return energy


# =============================================================================
# Employment sync (unchanged)
# =============================================================================

def sync_employment_to_population(region: Region):
    """Ensure employment matches available labour with variable participation."""
    pop = region.population
    econ = region.economy
    if pop.total_population <= 0:
        return

    avg_food = sum(c.food_adequacy for c in pop.cohorts) / max(1, len(pop.cohorts))
    if avg_food < 0.7:
        participation = 0.55 + (0.7 - avg_food) * 0.3
    elif avg_food > 1.1:
        participation = 0.48
    else:
        participation = 0.50
    participation = max(0.35, min(0.65, participation))
    labour_force = int(pop.total_population * participation)
    total_employed = sum(ind.employment for ind in econ.industries.values())

    if total_employed > labour_force:
        scale = labour_force / max(1, total_employed)
        for ind_state in econ.industries.values():
            ind_state.employment = max(1, int(ind_state.employment * scale))
    elif total_employed < labour_force * 0.8:
        surplus = labour_force - total_employed
        econ.industries[Industry.AGRICULTURE.value].employment += int(surplus * 0.7)
        econ.industries[Industry.FORESTRY.value].employment += int(surplus * 0.15)
        econ.industries[Industry.SERVICES.value].employment += int(surplus * 0.15)


# =============================================================================
# Production
# =============================================================================

def compute_production(region: Region, energy_budget: dict[int, float],
                       season: Season) -> list[Event]:
    """Compute production with environmental and import-dependency modifiers."""
    events = []
    econ = region.economy
    tech = region.technology
    env = region.environment

    industrial_energy = sum(energy_budget.values()) - (
        energy_budget.get(EnergySource.HUMAN_LABOUR.value, 0)
        + energy_budget.get(EnergySource.ANIMAL_LABOUR.value, 0)
    )

    ag_env_mod = (env.soil_fertility ** 0.5) * (env.water_availability ** 0.3)
    forest_env_mod = env.forest_cover ** 0.5
    fish_env_mod = env.marine_ecosystem_health ** 0.5 if env.is_coastal else 0.0

    for ind_val, ind_state in econ.industries.items():
        ind = Industry(ind_val)
        tp = tech.tech_profiles.get(ind_val)
        lam = tp.labour_productivity if tp else 1.0

        base = {Industry.AGRICULTURE: AGRI_BASE_OUTPUT,
                Industry.FORESTRY: FORESTRY_BASE_OUTPUT,
                Industry.FISHERIES: FISH_BASE_OUTPUT,
                Industry.MINING: MINING_BASE_OUTPUT}.get(ind, GENERIC_BASE_OUTPUT)

        labour_output = ind_state.employment * base * lam

        # Environmental modifiers
        if ind == Industry.AGRICULTURE:
            labour_output *= ag_env_mod
        elif ind == Industry.FORESTRY:
            labour_output *= forest_env_mod
        elif ind == Industry.FISHERIES:
            labour_output *= fish_env_mod

        # Capacity ceiling
        if ind == Industry.AGRICULTURE:
            cap_output = env.land_agriculture * 0.02 * lam * ag_env_mod
        elif ind == Industry.FORESTRY:
            cap_output = env.land_forest_managed * 0.015 * forest_env_mod
        elif ind == Industry.FISHERIES:
            cap_output = env.area_hectares * 0.001 * fish_env_mod if env.is_coastal else 0
        elif ind in (Industry.SERVICES, Industry.MILITARY):
            cap_output = float('inf')
        else:
            cap_output = ind_state.capital_stock * 0.5

        # Energy constraint for heavy industry
        if ind in (Industry.MANUFACTURING, Industry.MINING,
                   Industry.ENERGY, Industry.CONSTRUCTION):
            heavy_emp = sum(econ.industries[i.value].employment
                           for i in (Industry.MANUFACTURING, Industry.MINING,
                                     Industry.ENERGY, Industry.CONSTRUCTION))
            share = ind_state.employment / max(1, heavy_emp)
            energy_output = industrial_energy * share * 0.1
        else:
            energy_output = float('inf')

        # Import dependency constraint on manufacturing
        # If the region lacks metals/timber, manufacturing is limited
        if ind in INDUSTRY_INPUT_NEEDS:
            input_availability = 1.0
            for commodity, fraction in INDUSTRY_INPUT_NEEDS[ind].items():
                stock = econ.commodity_stocks.get(commodity.value, 0)
                needed = labour_output * fraction
                if needed > 0:
                    avail_ratio = min(1.0, stock / needed)
                    input_availability = min(input_availability, avail_ratio)
            labour_output *= max(0.3, input_availability)  # Floor at 30%

        output = max(0.0, min(labour_output, cap_output, energy_output))
        ind_state.output = output
        ind_state.capacity = cap_output
        ind_state.capacity_utilisation = output / cap_output if cap_output > 0 else 0

    # I-O intermediate demand
    io = econ.io_matrix
    outputs = np.array([econ.industries[i].output for i in range(NUM_INDUSTRIES)])
    intermediate = io @ outputs
    for ind_val in range(NUM_INDUSTRIES):
        gross = econ.industries[ind_val].output
        consumed = min(intermediate[ind_val], gross * 0.5)
        econ.industries[ind_val].output = max(0.0, gross - consumed)

    econ.total_output = sum(ind.output for ind in econ.industries.values())
    econ.total_energy_supply = sum(energy_budget.values())
    return events


# =============================================================================
# Commodity balance: map production to commodity space
# =============================================================================

def compute_commodity_balance(region: Region):
    """Map industry outputs to commodity categories and compute balances.

    Production: each industry's output maps to its commodity category.
    Consumption: household needs + industrial input requirements.
    Surplus = production + stock - consumption (negative = deficit).
    """
    econ = region.economy
    pop = region.population

    production = {c.value: 0.0 for c in Commodity}
    consumption = {c.value: 0.0 for c in Commodity}

    # --- Production ---
    for ind in Industry:
        commodity = INDUSTRY_COMMODITY.get(ind)
        if commodity is not None:
            production[commodity.value] += econ.industries[ind.value].output

    # Add luxury production from rare metal deposits being mined
    # ASSUMPTION: 5% of mining output is rare/luxury-grade
    production[Commodity.LUXURIES.value] += (
        econ.industries[Industry.MINING.value].output * 0.05
    )

    # --- Household consumption ---
    consumption[Commodity.FOOD.value] += (
        pop.total_population * FOOD_PER_CAPITA_SEASON
    )
    consumption[Commodity.TIMBER.value] += (
        pop.total_population * FUEL_PER_CAPITA_SEASON
    )

    # --- Industrial input consumption ---
    for ind, needs in INDUSTRY_INPUT_NEEDS.items():
        output = econ.industries[ind.value].output
        for commodity, fraction in needs.items():
            consumption[commodity.value] += output * fraction

    # --- Update stocks (with spoilage) ---
    for c in Commodity:
        cv = c.value
        # Spoilage
        spoilage_rate = FOOD_SPOILAGE_RATE if c == Commodity.FOOD else GENERAL_SPOILAGE_RATE
        econ.commodity_stocks[cv] = econ.commodity_stocks.get(cv, 0) * (1 - spoilage_rate)

        # Add production, subtract consumption
        econ.commodity_stocks[cv] += production[cv]
        econ.commodity_stocks[cv] -= consumption[cv]

    econ.commodity_production = production
    econ.commodity_consumption = consumption
    econ.commodity_surplus = {c.value: econ.commodity_stocks.get(c.value, 0)
                              for c in Commodity}

    # Keep food accounting in sync with existing fields
    econ.food_stock = econ.commodity_stocks.get(Commodity.FOOD.value, 0)
    econ.food_demand = consumption[Commodity.FOOD.value]
    econ.food_surplus = econ.food_stock
    econ.timber_stock = econ.commodity_stocks.get(Commodity.TIMBER.value, 0)

    # Granary reserves
    if econ.food_demand > 0:
        econ.granary_reserves = max(0, econ.food_stock / econ.food_demand)
    else:
        econ.granary_reserves = 0


def update_food_adequacy(region: Region) -> list[Event]:
    """Update cohort food adequacy from commodity balance."""
    events = []
    econ = region.economy
    pop = region.population

    if econ.food_stock < 0:
        food_demand = pop.total_population * FOOD_PER_CAPITA_SEASON
        adequacy = max(0.0, (food_demand + econ.food_stock) / max(1, food_demand))
        for c in pop.cohorts:
            c.food_adequacy = adequacy
        econ.food_stock = max(-food_demand, econ.food_stock)
        econ.commodity_stocks[Commodity.FOOD.value] = econ.food_stock

        events.append(Event(
            year=0, season=Season.SPRING, category="economy", severity="crisis",
            region_id=region.id,
            summary=f"Food shortage in {region.name}: adequacy {adequacy:.0%}",
            tags=["famine"],
            data={"adequacy": adequacy},
        ))
    else:
        for c in pop.cohorts:
            c.food_adequacy = 1.0

    return events


# =============================================================================
# Multi-resource trade (gravity model)
# =============================================================================

def compute_trade_flows(world: WorldState, season: Season) -> list[Event]:
    """Gravity-model trade across all commodity categories.

    For each commodity on each edge:
        flow = G × surplus_source × deficit_dest / (friction × transport_cost)^β
    
    Commodities with higher value are traded more readily (lower
    effective friction). Heavier commodities cost more to transport.
    """
    events = []

    # Reset all trade tracking
    for region in world.regions.values():
        region.economy.commodity_imports = {c.value: 0.0 for c in Commodity}
        region.economy.commodity_exports = {c.value: 0.0 for c in Commodity}
        region.economy.trade_income = 0.0

    for conn in world.connections.values():
        r_a = world.regions.get(conn.region_a_id)
        r_b = world.regions.get(conn.region_b_id)
        if not r_a or not r_b:
            continue

        capacity = conn.get_trade_capacity(season)
        if capacity <= 0:
            continue

        total_flow_ab = 0.0
        total_flow_ba = 0.0

        for commodity in Commodity:
            cv = commodity.value
            transport_mult = COMMODITY_TRANSPORT_COST[commodity]
            value_mult = COMMODITY_VALUE[commodity]

            surplus_a = max(0, r_a.economy.commodity_surplus.get(cv, 0))
            surplus_b = max(0, r_b.economy.commodity_surplus.get(cv, 0))
            deficit_a = max(0, -r_a.economy.commodity_surplus.get(cv, 0))
            deficit_b = max(0, -r_b.economy.commodity_surplus.get(cv, 0))

            # A → B: A has surplus, B has deficit
            friction_ab = conn.get_friction(True, season) * transport_mult
            if surplus_a > 0 and deficit_b > 0 and friction_ab > 0:
                flow = (TRADE_GRAVITY_CONSTANT * surplus_a * deficit_b
                        / (friction_ab ** TRADE_DISTANCE_EXPONENT))
                # Higher-value goods attract more trade
                flow *= (1 + value_mult * 0.1)
                flow = min(flow, surplus_a * 0.4, capacity - total_flow_ab)
                flow = max(0, flow)

                if flow > 0:
                    r_a.economy.commodity_stocks[cv] -= flow
                    r_b.economy.commodity_stocks[cv] += flow
                    r_a.economy.commodity_exports[cv] += flow
                    r_b.economy.commodity_imports[cv] += flow
                    r_a.economy.trade_income += flow * value_mult
                    r_b.economy.trade_income -= flow * value_mult
                    total_flow_ab += flow

            # B → A
            friction_ba = conn.get_friction(False, season) * transport_mult
            if surplus_b > 0 and deficit_a > 0 and friction_ba > 0:
                flow = (TRADE_GRAVITY_CONSTANT * surplus_b * deficit_a
                        / (friction_ba ** TRADE_DISTANCE_EXPONENT))
                flow *= (1 + value_mult * 0.1)
                flow = min(flow, surplus_b * 0.4, capacity - total_flow_ba)
                flow = max(0, flow)

                if flow > 0:
                    r_b.economy.commodity_stocks[cv] -= flow
                    r_a.economy.commodity_stocks[cv] += flow
                    r_b.economy.commodity_exports[cv] += flow
                    r_a.economy.commodity_imports[cv] += flow
                    r_b.economy.trade_income += flow * value_mult
                    r_a.economy.trade_income -= flow * value_mult
                    total_flow_ba += flow

        # Update connection trade flow totals (for display/diplomacy)
        conn.trade_flow_a_to_b = total_flow_ab
        conn.trade_flow_b_to_a = total_flow_ba

    # Update commodity surpluses and food stocks after trade
    for region in world.regions.values():
        econ = region.economy
        for c in Commodity:
            econ.commodity_surplus[c.value] = econ.commodity_stocks.get(c.value, 0)
        econ.food_stock = econ.commodity_stocks.get(Commodity.FOOD.value, 0)
        econ.food_surplus = econ.food_stock
        econ.timber_stock = econ.commodity_stocks.get(Commodity.TIMBER.value, 0)

        # Import dependency: what fraction of consumed goods were imported
        total_consumed = sum(econ.commodity_consumption.values())
        total_imported = sum(econ.commodity_imports.values())
        econ.import_dependency = total_imported / max(1, total_consumed)

    return events


# =============================================================================
# HANPP, capital, labour reallocation (mostly unchanged)
# =============================================================================

def compute_hanpp(region: Region) -> float:
    econ = region.economy
    return (econ.industries[Industry.AGRICULTURE.value].output * NPP_PER_FOOD_TONNE
            + econ.industries[Industry.FORESTRY.value].output * NPP_PER_TIMBER_TONNE)


def update_capital(region: Region):
    econ = region.economy
    construction = econ.industries[Industry.CONSTRUCTION.value].output
    total_capital = sum(ind.capital_stock for ind in econ.industries.values())
    for ind_state in econ.industries.values():
        ind_state.capital_stock *= (1.0 - CAPITAL_DEPRECIATION_RATE_SEASON)
        share = ind_state.capital_stock / max(1.0, total_capital)
        ind_state.capital_stock += construction * share * 0.3


def reallocate_labour(region: Region):
    econ = region.economy
    pop = region.population
    if not pop.cohorts:
        return
    avg_food = sum(c.food_adequacy for c in pop.cohorts) / max(1, len(pop.cohorts))
    ag = econ.industries[Industry.AGRICULTURE.value]

    if avg_food < 0.8:
        shift_rate = min(0.05, (0.8 - avg_food) * 0.1)
        for ind_val, ind_state in econ.industries.items():
            if ind_val == Industry.AGRICULTURE.value:
                continue
            if Industry(ind_val) == Industry.MILITARY and ind_state.employment < 50:
                continue
            movers = int(ind_state.employment * shift_rate)
            if movers > 0:
                ind_state.employment -= movers
                ag.employment += movers
    elif avg_food > 1.0 and econ.granary_reserves > 2.0:
        total_emp = sum(ind.employment for ind in econ.industries.values())
        ag_share = ag.employment / max(1, total_emp)
        if ag_share > 0.4:
            movers = int(ag.employment * 0.01)
            if movers > 0:
                ag.employment -= movers
                econ.industries[Industry.SERVICES.value].employment += movers // 2
                econ.industries[Industry.MANUFACTURING.value].employment += movers - movers // 2


# =============================================================================
# Main economy tick
# =============================================================================

def tick_economy(world: WorldState, rng: np.random.Generator) -> list[Event]:
    """Advance economy for all regions by one season."""
    events = []
    season = world.season

    # Per-region production and commodity balance
    for region_id, region in world.regions.items():
        sync_employment_to_population(region)

        energy = compute_energy_budget(region, season)
        region.economy.energy_supply_by_source = energy
        region.economy.total_energy_supply = sum(energy.values())

        events.extend(compute_production(region, energy, season))
        compute_commodity_balance(region)

        food_events = update_food_adequacy(region)
        for e in food_events:
            e.year = world.year
            e.season = season
        events.extend(food_events)

        region.environment.hanpp = compute_hanpp(region)
        update_capital(region)
        reallocate_labour(region)

    # Inter-region trade (all commodities)
    trade_events = compute_trade_flows(world, season)
    events.extend(trade_events)

    return events
