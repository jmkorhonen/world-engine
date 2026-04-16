"""
World Engine — Demographics Simulation Layer

Advances demographics annually (called on the 4th seasonal tick).

Core equations:

    Population growth (per cohort):
        birth_rate = base_birth × food_adequacy × wealth_modifier
        death_rate = base_death × (1/food_adequacy) × disease × war
        growth_rate = birth_rate - death_rate
        
        Malthusian constraint: when population > carrying_capacity,
        death_rate increases (famine, disease from crowding).

    Carrying capacity:
        K = f(actual_NPP, agricultural_technology, land_use)
        
        Simplified:
        K = (actual_NPP_annual × FOOD_YIELD_PER_NPP × land_ag / area)
            / food_per_capita

    Migration (push-pull, gravity-like):
        M_ij = m × pop_i × (opportunity_j - opportunity_i)
               / friction_ij^β × cultural_similarity_ij
        
        opportunity = wage_level × food_adequacy × (1 - conflict_risk)
        
        Migration is seasonal but the bulk moves are computed annually.

    Skill transitions:
        P(unskilled → skilled) = education_investment × demand_pull
        P(skilled → elite) = education_investment × elite_demand × 0.1
        
        Upward transitions are slow (decades for significant change).
        Downward transitions are rare but possible after collapse events.

    Disease:
        Epidemic probability per year:
            P(epidemic) = base_rate × urbanisation × trade_connectivity
                          × (1 - medical_capability) × (1 - resistance)
        
        If epidemic occurs:
            mortality = severity × (1 - resistance) × (1 - medical_capability)
            Severity drawn from distribution; resistance builds over time.

    Elite overproduction:
        elite_positions ≈ (services + military employment at elite level)
                          + government_positions(institutional_quality)
        elite_ratio = elite_pop / elite_positions
        
        When ratio > 1.5: instability pressure on polity legitimacy.

References:
    - Turchin (2003): Historical Dynamics (secular cycles, demographics)
    - Malthus (1798): population and resources
    - Ravenstein (1885): laws of migration
    - McNeill (1976): Plagues and Peoples
"""

from __future__ import annotations

import math
import numpy as np

from world_engine.enums import Season, SkillLevel, Industry
from world_engine.models.world import WorldState, Event
from world_engine.models.demographics import Cohort, PopulationState
from world_engine.models.region import Region


# =============================================================================
# Parameters — imported from calibration module
# =============================================================================

from world_engine.calibration import (
    BASE_BIRTH_RATE, BASE_DEATH_RATE,
    BIRTH_FOOD_ELASTICITY, DEATH_FOOD_ELASTICITY,
    FOOD_PER_CAPITA_SEASON,
    BASE_MIGRATION_RATE,
    UNSKILLED_TO_SKILLED_RATE, SKILLED_TO_ELITE_RATE,
    BASE_EPIDEMIC_PROBABILITY, EPIDEMIC_SEVERITY_RANGE,
)


# =============================================================================
# Carrying capacity
# =============================================================================

def compute_carrying_capacity(region: Region) -> int:
    """Estimate the maximum sustainable population.
    
    Based on annual actual NPP × food yield × agricultural land fraction.
    """
    env = region.environment
    # Annualise NPP (current seasonal × 4 is a rough approximation)
    annual_npp = env.actual_npp * 4

    # Fraction of land in agriculture
    if env.area_hectares > 0:
        ag_fraction = env.land_agriculture / env.area_hectares
    else:
        ag_fraction = 0

    # Food production capacity: NPP × ag_fraction / conversion
    from world_engine.simulation.economy import NPP_PER_FOOD_TONNE
    # NPP_PER_FOOD_TONNE = how much NPP per tonne of food
    # So food = NPP × ag_fraction / NPP_PER_FOOD_TONNE
    food_capacity = annual_npp * ag_fraction / max(1.0, NPP_PER_FOOD_TONNE)

    # Add fisheries contribution (if coastal)
    if env.is_coastal:
        marine_food = env.marine_ecosystem_health * env.area_hectares * 0.01
        food_capacity += marine_food

    if FOOD_PER_CAPITA_SEASON > 0:
        return max(100, int(food_capacity / (FOOD_PER_CAPITA_SEASON * 4)))  # Annual
    return 100


# =============================================================================
# Population growth
# =============================================================================

def update_population_growth(
    region: Region,
    rng: np.random.Generator,
) -> list[Event]:
    """Update birth and death rates, apply population change."""
    events = []
    pop = region.population

    for cohort in pop.cohorts:
        if cohort.population <= 0:
            continue

        # Modified birth rate
        food_factor = max(0.1, cohort.food_adequacy) ** BIRTH_FOOD_ELASTICITY
        birth_rate = BASE_BIRTH_RATE * food_factor

        # Modified death rate
        food_death_factor = max(0.1, cohort.food_adequacy) ** DEATH_FOOD_ELASTICITY
        death_rate = BASE_DEATH_RATE * food_death_factor

        # Disease contribution
        death_rate += cohort.current_disease_severity * 0.1

        # Stochastic variation
        birth_rate *= max(0.5, 1.0 + rng.normal(0, 0.05))
        death_rate *= max(0.5, 1.0 + rng.normal(0, 0.05))

        cohort.birth_rate = birth_rate
        cohort.death_rate = death_rate
        cohort.net_growth_rate = birth_rate - death_rate

        # Apply growth
        delta = int(cohort.population * cohort.net_growth_rate)
        cohort.population = max(0, cohort.population + delta)

    pop.recompute_aggregates()

    # Carrying capacity update
    pop.carrying_capacity = compute_carrying_capacity(region)
    if pop.carrying_capacity > 0:
        pop.population_pressure = pop.total_population / pop.carrying_capacity
    else:
        pop.population_pressure = 0

    # Overshoot warning
    if pop.population_pressure > 1.0:
        events.append(Event(
            year=0, season=Season.WINTER,
            category="demographics",
            severity="warning",
            region_id=region.id,
            summary=f"Population pressure in {region.name}: "
                    f"{pop.population_pressure:.0%} of carrying capacity",
            tags=["overshoot", "population_pressure"],
        ))

    return events


# =============================================================================
# Skill transitions
# =============================================================================

def update_skill_transitions(region: Region):
    """Move workers between skill levels based on education and demand."""
    pop = region.population
    econ = region.economy

    # Education investment proxy: services sector output per capita
    if pop.total_population > 0:
        education_proxy = (
            econ.industries[Industry.SERVICES.value].output
            / pop.total_population
        )
    else:
        education_proxy = 0

    # Find cohorts by skill level
    unskilled = [c for c in pop.cohorts if c.skill_level == SkillLevel.UNSKILLED]
    skilled = [c for c in pop.cohorts if c.skill_level == SkillLevel.SKILLED]
    elite = [c for c in pop.cohorts if c.skill_level == SkillLevel.ELITE]

    # Unskilled → Skilled
    for cohort in unskilled:
        transition_rate = UNSKILLED_TO_SKILLED_RATE * min(2.0, education_proxy)
        movers = int(cohort.population * transition_rate)
        if movers > 0 and skilled:
            cohort.population -= movers
            skilled[0].population += movers  # Add to first skilled cohort

    # Skilled → Elite (much slower)
    for cohort in skilled:
        transition_rate = SKILLED_TO_ELITE_RATE * min(2.0, education_proxy)
        movers = int(cohort.population * transition_rate)
        if movers > 0 and elite:
            cohort.population -= movers
            elite[0].population += movers

    pop.recompute_aggregates()


# =============================================================================
# Elite overproduction
# =============================================================================

def update_elite_positions(region: Region):
    """Compute available elite positions from economic structure.
    
    Elite positions include: government officials, religious leaders,
    military officers, merchant guild masters, master craftsmen,
    scholars, and other high-status roles. In a typical pre-industrial
    society, these constitute ~3-5% of the population.
    
    ASSUMPTION: Overproduction threshold (1.5) means instability
    begins when elite population is 50% larger than available positions.
    """
    econ = region.economy
    pop = region.population

    # Government positions: scale with population and institutional quality
    polity_iq = 0.5  # Default; ideally set from polity layer
    gov_positions = int(pop.total_population * 0.01 * (0.5 + polity_iq))

    # Economic elite positions: skilled roles across industries
    # ~2-3% of total employment in non-agriculture
    non_ag_employment = sum(
        ind.employment for ind_val, ind in econ.industries.items()
        if ind_val != Industry.AGRICULTURE.value
    )
    economic_elite = int(non_ag_employment * 0.15)  # ~15% of non-ag are elite roles

    # Religious/cultural positions: ~0.5% of population
    cultural_positions = int(pop.total_population * 0.005)

    pop.elite_positions = max(
        int(pop.total_population * 0.03),  # Floor: at least 3% of population
        gov_positions + economic_elite + cultural_positions
    )
    pop.recompute_aggregates()


# =============================================================================
# Migration
# =============================================================================

def compute_migration(
    world: WorldState,
    rng: np.random.Generator,
) -> list[Event]:
    """Compute inter-region migration flows.
    
    Push-pull model: people move from low-opportunity to
    high-opportunity regions, modulated by distance and
    cultural similarity.
    """
    events = []

    # Compute opportunity index for each region
    opportunity = {}
    for rid, region in world.regions.items():
        pop = region.population
        econ = region.economy

        # Opportunity = food security × economic output per capita × safety
        # Food adequacy is weighted heavily — famine is the primary driver
        # of pre-industrial migration.
        avg_food = np.mean([c.food_adequacy for c in pop.cohorts]) if pop.cohorts else 1.0
        if pop.total_population > 0:
            output_pc = econ.total_output / pop.total_population
        else:
            output_pc = 0

        food_factor = avg_food ** 2  # Squared: low adequacy is very bad
        safety = 1.0 if not region.is_contested else 0.5
        env_factor = region.environment.ecosystem_resilience  # Degraded land = push

        opportunity[rid] = food_factor * (0.5 + output_pc) * safety * (0.5 + env_factor * 0.5)

    # Compute migration flows along edges
    for conn in world.connections.values():
        r_a = world.regions.get(conn.region_a_id)
        r_b = world.regions.get(conn.region_b_id)
        if r_a is None or r_b is None:
            continue

        opp_a = opportunity.get(conn.region_a_id, 0)
        opp_b = opportunity.get(conn.region_b_id, 0)

        # Only migrate toward higher opportunity
        friction = conn.get_friction(True, world.season)
        if friction <= 0 or math.isinf(friction):
            continue

        # Cultural similarity (simplified: same polity = high similarity)
        cultural_sim = 0.5
        if r_a.polity_id and r_a.polity_id == r_b.polity_id:
            cultural_sim = 1.0

        # A → B migration (if B is more attractive)
        if opp_b > opp_a and r_a.population.total_population > 0:
            pull = (opp_b - opp_a) / max(opp_a, 0.1)
            migrants = int(
                r_a.population.total_population
                * BASE_MIGRATION_RATE
                * pull
                * cultural_sim
                / (friction ** 0.5)
            )
            migrants = min(migrants, r_a.population.total_population // 20)
            if migrants > 0:
                _transfer_population(r_a, r_b, migrants)
                conn.migration_flow_a_to_b = migrants

        # B → A migration
        elif opp_a > opp_b and r_b.population.total_population > 0:
            pull = (opp_a - opp_b) / max(opp_b, 0.1)
            migrants = int(
                r_b.population.total_population
                * BASE_MIGRATION_RATE
                * pull
                * cultural_sim
                / (friction ** 0.5)
            )
            migrants = min(migrants, r_b.population.total_population // 20)
            if migrants > 0:
                _transfer_population(r_b, r_a, migrants)
                conn.migration_flow_b_to_a = migrants

    return events


def _transfer_population(source: Region, dest: Region, count: int):
    """Move population from source to destination region.
    
    Transfers proportionally from all cohorts in source,
    adds to matching cohorts in destination.
    """
    if source.population.total_population <= 0:
        return

    for s_cohort in source.population.cohorts:
        share = s_cohort.population / source.population.total_population
        movers = int(count * share)
        s_cohort.population = max(0, s_cohort.population - movers)

        # Find matching cohort in destination
        for d_cohort in dest.population.cohorts:
            if d_cohort.skill_level == s_cohort.skill_level:
                d_cohort.population += movers
                break

    source.population.recompute_aggregates()
    dest.population.recompute_aggregates()


# =============================================================================
# Disease
# =============================================================================

def check_epidemics(
    world: WorldState,
    rng: np.random.Generator,
) -> list[Event]:
    """Check for and apply epidemic events.
    
    Epidemic probability increases with urbanisation, trade
    connectivity, and population density. Decreases with
    medical capability and built-up resistance.
    """
    events = []

    for region_id, region in world.regions.items():
        pop = region.population
        if pop.total_population < 100:
            continue

        # Trade connectivity (number of active trade edges)
        trade_conn = sum(
            1 for c in world.connections.values()
            if (c.region_a_id == region_id or c.region_b_id == region_id)
            and (c.trade_flow_a_to_b > 0 or c.trade_flow_b_to_a > 0)
        )
        connectivity_factor = min(3.0, 1.0 + trade_conn * 0.2)

        # Medical capability (from technology)
        medical_cap = 0.0
        tech = region.technology
        if tech.has_capability("basic_medicine"):
            medical_cap = 0.3
        if tech.has_capability("advanced_medicine"):
            medical_cap = 0.6

        # Average resistance
        avg_resistance = np.mean([c.disease_resistance for c in pop.cohorts])

        # Epidemic probability
        p_epidemic = (
            BASE_EPIDEMIC_PROBABILITY
            * connectivity_factor
            * (1.0 + pop.urbanisation_rate)
            * (1.0 - medical_cap)
            * (1.0 - avg_resistance * 0.5)
        )

        if rng.random() < p_epidemic:
            # Epidemic occurs
            severity = rng.uniform(*EPIDEMIC_SEVERITY_RANGE)
            effective_severity = severity * (1.0 - medical_cap) * (1.0 - avg_resistance * 0.3)

            total_deaths = 0
            for cohort in pop.cohorts:
                deaths = int(cohort.population * effective_severity)
                cohort.population = max(0, cohort.population - deaths)
                cohort.current_disease_severity = effective_severity
                # Build resistance
                cohort.disease_resistance = min(
                    0.9, cohort.disease_resistance + 0.05
                )
                total_deaths += deaths

            pop.disease_deaths_this_season = total_deaths
            pop.recompute_aggregates()

            events.append(Event(
                year=world.year, season=world.season,
                category="demographics",
                severity="crisis" if effective_severity > 0.05 else "warning",
                region_id=region_id,
                summary=f"Epidemic in {region.name}: "
                        f"{total_deaths} deaths ({effective_severity:.1%} mortality)",
                tags=["epidemic", "disease"],
                data={"deaths": total_deaths, "severity": effective_severity},
            ))
        else:
            # Decay existing disease severity
            for cohort in pop.cohorts:
                cohort.current_disease_severity *= 0.5

    return events


# =============================================================================
# Main demographics tick (annual)
# =============================================================================

def tick_demographics(
    world: WorldState,
    rng: np.random.Generator,
) -> list[Event]:
    """Advance demographics for all regions (called annually).
    
    Order:
        1. Population growth (births, deaths)
        2. Skill transitions
        3. Elite position update
        4. Migration
        5. Disease check
    """
    events = []

    # Per-region updates
    for region_id, region in world.regions.items():
        growth_events = update_population_growth(region, rng)
        for e in growth_events:
            e.year = world.year
        events.extend(growth_events)

        update_skill_transitions(region)
        update_elite_positions(region)

    # Inter-region migration
    migration_events = compute_migration(world, rng)
    events.extend(migration_events)

    # Disease
    disease_events = check_epidemics(world, rng)
    events.extend(disease_events)

    return events
