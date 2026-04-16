"""
World Engine — Culture and Opinion Dynamics Simulation Layer

Advances culture/opinion state annually.

Core equations:

    Material pressure on opinion (per axis per cohort):
        Δv_a = pressure_strength × direction × dt / inertia
        
        Mapping from conditions to pressure:
            Economic decline → traditionalism↑, militarism↑, insularity↑
            Prosperity       → reformism↑, cosmopolitanism↑
            Inequality       → collectivism↑ (if poor), individualism↑ (if rich)
            Military threat  → militarism↑, centralisation preferences↑
            Trade contact    → cosmopolitanism↑ (if beneficial)

    Social influence (modified bounded confidence):
        For each pair of cohorts (i, j) in same or connected regions:
            If distance(i, j) < threshold:
                Δv_i += influence_rate × (v_j - v_i) × weight_j / distance_ij
        
        weight_j depends on:
            - population size of j
            - status (elites have higher weight when legitimacy high)
            - institutional amplification (state culture gets bonus)
        
        threshold varies with prosperity:
            threshold = base_threshold × (1 + 0.5 × prosperity_index)

    Cultural prestige:
        prestige(culture) = f(military_power, trade_wealth, institutional_quality)
        High-prestige cultures exert stronger pull in the influence step.

    Faction detection:
        Run DBSCAN or similar clustering on cohort positions in
        (opinion_vector, identity) space.
        Clusters above minimum size → factions.

References:
    - Deffuant et al. (2000): bounded confidence model
    - Hegselmann & Krause (2002): opinion dynamics
    - Axelrod (1997): cultural dissemination
    - Tajfel & Turner (1979): social identity theory
"""

from __future__ import annotations

import math
import numpy as np
from collections import defaultdict

from world_engine.enums import Season, CulturalAxis, NUM_CULTURAL_AXES, SkillLevel
from world_engine.models.world import WorldState, Event
from world_engine.models.culture import (
    CulturalTraits, IdentityAttributes, Faction, CultureState
)
from world_engine.models.region import Region


# =============================================================================
# Parameters
# =============================================================================

# Influence rate (per year). Higher = faster convergence.
# ASSUMPTION: Calibrated so that cohorts in close contact converge
# noticeably over ~10-20 years, consistent with historical assimilation.
BASE_INFLUENCE_RATE = 0.05

# Base bounded confidence threshold (cultural distance)
# Max possible distance in 4D space with range [-1,1] is 4.0.
# Threshold of 1.2 means cohorts can influence each other if they
# differ by <30% of the maximum possible distance.
BASE_CONFIDENCE_THRESHOLD = 1.2

# Elite influence multiplier (when legitimacy is high)
ELITE_INFLUENCE_BONUS = 2.0

# Institutional amplification strength
INSTITUTIONAL_INFLUENCE = 0.3

# Pressure strength from material conditions (per year)
# ASSUMPTION: ~8 year half-life of opinion shift under sustained
# pressure corresponds to a pressure strength of ~0.08.
MATERIAL_PRESSURE_STRENGTH = 0.08

# Faction detection: minimum population fraction for a faction
FACTION_MIN_POPULATION_FRACTION = 0.05

# Faction detection: maximum cultural distance within a cluster
FACTION_MAX_INTERNAL_DISTANCE = 0.8

# Polarisation threshold that triggers identity salience increase
POLARISATION_SALIENCE_THRESHOLD = 0.5


# =============================================================================
# Material interest pressures
# =============================================================================

def compute_material_pressures(
    region: Region,
    cohort_id: str,
) -> list[float]:
    """Compute directional pressure on each cultural axis from material conditions.
    
    Returns a list of pressure values (negative = toward left pole,
    positive = toward right pole) for each cultural axis.
    """
    econ = region.economy
    pop = region.population

    # Find the cohort
    cohort = None
    for c in pop.cohorts:
        if c.id == cohort_id:
            cohort = c
            break
    if cohort is None:
        return [0.0] * NUM_CULTURAL_AXES

    pressures = [0.0] * NUM_CULTURAL_AXES

    # Economic conditions
    food_stress = max(0.0, 1.0 - cohort.food_adequacy)
    is_poor = cohort.wage_level < 0.8
    is_rich = cohort.wage_level > 1.5

    # Economic decline / food stress → traditionalism, militarism, insularity
    if food_stress > 0.1 or econ.total_output < 1.0:
        stress_level = food_stress + (0.2 if econ.total_output < 1.0 else 0)
        pressures[CulturalAxis.TRADITIONALISM_REFORMISM.value] -= stress_level * 0.5
        pressures[CulturalAxis.MILITARISM_PACIFISM.value] -= stress_level * 0.3
        pressures[CulturalAxis.INSULARITY_COSMOPOLITANISM.value] -= stress_level * 0.4

    # Prosperity → reformism, cosmopolitanism
    if cohort.food_adequacy > 1.2 and econ.total_output > 5.0:
        prosperity = min(1.0, (cohort.food_adequacy - 1.0))
        pressures[CulturalAxis.TRADITIONALISM_REFORMISM.value] += prosperity * 0.2
        pressures[CulturalAxis.INSULARITY_COSMOPOLITANISM.value] += prosperity * 0.3

    # Inequality → collectivism (poor) or individualism (rich)
    if is_poor:
        pressures[CulturalAxis.COLLECTIVISM_INDIVIDUALISM.value] -= 0.3
    elif is_rich:
        pressures[CulturalAxis.COLLECTIVISM_INDIVIDUALISM.value] += 0.2

    # Contested / military threat → militarism
    if region.is_contested:
        pressures[CulturalAxis.MILITARISM_PACIFISM.value] -= 0.4

    return pressures


# =============================================================================
# Social influence (bounded confidence)
# =============================================================================

def apply_social_influence(
    region: Region,
    connected_regions: list[Region],
    base_threshold: float = BASE_CONFIDENCE_THRESHOLD,
):
    """Apply bounded-confidence social influence within and across regions.
    
    Cohorts influence each other if their cultural distance is
    below the threshold. The threshold widens in prosperous times.
    """
    culture = region.culture

    # Adjust threshold based on prosperity
    prosperity = min(1.0, max(0.0,
        region.economy.granary_reserves / 4.0  # Normalise
    ))
    threshold = base_threshold * (1.0 + 0.5 * prosperity)
    culture.influence_threshold = threshold

    # Collect all cohort traits (local + connected regions with attenuation)
    all_traits: list[tuple[CulturalTraits, float]] = []  # (traits, weight)

    for trait_id, traits in culture.cultural_traits.items():
        # Find corresponding cohort for population weight
        weight = 1.0
        for cohort in region.population.cohorts:
            if cohort.cultural_traits_id == trait_id:
                weight = cohort.population / max(1, region.population.total_population)
                # Elite bonus
                if cohort.skill_level == SkillLevel.ELITE:
                    weight *= ELITE_INFLUENCE_BONUS
                break
        all_traits.append((traits, weight))

    # Add connected regions' cohorts with distance attenuation
    for other_region in connected_regions:
        for trait_id, traits in other_region.culture.cultural_traits.items():
            weight = 0.3  # Attenuated cross-region influence
            all_traits.append((traits, weight))

    # Pairwise influence
    trait_list = list(culture.cultural_traits.values())
    for traits_i in trait_list:
        update = [0.0] * NUM_CULTURAL_AXES
        total_weight = 0.0

        for traits_j, weight_j in all_traits:
            if traits_j.id == traits_i.id:
                continue

            dist = traits_i.distance_to(traits_j)
            if dist < threshold and dist > 0:
                influence = (
                    BASE_INFLUENCE_RATE * weight_j / dist
                )
                for axis in range(NUM_CULTURAL_AXES):
                    update[axis] += influence * (
                        traits_j.values[axis] - traits_i.values[axis]
                    )
                total_weight += weight_j

        # Apply update (divided by total weight for normalisation)
        if total_weight > 0:
            for axis in range(NUM_CULTURAL_AXES):
                shift = update[axis] / total_weight / traits_i.cultural_inertia
                traits_i.values[axis] = max(-1.0, min(1.0,
                    traits_i.values[axis] + shift
                ))


# =============================================================================
# Institutional influence
# =============================================================================

def apply_institutional_influence(region: Region, world: WorldState):
    """Apply institutional cultural pressure (state religion, education).
    
    The polity's state culture acts as an attractor, pulling cohorts
    toward the official cultural position. Strength depends on
    institutional quality.
    """
    polity = world.polities.get(region.polity_id)
    if polity is None:
        return

    strength = INSTITUTIONAL_INFLUENCE * polity.institutional_quality
    state_values = polity.state_culture_values

    for traits in region.culture.cultural_traits.values():
        for axis in range(NUM_CULTURAL_AXES):
            diff = state_values[axis] - traits.values[axis]
            shift = diff * strength / traits.cultural_inertia
            traits.values[axis] = max(-1.0, min(1.0,
                traits.values[axis] + shift
            ))


# =============================================================================
# Polarisation
# =============================================================================

def compute_polarisation(culture: CultureState) -> float:
    """Compute cultural polarisation index.
    
    Standard deviation of trait vectors across all cohort cultural traits.
    High polarisation indicates a divided society.
    """
    if len(culture.cultural_traits) < 2:
        return 0.0

    all_values = np.array([
        t.values for t in culture.cultural_traits.values()
    ])
    # Average standard deviation across axes
    return float(np.mean(np.std(all_values, axis=0)))


# =============================================================================
# Identity salience
# =============================================================================

def update_identity_salience(region: Region):
    """Update identity salience based on material grievance correlation.
    
    When a specific identity group is disproportionately disadvantaged,
    that identity dimension becomes salient (activated).
    """
    culture = region.culture
    pop = region.population

    if len(pop.cohorts) < 2:
        return

    # Compute average food adequacy by identity group
    group_welfare: dict[str, list[float]] = defaultdict(list)
    for cohort in pop.cohorts:
        identity = culture.identities.get(cohort.identity_id)
        if identity and identity.ethnic_group:
            group_welfare[identity.ethnic_group].append(cohort.food_adequacy)

    if len(group_welfare) < 2:
        return

    # Overall average
    overall_avg = np.mean([cohort.food_adequacy for cohort in pop.cohorts])

    # If any group is significantly below average, activate salience
    for identity in culture.identities.values():
        if identity.ethnic_group in group_welfare:
            group_avg = np.mean(group_welfare[identity.ethnic_group])
            if group_avg < overall_avg * 0.8:
                # This group is disadvantaged → increase salience
                identity.salience = min(1.0, identity.salience + 0.05)
            else:
                # Decrease salience slowly
                identity.salience = max(0.0, identity.salience - 0.02)


# =============================================================================
# Faction detection
# =============================================================================

def detect_factions(region: Region) -> list[Event]:
    """Detect emergent factions through clustering.
    
    Simple approach: group cohorts by proximity in cultural space
    + shared salient identity. More sophisticated clustering
    (DBSCAN, etc.) can be substituted later.
    """
    events = []
    culture = region.culture
    pop = region.population

    if len(pop.cohorts) < 3:
        return events

    min_pop = pop.total_population * FACTION_MIN_POPULATION_FRACTION

    # Simple greedy clustering: for each unassigned cohort, try to
    # build a cluster around it
    assigned = set()
    new_factions = {}

    trait_cohort_map = {}
    for cohort in pop.cohorts:
        if cohort.cultural_traits_id:
            trait_cohort_map[cohort.cultural_traits_id] = cohort

    trait_list = list(culture.cultural_traits.values())

    for i, traits_i in enumerate(trait_list):
        if traits_i.id in assigned:
            continue

        cohort_i = trait_cohort_map.get(traits_i.id)
        if cohort_i is None:
            continue

        cluster = [cohort_i]
        cluster_pop = cohort_i.population

        for j, traits_j in enumerate(trait_list):
            if i == j or traits_j.id in assigned:
                continue
            cohort_j = trait_cohort_map.get(traits_j.id)
            if cohort_j is None:
                continue

            dist = traits_i.distance_to(traits_j)
            if dist < FACTION_MAX_INTERNAL_DISTANCE:
                cluster.append(cohort_j)
                cluster_pop += cohort_j.population

        # Check if cluster is large enough to be a faction
        if cluster_pop >= min_pop and len(cluster) >= 2:
            faction_id = f"faction_{region.id}_{len(new_factions)}"

            # Compute centroid
            centroid = np.mean([
                culture.cultural_traits[c.cultural_traits_id].values
                for c in cluster
                if c.cultural_traits_id in culture.cultural_traits
            ], axis=0).tolist()

            # Determine if it has elite leadership
            has_elite = any(c.skill_level == SkillLevel.ELITE for c in cluster)

            faction = Faction(
                id=faction_id,
                member_cohort_ids=[c.id for c in cluster],
                total_population=cluster_pop,
                platform=centroid,
                cohesion=1.0 - (FACTION_MAX_INTERNAL_DISTANCE / 2),
                has_elite_leadership=has_elite,
            )
            new_factions[faction_id] = faction

            for c in cluster:
                assigned.add(c.cultural_traits_id)
                c.faction_id = faction_id

    # Check for newly formed factions
    old_faction_ids = set(culture.factions.keys())
    culture.factions = new_factions

    for fid, faction in new_factions.items():
        if fid not in old_faction_ids and faction.total_population > min_pop * 2:
            events.append(Event(
                year=0, season=Season.WINTER,
                category="culture",
                severity="info",
                region_id=region.id,
                summary=f"Faction emerging in {region.name}: "
                        f"{faction.total_population} people",
                tags=["faction_formation"],
                data={"platform": faction.platform, "population": faction.total_population},
            ))

    return events


# =============================================================================
# Main culture tick (annual)
# =============================================================================

def tick_culture(
    world: WorldState,
    rng: np.random.Generator,
) -> list[Event]:
    """Advance culture/opinion dynamics for all regions (annual).
    
    Order:
        1. Material interest pressures
        2. Social influence (bounded confidence)
        3. Institutional influence
        4. Polarisation update
        5. Identity salience update
        6. Faction detection
    """
    events = []

    for region_id, region in world.regions.items():
        culture = region.culture

        # Skip regions with no cultural data
        if not culture.cultural_traits:
            continue

        # 1. Material pressures
        for trait_id, traits in culture.cultural_traits.items():
            pressures = compute_material_pressures(region, trait_id)
            for axis in range(NUM_CULTURAL_AXES):
                shift = (pressures[axis] * MATERIAL_PRESSURE_STRENGTH
                         / traits.cultural_inertia)
                traits.values[axis] = max(-1.0, min(1.0,
                    traits.values[axis] + shift
                ))

        # 2. Social influence
        connected_regions = world.get_neighbors(region_id)
        apply_social_influence(region, connected_regions)

        # 3. Institutional influence
        apply_institutional_influence(region, world)

        # 4. Polarisation
        culture.polarisation = compute_polarisation(culture)

        # 5. Identity salience
        update_identity_salience(region)

        # 6. Faction detection
        faction_events = detect_factions(region)
        for e in faction_events:
            e.year = world.year
        events.extend(faction_events)

    return events
