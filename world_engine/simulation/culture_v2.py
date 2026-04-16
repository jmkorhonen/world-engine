"""
World Engine — Culture and Opinion Dynamics Simulation Layer (v2 — WP1 sketch)

Goals over v1 (simulation/culture.py):
    1. Opinions no longer freeze after initial homogenisation.
    2. Crises NARROW the bounded-confidence threshold (v1 only widened it in
       prosperity); reproduces the design doc's "sharp polarisation in crises".
    3. Low legitimacy INVERTS the institutional attractor — state culture
       becomes a negative reference point (design §6.4, Turchin-style elite
       rejection).
    4. Material pressures are smooth continuous functions, not step thresholds.
    5. Ideological innovation (design §6.6): baseline Gaussian drift + rare
       "prophet" events (single-axis extreme jump) + rare "new-ideology"
       events (novel multi-axis synthesis far from current centroid).

Scope: WP1 = opinion liveliness ONLY. Faction persistence, lifecycle, and
agency feedback loops are WP2/WP3 and not touched here. Faction *detection*
is imported unchanged from v1.

Wiring: to test, swap the import in simulation/tick.py:
    from world_engine.simulation.culture_v2 import tick_culture_v2 as tick_culture
"""

from __future__ import annotations

import numpy as np
from collections import defaultdict

from world_engine.enums import Season, CulturalAxis, NUM_CULTURAL_AXES, SkillLevel
from world_engine.models.world import WorldState, Event
from world_engine.models.culture import (
    CulturalTraits, IdentityAttributes, Faction, CultureState
)
from world_engine.models.region import Region
from world_engine.simulation.culture import (
    compute_polarisation,          # reused unchanged
)
from world_engine.simulation.factions_v2 import update_factions_v2
from world_engine.simulation.faction_agency import apply_faction_feedback


# =============================================================================
# Parameters — v2
# =============================================================================

# --- Inherited/adjusted from v1 ---
BASE_INFLUENCE_RATE = 0.05
BASE_CONFIDENCE_THRESHOLD = 1.2
ELITE_INFLUENCE_BONUS = 2.0
INSTITUTIONAL_INFLUENCE = 0.25          # v1 was 0.3 — reduced slightly
MATERIAL_PRESSURE_STRENGTH = 0.08
CROSS_REGION_ATTENUATION = 0.3

# --- Crisis-driven threshold narrowing (new) ---
# threshold = base * (1 + PROSP_GAIN*prosperity - CRISIS_NARROW*stress)
# clamped to [THRESHOLD_FLOOR, base * (1 + PROSP_GAIN)]
PROSPERITY_THRESHOLD_GAIN = 0.4
CRISIS_THRESHOLD_NARROW = 0.6
THRESHOLD_FLOOR = 0.35                  # below this, nobody talks to anybody

# --- Institutional inversion (new) ---
# strength signed: positive above LEGIT_INVERSION_PIVOT, negative below.
# Smooth via linear ramp; at legit=0 the pull is reversed at ~half magnitude.
LEGIT_INVERSION_PIVOT = 0.30
LEGIT_INVERSION_SLOPE = 2.0             # how fast sign flips around pivot

# --- Ideological innovation (new) ---
# Baseline Gaussian drift: std per axis per year, scaled by inertia⁻¹
NOISE_STRENGTH_PER_YEAR = 0.020

# Soft confinement toward origin (cubic pullback).
# 0.0     = hard clamp at ±1, traits can get pinned at extremes.
# ~0.08   = traits pulled back from extremes; bites above |v|~0.7. (default)
# Applied as: Δv -= SOFT_CONFINEMENT_STRENGTH * v**3 per year.
# Calibration: with k=0.08, max-pinned-fraction stays <1.5% over 500yr
# across seeds (vs 14–38% with k=0). No significant effect on prophet
# or new-ideology rates.
SOFT_CONFINEMENT_STRENGTH = 0.08

# Prophet event: one cohort jumps to extreme on one axis
# Rate per cohort per year; ~0.002 → 1 event per 500 cohort-years
PROPHET_PROBABILITY = 0.0020
PROPHET_JUMP_MIN = 0.6                  # absolute target value range
PROPHET_JUMP_MAX = 0.95

# New-ideology event: smallest cohort jumps to novel multi-axis position
# Rate per region per year; ~0.003 → 1 per 333 region-years (12 regions × 200 yrs → ~7)
NEW_IDEOLOGY_PROBABILITY = 0.0030
NEW_IDEOLOGY_MIN_DISTANCE = 1.6         # must be at least this far from centroid
NEW_IDEOLOGY_MAX_COHORT_SHARE = 0.10    # only cohorts ≤ 10% of region pop are candidates


# =============================================================================
# Stress / prosperity indicators
# =============================================================================

def _region_prosperity(region: Region) -> float:
    """Smooth 0–1 prosperity index from granary reserves."""
    return float(np.clip(region.economy.granary_reserves / 4.0, 0.0, 1.0))


def _region_stress(region: Region, world: WorldState) -> float:
    """Composite 0–1 crisis indicator from food, legitimacy, and war.

    Food stress   — mean (1 - food_adequacy) across cohorts, clamped ≥ 0.
    Legit stress  — 1 - legitimacy if a polity owns the region, else 0.5.
    War stress    — 0.4 if the region's polity is at war, else 0.
    Contested     — 0.3 if region itself is contested.
    """
    pop = region.population
    if pop.cohorts:
        food_stress = float(np.mean(
            [max(0.0, 1.0 - c.food_adequacy) for c in pop.cohorts]
        ))
    else:
        food_stress = 0.0

    legit_stress = 0.5
    war_stress = 0.0
    polity = world.polities.get(region.polity_id)
    if polity is not None:
        legit_stress = max(0.0, 1.0 - polity.legitimacy)
        # War check
        for oid in world.polities:
            if oid != polity.id and world.diplomacy.are_at_war(polity.id, oid):
                war_stress = 0.4
                break

    contested = 0.3 if region.is_contested else 0.0

    # Weighted combination; cap at 1.0
    return float(np.clip(
        0.45 * food_stress + 0.35 * legit_stress + war_stress + contested,
        0.0, 1.0,
    ))


# =============================================================================
# Material pressures — smooth, un-gated
# =============================================================================

def compute_material_pressures_v2(
    region: Region,
    cohort_id: str,
) -> list[float]:
    """Smooth continuous pressures on the cultural trait vector.

    Key differences from v1:
        - No step thresholds (food_stress > 0.1, etc.) gating pressures.
        - Uses a signed "comfort" index that gives both directions at once.
        - Inequality pressure scales with wage deviation from 1.0.
    """
    pop = region.population
    cohort = next((c for c in pop.cohorts if c.id == cohort_id), None)
    if cohort is None:
        return [0.0] * NUM_CULTURAL_AXES

    # Signed comfort: -0.5 at fa=0.3 (crisis), 0 at fa=0.9, +1 at fa=1.5+
    comfort = float(np.clip((cohort.food_adequacy - 0.9) / 0.6, -0.5, 1.0))

    # Wage deviation: 0 at wage=1.0, negative if poor, positive if rich
    wage_dev = float(np.clip((cohort.wage_level - 1.0), -0.8, 1.5))

    pressures = [0.0] * NUM_CULTURAL_AXES

    # Comfort drives Reformism and Cosmopolitanism (design §6.3).
    # Negative comfort pushes toward traditionalism and insularity; positive
    # comfort pulls toward reformism and cosmopolitanism. Continuous, no gate.
    pressures[CulturalAxis.TRADITIONALISM_REFORMISM.value] += comfort * 0.5
    pressures[CulturalAxis.INSULARITY_COSMOPOLITANISM.value] += comfort * 0.5

    # Crisis strengthens militarism specifically; prosperity does not auto-pacify.
    if comfort < 0:
        pressures[CulturalAxis.MILITARISM_PACIFISM.value] += comfort * 0.4  # -ve

    # Inequality: signed continuous
    pressures[CulturalAxis.COLLECTIVISM_INDIVIDUALISM.value] += wage_dev * 0.25

    # Contested / military threat
    if region.is_contested:
        pressures[CulturalAxis.MILITARISM_PACIFISM.value] -= 0.4

    return pressures


# =============================================================================
# Bounded-confidence influence with crisis-narrowing threshold
# =============================================================================

def apply_social_influence_v2(
    region: Region,
    connected_regions: list[Region],
    world: WorldState,
):
    """Bounded-confidence influence with v2 threshold behaviour.

    threshold = base * (1 + P·prosperity - C·stress), clamped to floor.
    """
    culture = region.culture

    prosperity = _region_prosperity(region)
    stress = _region_stress(region, world)
    threshold = BASE_CONFIDENCE_THRESHOLD * (
        1.0 + PROSPERITY_THRESHOLD_GAIN * prosperity
            - CRISIS_THRESHOLD_NARROW * stress
    )
    threshold = max(THRESHOLD_FLOOR, threshold)
    culture.influence_threshold = threshold

    # Build weighted trait set (local + attenuated cross-region)
    all_traits: list[tuple[CulturalTraits, float]] = []
    pop_total = max(1, region.population.total_population)

    for trait_id, traits in culture.cultural_traits.items():
        weight = 1.0
        for cohort in region.population.cohorts:
            if cohort.cultural_traits_id == trait_id:
                weight = cohort.population / pop_total
                if cohort.skill_level == SkillLevel.ELITE:
                    weight *= ELITE_INFLUENCE_BONUS
                break
        all_traits.append((traits, weight))

    for other_region in connected_regions:
        for _tid, traits in other_region.culture.cultural_traits.items():
            all_traits.append((traits, CROSS_REGION_ATTENUATION))

    for traits_i in list(culture.cultural_traits.values()):
        update = [0.0] * NUM_CULTURAL_AXES
        total_weight = 0.0
        for traits_j, weight_j in all_traits:
            if traits_j.id == traits_i.id:
                continue
            dist = traits_i.distance_to(traits_j)
            if 0 < dist < threshold:
                infl = BASE_INFLUENCE_RATE * weight_j / dist
                for a in range(NUM_CULTURAL_AXES):
                    update[a] += infl * (traits_j.values[a] - traits_i.values[a])
                total_weight += weight_j

        if total_weight > 0:
            for a in range(NUM_CULTURAL_AXES):
                shift = update[a] / total_weight / traits_i.cultural_inertia
                traits_i.values[a] = float(np.clip(
                    traits_i.values[a] + shift, -1.0, 1.0
                ))


# =============================================================================
# Institutional influence with legitimacy-driven inversion
# =============================================================================

def apply_institutional_influence_v2(region: Region, world: WorldState):
    """Institutional pull — attractive when legitimate, REPULSIVE when not.

    signed_strength = INST_INFLUENCE * inst_quality * sign_factor
    sign_factor = clip(SLOPE * (legitimacy - PIVOT), -1, 1)
    """
    polity = world.polities.get(region.polity_id)
    if polity is None:
        return

    sign_factor = float(np.clip(
        LEGIT_INVERSION_SLOPE * (polity.legitimacy - LEGIT_INVERSION_PIVOT),
        -1.0, 1.0,
    ))
    strength = INSTITUTIONAL_INFLUENCE * polity.institutional_quality * sign_factor
    state_vals = polity.state_culture_values

    for traits in region.culture.cultural_traits.values():
        for a in range(NUM_CULTURAL_AXES):
            diff = state_vals[a] - traits.values[a]
            shift = diff * strength / traits.cultural_inertia
            traits.values[a] = float(np.clip(traits.values[a] + shift, -1.0, 1.0))


# =============================================================================
# Ideological innovation
# =============================================================================

def apply_baseline_drift(
    culture: CultureState,
    rng: np.random.Generator,
):
    """Gaussian drift on every trait vector every year.

    Represents the constant low-level churn of individual conscience,
    reinterpretation, and local reinvention. Scaled by 1/inertia so
    entrenched traditions drift slowest.
    """
    for traits in culture.cultural_traits.values():
        sigma = NOISE_STRENGTH_PER_YEAR / traits.cultural_inertia
        for a in range(NUM_CULTURAL_AXES):
            v = traits.values[a]
            # Gaussian drift
            v += rng.normal(0.0, sigma)
            # Soft confinement: cubic pullback toward 0 (gentle at small |v|,
            # strong near ±1). Only applied when SOFT_CONFINEMENT_STRENGTH > 0.
            if SOFT_CONFINEMENT_STRENGTH > 0.0:
                v -= SOFT_CONFINEMENT_STRENGTH * (v ** 3) / traits.cultural_inertia
            traits.values[a] = float(np.clip(v, -1.0, 1.0))


def roll_prophet_events(
    region: Region,
    rng: np.random.Generator,
) -> list[Event]:
    """Per-cohort prophet rolls: one axis jumps to an extreme value.

    Represents the emergence of a charismatic reformer, preacher, or
    demagogue within a cohort that dramatically shifts its position on
    a single cultural dimension.
    """
    events: list[Event] = []
    culture = region.culture
    for cohort in region.population.cohorts:
        if rng.random() >= PROPHET_PROBABILITY:
            continue
        traits = culture.cultural_traits.get(cohort.cultural_traits_id)
        if traits is None:
            continue

        axis = int(rng.integers(0, NUM_CULTURAL_AXES))
        target = rng.uniform(PROPHET_JUMP_MIN, PROPHET_JUMP_MAX)
        if rng.random() < 0.5:
            target = -target
        old = traits.values[axis]
        traits.values[axis] = float(target)

        events.append(Event(
            year=0, season=Season.WINTER,
            category="culture", severity="info",
            region_id=region.id,
            summary=(f"Prophetic movement in {region.name}: "
                     f"cohort {cohort.id} shifts on axis {CulturalAxis(axis).name} "
                     f"from {old:+.2f} to {target:+.2f}"),
            tags=["ideological_innovation", "prophet"],
            data={"cohort_id": cohort.id, "axis": axis,
                  "old": old, "new": float(target)},
        ))
    return events


def roll_new_ideology_events(
    region: Region,
    rng: np.random.Generator,
) -> list[Event]:
    """Per-region novel-synthesis rolls.

    Picks a small cohort and jumps it to a position far from the
    current centroid in multi-axis space. Represents the emergence of
    a new religion/ideology/philosophy with an unprecedented combination
    of positions.
    """
    if rng.random() >= NEW_IDEOLOGY_PROBABILITY:
        return []

    culture = region.culture
    pop = region.population
    if not pop.cohorts or not culture.cultural_traits:
        return []

    # Current centroid
    trait_arr = np.array([t.values for t in culture.cultural_traits.values()])
    centroid = trait_arr.mean(axis=0)

    # Candidates: small cohorts (novel ideologies start on the margin)
    pop_total = max(1, pop.total_population)
    candidates = [
        c for c in pop.cohorts
        if c.cultural_traits_id in culture.cultural_traits
        and c.population / pop_total <= NEW_IDEOLOGY_MAX_COHORT_SHARE
    ]
    if not candidates:
        return []

    # Pick smallest
    cohort = min(candidates, key=lambda c: c.population)
    traits = culture.cultural_traits[cohort.cultural_traits_id]

    # Sample novel positions until far enough from centroid
    for _ in range(20):
        novel = rng.uniform(-1.0, 1.0, size=NUM_CULTURAL_AXES)
        if float(np.linalg.norm(novel - centroid)) >= NEW_IDEOLOGY_MIN_DISTANCE:
            break
    else:
        # Couldn't find a far-enough sample; still use last novel but flag
        pass

    old_values = list(traits.values)
    traits.values = [float(v) for v in novel]

    return [Event(
        year=0, season=Season.WINTER,
        category="culture", severity="warning",
        region_id=region.id,
        summary=(f"New ideology emerging in {region.name}: "
                 f"cohort {cohort.id} adopts a novel synthesis "
                 f"(pop={cohort.population})"),
        tags=["ideological_innovation", "new_ideology"],
        data={"cohort_id": cohort.id, "old": old_values,
              "new": [float(v) for v in novel],
              "centroid_distance": float(np.linalg.norm(novel - centroid))},
    )]


# =============================================================================
# Identity salience — unchanged behaviour, re-implemented here so we don't
# depend on v1 internals (salience is tightly coupled to culture tick order).
# =============================================================================

def update_identity_salience_v2(region: Region):
    culture = region.culture
    pop = region.population
    if len(pop.cohorts) < 2:
        return

    group_welfare: dict[str, list[float]] = defaultdict(list)
    for cohort in pop.cohorts:
        identity = culture.identities.get(cohort.identity_id)
        if identity and identity.ethnic_group:
            group_welfare[identity.ethnic_group].append(cohort.food_adequacy)
    if len(group_welfare) < 2:
        return

    overall_avg = float(np.mean([c.food_adequacy for c in pop.cohorts]))
    for identity in culture.identities.values():
        if identity.ethnic_group in group_welfare:
            group_avg = float(np.mean(group_welfare[identity.ethnic_group]))
            if group_avg < overall_avg * 0.8:
                identity.salience = min(1.0, identity.salience + 0.05)
            else:
                identity.salience = max(0.0, identity.salience - 0.02)


# =============================================================================
# Main tick — v2
# =============================================================================

def tick_culture_v2(
    world: WorldState,
    rng: np.random.Generator,
) -> list[Event]:
    """Annual culture tick with WP1 enhancements.

    Order:
        1. Material pressures (smooth)
        2. Social influence (crisis-narrowing threshold)
        3. Institutional influence (legit-inverting)
        4. Baseline Gaussian drift
        5. Prophet events
        6. New-ideology events
        7. Polarisation
        8. Identity salience
        9. Faction detection (v1, unchanged until WP2)
    """
    events: list[Event] = []

    for region_id, region in world.regions.items():
        culture = region.culture
        if not culture.cultural_traits:
            continue

        # 1. Material pressures
        for trait_id, traits in culture.cultural_traits.items():
            pressures = compute_material_pressures_v2(region, trait_id)
            for a in range(NUM_CULTURAL_AXES):
                shift = pressures[a] * MATERIAL_PRESSURE_STRENGTH / traits.cultural_inertia
                traits.values[a] = float(np.clip(traits.values[a] + shift, -1.0, 1.0))

        # 2. Social influence
        connected = world.get_neighbors(region_id)
        apply_social_influence_v2(region, connected, world)

        # 3. Institutional influence
        apply_institutional_influence_v2(region, world)

        # 4. Baseline drift
        apply_baseline_drift(culture, rng)

        # 5. Prophet events
        prophet_events = roll_prophet_events(region, rng)
        for e in prophet_events:
            e.year = world.year
        events.extend(prophet_events)

        # 6. New-ideology events
        new_ideo_events = roll_new_ideology_events(region, rng)
        for e in new_ideo_events:
            e.year = world.year
        events.extend(new_ideo_events)

        # 7. Polarisation
        culture.polarisation = compute_polarisation(culture)

        # 8. Identity salience
        update_identity_salience_v2(region)

        # 9. Faction update (WP2: persistence, properties, lifecycle)
        faction_events = update_factions_v2(region, world, dt_years=1.0)
        events.extend(faction_events)

    # 10. Faction agency (WP3): feedback into polity and diplomacy.
    #     Runs after ALL regions have updated factions so we see the full
    #     world state before applying feedback.
    events.extend(apply_faction_feedback(world, rng))

    return events
