"""
World Engine — Polity Simulation Layer (v0.3)

Major additions over v0.2:
    1. Asabiyyah renewal from cultural homogeneity, successful governance,
       and stochastic revival events (not just war/threat)
    2. Legitimacy feeds back into economy: low legitimacy reduces tax
       efficiency, productivity, and increases emigration pressure
    3. Polity lifecycle: rebellion, secession, conquest resolution

Core dynamics:

    Legitimacy:
        gain = (base + prosperity_bonus) × inst_quality × policy_alignment
        drain = food_stress + elite_overproduction + war_exhaustion
        
        Feedback when low:
            tax_efficiency *= (0.5 + 0.5 × legitimacy)
            productivity modifier = (0.7 + 0.3 × legitimacy)
            emigration_push += (1 - legitimacy) × 0.5

    Asabiyyah:
        decay = age + luxury + cultural_diversity
        renewal = war + external_threat + cultural_homogeneity
                  + governance_success + stochastic_revival
        
        Cultural homogeneity: if >80% of population shares an ethnic
        group, asabiyyah decays slower / renews slightly.
        
        Governance success: high legitimacy slowly builds solidarity.

    Polity lifecycle:
        Rebellion: legitimacy < 0.15 AND strongest faction pop > 30%
                   of polity → new polity splits off
        Secession: region culture distance > 1.5 from state culture
                   AND legitimacy < 0.25 → region declares independence
        Conquest: war victory → transfer contested/objective regions

References:
    - Turchin (2003, 2006): secular cycles
    - Ibn Khaldun (1377): asabiyyah
    - Acemoglu & Robinson (2012): institutions
    - Goldstone (1991): revolution and rebellion
"""

from __future__ import annotations

import numpy as np
from collections import Counter

from world_engine.enums import (
    Season, CulturalAxis, NUM_CULTURAL_AXES, Industry, CapabilityDomain
)
from world_engine.models.world import WorldState, Event
from world_engine.models.polity import Polity


# =============================================================================
# Parameters — imported from calibration module
# =============================================================================

from world_engine.calibration import (
    BASE_LEGITIMACY_GAIN, MAX_LEGITIMACY_DRAIN, FOOD_STRESS_THRESHOLD,
    ASABIYYAH_AGE_DECAY, ASABIYYAH_LUXURY_DECAY, ASABIYYAH_DIVERSITY_FACTOR,
    ASABIYYAH_WAR_RENEWAL, ASABIYYAH_THREAT_RENEWAL,
    ASABIYYAH_HOMOGENEITY_BONUS, ASABIYYAH_GOVERNANCE_BONUS,
    ASABIYYAH_REVIVAL_PROB, ASABIYYAH_REVIVAL_BOOST,
    INSTITUTION_DRIFT_RATE,
    REBELLION_LEGITIMACY_THRESHOLD, REBELLION_FACTION_THRESHOLD,
    SECESSION_LEGITIMACY_THRESHOLD, SECESSION_CULTURE_DISTANCE,
)


# =============================================================================
# Legitimacy
# =============================================================================

def compute_legitimacy_factors(world: WorldState, polity_id: str) -> dict:
    """Compute all factors affecting legitimacy. Returns dict for transparency."""
    polity = world.polities[polity_id]
    regions = world.get_regions_of_polity(polity_id)
    if not regions:
        return {"gain": 0, "drain": 0, "avg_food": 1.0, "alignment": 0}

    # Average food adequacy
    all_adequacies = []
    for r in regions:
        for c in r.population.cohorts:
            all_adequacies.append(c.food_adequacy)
    avg_food = np.mean(all_adequacies) if all_adequacies else 1.0

    # Policy alignment
    pop_culture = np.zeros(NUM_CULTURAL_AXES)
    total_pop = 0
    for r in regions:
        for tid, traits in r.culture.cultural_traits.items():
            for cohort in r.population.cohorts:
                if cohort.cultural_traits_id == tid:
                    pop_culture += np.array(traits.values) * cohort.population
                    total_pop += cohort.population
    if total_pop > 0:
        pop_culture /= total_pop
    state = np.array(polity.state_culture_values)
    culture_dist = float(np.linalg.norm(pop_culture - state))
    alignment = max(0.0, 1.0 - culture_dist / 2.0)

    # Elite overproduction pressure
    elite_pressure = sum(
        0.03 for r in regions if r.population.has_elite_overproduction
    )

    # Gain
    prosperity_bonus = max(0, avg_food - 0.9) * 0.05
    gain = (BASE_LEGITIMACY_GAIN + prosperity_bonus) * polity.institutional_quality * alignment

    # Drain
    economic_drain = 0.0
    if avg_food < FOOD_STRESS_THRESHOLD:
        economic_drain = (FOOD_STRESS_THRESHOLD - avg_food) * 0.3
    total_drain = min(MAX_LEGITIMACY_DRAIN, economic_drain + elite_pressure)

    return {
        "gain": gain, "drain": total_drain, "avg_food": avg_food,
        "alignment": alignment, "elite_pressure": elite_pressure,
    }


def update_legitimacy(world: WorldState, polity_id: str) -> list[Event]:
    """Update legitimacy and apply feedback effects."""
    events = []
    polity = world.polities[polity_id]
    factors = compute_legitimacy_factors(world, polity_id)

    polity.legitimacy += (factors["gain"] - factors["drain"])
    polity.legitimacy = max(0.0, min(1.0, polity.legitimacy))

    # --- Feedback: legitimacy affects tax efficiency ---
    # Low legitimacy → corruption, non-compliance, tax resistance
    polity.tax_efficiency = polity.tax_efficiency * 0.9 + 0.1 * (
        0.3 + 0.7 * polity.legitimacy
    )  # Smoothed adjustment

    # Warning events
    if polity.legitimacy < 0.3:
        events.append(Event(
            year=world.year, season=world.season,
            category="polity", severity="warning",
            polity_id=polity_id,
            summary=f"Legitimacy crisis in {polity.name}: {polity.legitimacy:.0%}",
            tags=["legitimacy_crisis"],
            data={"legitimacy": polity.legitimacy, **factors},
        ))
    if polity.legitimacy < 0.1:
        events.append(Event(
            year=world.year, season=world.season,
            category="polity", severity="crisis",
            polity_id=polity_id,
            summary=f"Regime collapse imminent in {polity.name}: "
                    f"legitimacy {polity.legitimacy:.0%}",
            tags=["regime_crisis"],
        ))

    return events


# =============================================================================
# Legitimacy feedback on economy and demographics
# =============================================================================

def apply_legitimacy_feedback(world: WorldState, polity_id: str):
    """Apply legitimacy effects on controlled regions.
    
    Low legitimacy causes:
        - Reduced productivity (uncertainty, corruption)
        - Increased emigration desire (push factor)
        - Reduced social cohesion (polarisation increase)
    """
    polity = world.polities[polity_id]
    regions = world.get_regions_of_polity(polity_id)

    if polity.legitimacy >= 0.5:
        return  # No negative feedback when legitimacy is adequate

    # Productivity penalty: (0.7 + 0.3 × legitimacy) → 70% at legitimacy=0
    penalty = 0.7 + 0.3 * polity.legitimacy
    for r in regions:
        for ind in r.economy.industries.values():
            ind.output *= penalty

    # Emigration push: low legitimacy makes people want to leave
    # This is applied as a modifier in the migration calculation
    for r in regions:
        for cohort in r.population.cohorts:
            # Skilled and elite emigrate first (brain drain)
            if cohort.skill_level.value >= 1:
                cohort.food_adequacy *= (0.8 + 0.2 * polity.legitimacy)
                # Using food_adequacy as proxy for "desirability" which
                # affects migration push. Not ideal but functional.


# =============================================================================
# Asabiyyah
# =============================================================================

def update_asabiyyah(world: WorldState, polity_id: str,
                     rng: np.random.Generator) -> list[Event]:
    """Update collective solidarity with multiple renewal mechanisms."""
    events = []
    polity = world.polities[polity_id]
    regions = world.get_regions_of_polity(polity_id)
    if not regions:
        return events

    polity.polity_age_years += 1

    # === Decay ===
    age_decay = ASABIYYAH_AGE_DECAY

    # Luxury decay (scales with per-capita output)
    total_output = sum(r.economy.total_output for r in regions)
    total_pop = sum(r.population.total_population for r in regions)
    prosperity = total_output / max(1, total_pop)
    luxury_decay = ASABIYYAH_LUXURY_DECAY * min(2.0, prosperity)

    # Cultural diversity decay
    all_values = []
    for r in regions:
        for traits in r.culture.cultural_traits.values():
            all_values.append(traits.values)
    diversity = float(np.std(all_values)) if len(all_values) > 1 else 0
    diversity_decay = ASABIYYAH_DIVERSITY_FACTOR * diversity

    total_decay = age_decay + luxury_decay + diversity_decay

    # === Renewal ===
    renewal = 0.0

    # 1. War renewal
    at_war = any(
        world.diplomacy.are_at_war(polity_id, oid)
        for oid in world.polities if oid != polity_id
    )
    if at_war:
        renewal += ASABIYYAH_WAR_RENEWAL

    # 2. External threat (hostile neighbour)
    for oid in world.polities:
        if oid == polity_id:
            continue
        rel = world.diplomacy.get_relation(polity_id, oid)
        if rel and rel.relation < -0.3:
            renewal += ASABIYYAH_THREAT_RENEWAL
            break

    # 3. Cultural homogeneity bonus
    ethnic_counts = Counter()
    for r in regions:
        for identity in r.culture.identities.values():
            # Count population per ethnic group
            for cohort in r.population.cohorts:
                if cohort.identity_id == identity.id:
                    ethnic_counts[identity.ethnic_group] += cohort.population
    if ethnic_counts and total_pop > 0:
        dominant_share = max(ethnic_counts.values()) / total_pop
        if dominant_share > 0.8:
            renewal += ASABIYYAH_HOMOGENEITY_BONUS

    # 4. Successful governance bonus
    if polity.legitimacy > 0.6:
        renewal += ASABIYYAH_GOVERNANCE_BONUS

    # 5. Stochastic revival (charismatic leader, religious revival, etc.)
    if rng.random() < ASABIYYAH_REVIVAL_PROB:
        renewal += ASABIYYAH_REVIVAL_BOOST
        events.append(Event(
            year=world.year, season=world.season,
            category="polity", severity="info",
            polity_id=polity_id,
            summary=f"Solidarity revival in {polity.name}: "
                    f"asabiyyah +{ASABIYYAH_REVIVAL_BOOST:.0%}",
            tags=["asabiyyah_revival"],
        ))

    # Apply
    polity.asabiyyah += (renewal - total_decay)
    polity.asabiyyah = max(0.05, min(1.0, polity.asabiyyah))

    return events


# =============================================================================
# Taxation
# =============================================================================

def collect_taxes(world: WorldState, polity_id: str):
    """Extract resources, efficiency modified by legitimacy."""
    polity = world.polities[polity_id]
    regions = world.get_regions_of_polity(polity_id)
    extraction = polity.effective_tax_extraction

    for r in regions:
        if r.economy.food_surplus > 0:
            food_tax = r.economy.food_surplus * extraction * 0.3
            r.economy.food_stock -= food_tax
            polity.treasury_food += food_tax
        polity.treasury_wealth += r.economy.total_output * extraction

    polity.treasury_food *= 0.9
    polity.treasury_wealth *= 0.95


# =============================================================================
# Institutional quality
# =============================================================================

def update_institutions(polity: Polity):
    """Inclusive governance → better institutions (slow)."""
    inclusivity = polity.governance[1]
    attractor = inclusivity * 0.8
    drift = (attractor - polity.institutional_quality) * INSTITUTION_DRIFT_RATE
    polity.institutional_quality += drift
    polity.institutional_quality = max(0.1, min(0.95, polity.institutional_quality))


# =============================================================================
# Polity lifecycle: rebellion, secession
# =============================================================================

def check_rebellion(world: WorldState, polity_id: str,
                    rng: np.random.Generator) -> list[Event]:
    """Check if a faction rebels to form a new polity.
    
    Conditions:
        1. Polity legitimacy < REBELLION_LEGITIMACY_THRESHOLD
        2. A faction controls > REBELLION_FACTION_THRESHOLD of population
        3. Stochastic check (not every crisis triggers rebellion)
    """
    events = []
    polity = world.polities[polity_id]

    if polity.legitimacy > REBELLION_LEGITIMACY_THRESHOLD:
        return events

    # Find the strongest faction across all regions
    total_pop = sum(r.population.total_population
                    for r in world.get_regions_of_polity(polity_id))
    if total_pop <= 0:
        return events

    strongest_faction = None
    strongest_pop = 0
    faction_region = None

    for r in world.get_regions_of_polity(polity_id):
        for faction in r.culture.factions.values():
            if faction.total_population > strongest_pop:
                strongest_pop = faction.total_population
                strongest_faction = faction
                faction_region = r

    if not strongest_faction:
        return events

    faction_share = strongest_pop / total_pop
    if faction_share < REBELLION_FACTION_THRESHOLD:
        return events

    # Rebellion probability: higher when legitimacy is lower
    prob = (REBELLION_LEGITIMACY_THRESHOLD - polity.legitimacy) * 0.5
    if rng.random() > prob:
        return events

    # === REBELLION SUCCEEDS ===
    # Create new polity from the faction's primary region
    new_id = f"rebel_{faction_region.id}_{int(world.year)}"
    new_polity = Polity(
        id=new_id,
        name=f"Free {faction_region.name}",
        controlled_region_ids=[faction_region.id],
        capital_region_id=faction_region.id,
        governance=[0.3, 0.6, 0.7],  # Revolutionary: decentralised, inclusive
        institutional_quality=0.45,    # Rough but functional institutions
        legitimacy=0.65,               # High initial mandate
        asabiyyah=0.60,                # Moderate solidarity (united by opposition)
        tax_rate=0.10,
        tax_efficiency=0.4,
        state_culture_values=list(strongest_faction.platform),
    )
    world.polities[new_id] = new_polity

    # Transfer region
    polity.controlled_region_ids.remove(faction_region.id)
    faction_region.polity_id = new_id
    faction_region.is_uncontrolled = False

    events.append(Event(
        year=world.year, season=world.season,
        category="polity", severity="catastrophe",
        polity_id=polity_id, region_id=faction_region.id,
        summary=f"REBELLION: {faction_region.name} breaks away from "
                f"{polity.name} to form {new_polity.name}!",
        tags=["rebellion", "polity_formed"],
        data={"new_polity": new_id, "faction_pop": strongest_pop},
    ))

    # Grievance between old and new polity
    from world_engine.models.diplomacy import DiplomaticRelation, Grievance
    rel = DiplomaticRelation(
        polity_a_id=polity_id, polity_b_id=new_id,
        relation=-0.7,
        grievances=[Grievance(
            description="Rebellion", magnitude=0.5,
            decay_half_life_years=80.0
        )]
    )
    world.diplomacy.set_relation(rel)

    # Neutral relations with other polities
    for oid in world.polities:
        if oid not in (polity_id, new_id):
            world.diplomacy.set_relation(DiplomaticRelation(
                polity_a_id=new_id, polity_b_id=oid, relation=0.0
            ))

    return events


def check_secession(world: WorldState, polity_id: str,
                    rng: np.random.Generator) -> list[Event]:
    """Check if a culturally distant region secedes.
    
    Conditions:
        1. Polity legitimacy < SECESSION_LEGITIMACY_THRESHOLD
        2. Region's average culture is > SECESSION_CULTURE_DISTANCE
           from state culture
        3. Region is not the capital
    """
    events = []
    polity = world.polities[polity_id]

    if polity.legitimacy > SECESSION_LEGITIMACY_THRESHOLD:
        return events
    if len(polity.controlled_region_ids) <= 1:
        return events

    state_culture = np.array(polity.state_culture_values)

    for r in world.get_regions_of_polity(polity_id):
        if r.id == polity.capital_region_id:
            continue  # Capital doesn't secede

        # Compute average regional culture
        regional_culture = np.zeros(NUM_CULTURAL_AXES)
        total = 0
        for tid, traits in r.culture.cultural_traits.items():
            for c in r.population.cohorts:
                if c.cultural_traits_id == tid:
                    regional_culture += np.array(traits.values) * c.population
                    total += c.population
        if total > 0:
            regional_culture /= total

        dist = float(np.linalg.norm(regional_culture - state_culture))
        if dist < SECESSION_CULTURE_DISTANCE:
            continue

        # Secession probability
        prob = (SECESSION_LEGITIMACY_THRESHOLD - polity.legitimacy) * 0.3
        if rng.random() > prob:
            continue

        # === SECESSION ===
        new_id = f"free_{r.id}_{int(world.year)}"
        new_polity = Polity(
            id=new_id,
            name=f"Free State of {r.name}",
            controlled_region_ids=[r.id],
            capital_region_id=r.id,
            governance=[0.3, 0.5, 0.6],
            institutional_quality=0.40,
            legitimacy=0.55,
            asabiyyah=0.55,
            tax_rate=0.10,
            tax_efficiency=0.35,
            state_culture_values=regional_culture.tolist(),
        )
        world.polities[new_id] = new_polity
        polity.controlled_region_ids.remove(r.id)
        r.polity_id = new_id

        events.append(Event(
            year=world.year, season=world.season,
            category="polity", severity="crisis",
            polity_id=polity_id, region_id=r.id,
            summary=f"SECESSION: {r.name} declares independence from {polity.name}!",
            tags=["secession", "polity_formed"],
            data={"new_polity": new_id},
        ))

        from world_engine.models.diplomacy import DiplomaticRelation, Grievance
        rel = DiplomaticRelation(
            polity_a_id=polity_id, polity_b_id=new_id,
            relation=-0.5,
            grievances=[Grievance(description="Secession", magnitude=0.3,
                                  decay_half_life_years=50.0)]
        )
        world.diplomacy.set_relation(rel)
        for oid in world.polities:
            if oid not in (polity_id, new_id):
                if not world.diplomacy.get_relation(new_id, oid):
                    world.diplomacy.set_relation(DiplomaticRelation(
                        polity_a_id=new_id, polity_b_id=oid, relation=0.0))

        break  # Only one secession per tick per polity

    return events


def check_polity_dissolution(world: WorldState, polity_id: str) -> list[Event]:
    """Dissolve polities that have lost all regions or all population."""
    events = []
    polity = world.polities[polity_id]

    if not polity.is_active:
        return events

    # Check for no regions
    has_regions = bool(polity.controlled_region_ids)

    # Check for no population
    total_pop = sum(
        world.regions[rid].population.total_population
        for rid in polity.controlled_region_ids
        if rid in world.regions
    ) if has_regions else 0

    if not has_regions or total_pop < 50:  # Minimum viable population
        polity.is_active = False
        # Release any remaining regions to uncontrolled
        for rid in list(polity.controlled_region_ids):
            if rid in world.regions:
                world.regions[rid].polity_id = None
                world.regions[rid].is_uncontrolled = True
        polity.controlled_region_ids.clear()

        events.append(Event(
            year=world.year, season=world.season,
            category="polity", severity="catastrophe",
            polity_id=polity_id,
            summary=f"DISSOLUTION: {polity.name} ceases to exist!",
            tags=["polity_dissolved"],
        ))

    return events


# =============================================================================
# Conquest resolution (called from diplomacy layer)
# =============================================================================

def transfer_region(world: WorldState, region_id: str,
                    from_polity_id: str, to_polity_id: str) -> Event:
    """Transfer a region from one polity to another (conquest)."""
    region = world.regions[region_id]
    from_polity = world.polities[from_polity_id]
    to_polity = world.polities[to_polity_id]

    if region_id in from_polity.controlled_region_ids:
        from_polity.controlled_region_ids.remove(region_id)
    to_polity.controlled_region_ids.append(region_id)
    region.polity_id = to_polity_id

    return Event(
        year=world.year, season=world.season,
        category="polity", severity="crisis",
        polity_id=to_polity_id, region_id=region_id,
        summary=f"CONQUEST: {to_polity.name} seizes {region.name} "
                f"from {from_polity.name}",
        tags=["conquest", "territory_change"],
    )


# =============================================================================
# Main polity tick
# =============================================================================

def tick_polity(world: WorldState, rng: np.random.Generator) -> list[Event]:
    """Advance polity layer for all active polities (annual)."""
    events = []

    # Process in list form since we might add polities during iteration
    polity_ids = [pid for pid, p in world.polities.items() if p.is_active]

    for polity_id in polity_ids:
        polity = world.polities[polity_id]
        if not polity.is_active:
            continue

        events.extend(update_legitimacy(world, polity_id))
        events.extend(update_asabiyyah(world, polity_id, rng))
        apply_legitimacy_feedback(world, polity_id)
        collect_taxes(world, polity_id)
        update_institutions(polity)

        # Polity lifecycle checks
        # New polities get a 50-year grace period (one generation)
        # to stabilise before facing lifecycle events.
        if polity.polity_age_years < 50:
            events.extend(check_polity_dissolution(world, polity_id))
            continue
        if polity.legitimacy < SECESSION_LEGITIMACY_THRESHOLD:
            events.extend(check_secession(world, polity_id, rng))
        if polity.legitimacy < REBELLION_LEGITIMACY_THRESHOLD:
            events.extend(check_rebellion(world, polity_id, rng))
        events.extend(check_polity_dissolution(world, polity_id))

    # Absorb uncontrolled regions into neighbouring polities
    events.extend(absorb_uncontrolled_regions(world))

    return events


def absorb_uncontrolled_regions(world: WorldState) -> list[Event]:
    """Uncontrolled regions are absorbed by the strongest neighbouring polity."""
    events = []
    for rid, region in world.regions.items():
        if region.polity_id is not None or region.population.total_population < 50:
            continue

        candidates = {}
        for nid in region.neighbor_ids:
            neighbor = world.regions.get(nid)
            if neighbor and neighbor.polity_id:
                polity = world.polities.get(neighbor.polity_id)
                if polity and polity.is_active:
                    candidates[polity.id] = polity

        if not candidates:
            continue

        best = max(candidates.values(), key=lambda p: p.legitimacy)
        best.controlled_region_ids.append(rid)
        region.polity_id = best.id
        region.is_uncontrolled = False

        events.append(Event(
            year=world.year, season=world.season,
            category="polity", severity="info",
            polity_id=best.id, region_id=rid,
            summary=f"{region.name} absorbed into {best.name}",
            tags=["absorption", "territory_change"],
        ))

    return events
