"""
World Engine — Technology Simulation Layer

Advances technology annually.

Core equations:

    Innovation (stochastic, per industry per region):
        P(innovation) = base_rate × education × surplus × cross_contact × (1 + knowledge)
        
        If innovation occurs:
            Δλ or Δη or Δμ ~ Uniform(0.01, 0.05)
            Applied to best_available, adopted gradually via investment.

    Adoption:
        Current tech = weighted average of old and new:
        λ_effective = λ_old × (1 - adoption) + λ_new × adoption
        adoption += investment_rate × (1 - adoption)

    Diffusion (along trade/diplomatic edges):
        For each connected region pair:
            If region_A has higher tech in an industry:
                Δλ_B = diffusion_rate × (λ_A - λ_B) × trade_volume × cultural_sim

    Capability maintenance:
        For each active capability:
            If prerequisites still met and practitioners sufficient:
                health stays at 1.0
            Else:
                health decays by 0.05/year
            If health < 0.3: capability lost

    Technology loss:
        If skilled+elite population drops below maintenance threshold:
            capability health degrades even if other prerequisites met.

References:
    - D'Alessandro et al. (2020): EUROGREEN innovation mechanism
    - Romer (1990): endogenous growth theory
    - Rogers (2003): diffusion of innovations
"""

from __future__ import annotations

import numpy as np

from world_engine.enums import Industry, NUM_INDUSTRIES
from world_engine.models.world import WorldState, Event
from world_engine.models.technology import TechProfile


# =============================================================================
# Parameters — imported from calibration module
# =============================================================================

from world_engine.calibration import (
    BASE_INNOVATION_PROB, INNOVATION_MIN, INNOVATION_MAX,
    DIFFUSION_RATE, CAPABILITY_DECAY_RATE, ADOPTION_RATE,
)


# =============================================================================
# Innovation
# =============================================================================

def attempt_innovation(
    region_id: str,
    world: WorldState,
    rng: np.random.Generator,
) -> list[Event]:
    """Attempt innovation in each industry for a region."""
    events = []
    region = world.regions[region_id]
    tech = region.technology
    pop = region.population
    econ = region.economy

    # Innovation probability modifiers
    # Education: services output per capita
    education = 0.0
    if pop.total_population > 0:
        education = econ.industries[Industry.SERVICES.value].output / pop.total_population

    # Economic surplus: are there resources to spare for experimentation?
    surplus = 1.0 if econ.food_surplus > 0 else 0.3

    # Cross-cultural contact: number of trade connections with flow
    contacts = sum(
        1 for c in world.connections.values()
        if (c.region_a_id == region_id or c.region_b_id == region_id)
        and (c.trade_flow_a_to_b > 0 or c.trade_flow_b_to_a > 0)
    )
    cross_cultural = 1.0 + contacts * 0.3

    # Knowledge stock
    knowledge_mod = 1.0 + tech.knowledge_stock * 0.1

    for ind_val, tp in tech.tech_profiles.items():
        prob = (BASE_INNOVATION_PROB * min(3.0, education + 0.5)
                * surplus * cross_cultural * knowledge_mod)
        prob = min(0.3, prob)  # Cap at 30%

        if rng.random() < prob:
            # Innovation occurs: improve one of λ, η, μ
            param = rng.choice(["lambda", "eta", "mu"])
            improvement = rng.uniform(INNOVATION_MIN, INNOVATION_MAX)

            if param == "lambda":
                tp.best_available_lambda = tp.labour_productivity * (1 + improvement)
            elif param == "eta":
                tp.best_available_eta = tp.energy_efficiency * (1 + improvement)
            else:
                tp.best_available_mu = tp.materials_efficiency * (1 + improvement)

            # Increase knowledge stock
            tech.knowledge_stock += 0.01

            ind_name = Industry(ind_val).name
            events.append(Event(
                year=world.year, season=world.season,
                category="technology", severity="info",
                region_id=region_id,
                summary=f"Innovation in {region.name}: "
                        f"{ind_name} {param} improved by {improvement:.1%}",
                tags=["innovation", ind_name.lower()],
                data={"industry": ind_name, "param": param, "improvement": improvement},
            ))

    return events


# =============================================================================
# Adoption
# =============================================================================

def adopt_technology(region_id: str, world: WorldState):
    """Adopt best-available technology proportional to investment."""
    region = world.regions[region_id]
    tech = region.technology
    econ = region.economy

    for ind_val, tp in tech.tech_profiles.items():
        # Adoption rate proportional to investment (capital renewal)
        ind_state = econ.industries.get(ind_val)
        if ind_state and ind_state.capital_stock > 0:
            invest_ratio = ind_state.investment / max(1.0, ind_state.capital_stock)
            rate = ADOPTION_RATE * (1.0 + invest_ratio)
        else:
            rate = ADOPTION_RATE * 0.5

        # Weighted average moves toward best_available
        tp.labour_productivity += rate * (tp.best_available_lambda - tp.labour_productivity)
        tp.energy_efficiency += rate * (tp.best_available_eta - tp.energy_efficiency)
        tp.materials_efficiency += rate * (tp.best_available_mu - tp.materials_efficiency)


# =============================================================================
# Diffusion
# =============================================================================

def diffuse_technology(world: WorldState):
    """Spread technology along trade/diplomatic edges."""
    for conn in world.connections.values():
        r_a = world.regions.get(conn.region_a_id)
        r_b = world.regions.get(conn.region_b_id)
        if not r_a or not r_b:
            continue

        # Trade volume as proxy for contact intensity
        trade = conn.trade_flow_a_to_b + conn.trade_flow_b_to_a
        if trade <= 0:
            continue

        intensity = min(1.0, trade / 100.0) * DIFFUSION_RATE

        # Cultural similarity bonus (same polity = easier diffusion)
        if r_a.polity_id and r_a.polity_id == r_b.polity_id:
            intensity *= 1.5

        for ind_val in range(NUM_INDUSTRIES):
            tp_a = r_a.technology.tech_profiles.get(ind_val)
            tp_b = r_b.technology.tech_profiles.get(ind_val)
            if not tp_a or not tp_b:
                continue

            # A → B diffusion (if A is ahead)
            for param in ["labour_productivity", "energy_efficiency", "materials_efficiency"]:
                val_a = getattr(tp_a, param)
                val_b = getattr(tp_b, param)
                if val_a > val_b:
                    transfer = (val_a - val_b) * intensity
                    setattr(tp_b, param, val_b + transfer)
                    # Also update best_available
                    ba_param = "best_available_" + {"labour_productivity": "lambda",
                                                    "energy_efficiency": "eta",
                                                    "materials_efficiency": "mu"}[param]
                    if val_a > getattr(tp_b, ba_param):
                        setattr(tp_b, ba_param, val_a)
                elif val_b > val_a:
                    transfer = (val_b - val_a) * intensity
                    setattr(tp_a, param, val_a + transfer)
                    ba_param = "best_available_" + {"labour_productivity": "lambda",
                                                    "energy_efficiency": "eta",
                                                    "materials_efficiency": "mu"}[param]
                    if val_b > getattr(tp_a, ba_param):
                        setattr(tp_a, ba_param, val_b)


# =============================================================================
# Capability maintenance
# =============================================================================

def maintain_capabilities(region_id: str, world: WorldState) -> list[Event]:
    """Check prerequisites for all capabilities; degrade or discover."""
    events = []
    region = world.regions[region_id]
    tech = region.technology
    econ = region.economy
    registry = world.capability_registry

    if not registry:
        return events

    # Practitioner count: skilled + elite workers
    skilled_pop = sum(
        c.population for c in region.population.cohorts
        if c.skill_level.value >= 1
    )

    for cap_id, cap in registry.items():
        currently_active = tech.active_capabilities.get(cap_id, False)
        health = tech.capability_health.get(cap_id, 0.0)

        # Check all prerequisites
        prereqs_met = True

        # 1. Prerequisite capabilities
        for prereq_id in cap.prerequisite_capability_ids:
            if not tech.has_capability(prereq_id):
                prereqs_met = False
                break

        # 2. Industry output levels
        if prereqs_met:
            for ind_val, min_output in cap.required_industry_levels.items():
                actual = econ.industries.get(ind_val)
                if not actual or actual.output < min_output:
                    prereqs_met = False
                    break

        # 3. Practitioner network
        if prereqs_met and skilled_pop < cap.min_practitioners:
            prereqs_met = False

        # Update health
        if currently_active:
            if prereqs_met:
                health = min(1.0, health + 0.05)  # Healthy and maintained
            else:
                health -= CAPABILITY_DECAY_RATE
                if health < 0.3:
                    # Capability lost
                    tech.active_capabilities[cap_id] = False
                    events.append(Event(
                        year=world.year, season=world.season,
                        category="technology", severity="warning",
                        region_id=region_id,
                        summary=f"Technology lost in {region.name}: {cap.name}",
                        tags=["technology_loss", cap.domain.name.lower()],
                    ))
        else:
            # Can we discover/acquire this capability?
            if prereqs_met and health < 0.3:
                # All prerequisites met but we don't have it yet
                # Check if any trade partner has it (diffusion)
                neighbor_has = False
                for nid in region.neighbor_ids:
                    neighbor = world.regions.get(nid)
                    if neighbor and neighbor.technology.has_capability(cap_id):
                        neighbor_has = True
                        break

                if neighbor_has:
                    # Acquire through diffusion (faster)
                    health = 0.5
                    tech.active_capabilities[cap_id] = True
                    events.append(Event(
                        year=world.year, season=world.season,
                        category="technology", severity="info",
                        region_id=region_id,
                        summary=f"Technology acquired in {region.name}: {cap.name} (via trade)",
                        tags=["technology_acquired", cap.domain.name.lower()],
                    ))
                else:
                    # Independent development (slow: probabilistic)
                    discovery_prob = 0.05 * tech.knowledge_stock
                    import numpy as np
                    if np.random.random() < discovery_prob:
                        health = 0.5
                        tech.active_capabilities[cap_id] = True
                        events.append(Event(
                            year=world.year, season=world.season,
                            category="technology", severity="info",
                            region_id=region_id,
                            summary=f"Technology developed in {region.name}: {cap.name}!",
                            tags=["technology_developed", cap.domain.name.lower()],
                        ))

        tech.capability_health[cap_id] = max(0.0, health)

    return events


# =============================================================================
# Knowledge stock dynamics
# =============================================================================

def update_knowledge_stock(region_id: str, world: WorldState):
    """Update knowledge stock based on education and population."""
    region = world.regions[region_id]
    tech = region.technology
    pop = region.population

    # Knowledge grows with education investment
    services_output = region.economy.industries[Industry.SERVICES.value].output
    if pop.total_population > 0:
        education_per_cap = services_output / pop.total_population
    else:
        education_per_cap = 0

    # Knowledge decays if skilled population drops
    skilled_frac = (pop.population_by_skill.get(1, 0) + pop.population_by_skill.get(2, 0))
    if pop.total_population > 0:
        skilled_frac /= pop.total_population
    else:
        skilled_frac = 0

    # Growth from education, decay from skill loss
    knowledge_growth = education_per_cap * 0.05
    knowledge_decay = max(0, 0.1 - skilled_frac) * 0.02  # Decay if <10% skilled

    tech.knowledge_stock += knowledge_growth - knowledge_decay
    tech.knowledge_stock = max(0.1, tech.knowledge_stock)


# =============================================================================
# Main technology tick
# =============================================================================

def tick_technology(world: WorldState, rng: np.random.Generator) -> list[Event]:
    """Advance technology for all regions (annual)."""
    events = []

    for region_id in world.regions:
        # Innovation
        innov_events = attempt_innovation(region_id, world, rng)
        events.extend(innov_events)

        # Adoption
        adopt_technology(region_id, world)

        # Capability maintenance
        cap_events = maintain_capabilities(region_id, world)
        events.extend(cap_events)

        # Knowledge stock
        update_knowledge_stock(region_id, world)

    # Diffusion (inter-region)
    diffuse_technology(world)

    return events
