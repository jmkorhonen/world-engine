"""
World Engine — Diplomacy & Conflict (v0.4: Wars That Actually Happen)

Fixes from v0.3:
    1. Relations have natural competitive friction (not just trade positive)
    2. Military personnel synced from economy's military employment
    3. Casus belli system with territorial claims
    4. Stronger, more varied tension events
    5. War effects on economy (trade disruption) and legitimacy
    6. Working conquest with territory transfer
    7. Post-war effects (grievances, occupation costs)

War lifecycle:
    Tension → Mobilisation (1 season) → Active Combat → Resolution
    
    Combat: Modified Lanchester. Each season, both sides take casualties
    proportional to the other's strength, modified by tier, terrain, morale.
    War exhaustion accumulates; when it exceeds threshold, side seeks peace.
"""

from __future__ import annotations

import numpy as np

from world_engine.enums import Season, WarPhase, CapabilityDomain, Industry
from world_engine.models.world import WorldState, Event
from world_engine.models.diplomacy import (
    DiplomaticRelation, Grievance, War, WarFront, Alliance
)


# =============================================================================
# Parameters — imported from calibration module
# =============================================================================

from world_engine.calibration import (
    RELATION_TRADE_WEIGHT, RELATION_CULTURE_WEIGHT,
    RELATION_BORDER_FRICTION, RELATION_COMPETITION,
    GRIEVANCE_DECAY_PER_YEAR,
    BORDER_INCIDENT_BASE_PROB, TRADE_DISPUTE_PROB,
    SUCCESSION_INTERFERENCE_PROB,
    WAR_THRESHOLD, WAR_BASE_PROB,
    ATTRITION_RATE, EXHAUSTION_PER_SEASON, PEACE_EXHAUSTION_THRESHOLD,
    CASUS_TERRITORIAL_CLAIM, CASUS_REVENGE,
)


# =============================================================================
# Military sync: economy employment → polity military
# =============================================================================

def sync_military(world: WorldState):
    """Sync polity military from regional employment and capability tiers.
    
    Equipment tier = highest active capability tier across all regions,
    looked up from the capability registry.
    """
    for pid, polity in world.polities.items():
        if not polity.is_active:
            continue

        regions = world.get_regions_of_polity(pid)
        total_soldiers = 0
        avg_food = 0.0
        total_pop = 0
        total_manuf = 0.0

        # Aggregate across regions
        for r in regions:
            total_soldiers += r.economy.industries[Industry.MILITARY.value].employment
            for c in r.population.cohorts:
                avg_food += c.food_adequacy * c.population
                total_pop += c.population
            total_manuf += r.economy.industries[Industry.MANUFACTURING.value].output

        avg_food = avg_food / max(1, total_pop)

        # Find max capability tier per domain across all regions
        max_tiers = {d: 0 for d in CapabilityDomain}
        for r in regions:
            for d in CapabilityDomain:
                tier = r.technology.get_max_tier(d, world.capability_registry)
                if tier > max_tiers[d]:
                    max_tiers[d] = tier

        # Land military
        land = polity.military_forces.get(CapabilityDomain.LAND_MILITARY.value)
        if land:
            land.personnel = total_soldiers
            land.equipment_tier = max_tiers[CapabilityDomain.LAND_MILITARY]
            land.morale = 0.3 + 0.35 * avg_food + 0.35 * polity.legitimacy
            land.morale = max(0.1, min(1.0, land.morale))
            equip_ratio = total_manuf / max(1, total_soldiers * 0.01)
            land.equipment_condition = min(1.0, equip_ratio)
            land.readiness = min(1.0, land.equipment_condition * land.morale)

        # Naval military
        naval = polity.military_forces.get(CapabilityDomain.NAVAL.value)
        if naval:
            coastal_soldiers = sum(
                r.economy.industries[Industry.MILITARY.value].employment
                for r in regions if r.is_coastal
            )
            naval.personnel = coastal_soldiers // 3
            naval.equipment_tier = max_tiers[CapabilityDomain.NAVAL]
            naval.morale = land.morale if land else 0.5
            naval.readiness = land.readiness if land else 0.5

        # Air
        air = polity.military_forces.get(CapabilityDomain.AIR.value)
        if air:
            air.equipment_tier = max_tiers[CapabilityDomain.AIR]
            air.personnel = max(0, total_soldiers // 20)  # Small air corps


# =============================================================================
# Relations update
# =============================================================================

def update_relations(world: WorldState) -> list[Event]:
    """Update bilateral relations with competitive friction."""
    events = []
    active = world.get_active_polities()

    for i, p_a in enumerate(active):
        for p_b in active[i + 1:]:
            rel = world.diplomacy.get_relation(p_a.id, p_b.id)
            if rel is None:
                rel = DiplomaticRelation(polity_a_id=p_a.id, polity_b_id=p_b.id)
                world.diplomacy.set_relation(rel)

            # Positive forces
            trade_vol = _get_bilateral_trade(world, p_a, p_b)
            trade_effect = min(0.15, trade_vol * RELATION_TRADE_WEIGHT)

            state_a = np.array(p_a.state_culture_values)
            state_b = np.array(p_b.state_culture_values)
            culture_dist = float(np.linalg.norm(state_a - state_b))
            culture_sim = max(0, 0.2 - culture_dist * 0.05)

            alliance_bonus = 0.03 if world.diplomacy.are_allied(p_a.id, p_b.id) else 0.0

            # Negative forces
            shared_borders = _count_shared_borders(world, p_a, p_b)
            border_friction = shared_borders * RELATION_BORDER_FRICTION
            competition = RELATION_COMPETITION  # Natural rivalry

            # Power asymmetry creates tension (weaker side fears stronger)
            str_a = sum(p_a.get_military_strength(d) for d in CapabilityDomain)
            str_b = sum(p_b.get_military_strength(d) for d in CapabilityDomain)
            power_ratio = max(str_a, str_b) / max(1, min(str_a, str_b))
            power_tension = 0.005 * min(3, power_ratio)

            # Grievance decay
            for g in rel.grievances:
                g.age_years += 1
            rel.total_grievance = sum(g.current_magnitude for g in rel.grievances)

            # Net change (slow drift)
            positive = trade_effect + culture_sim + alliance_bonus
            negative = border_friction + competition + power_tension + rel.total_grievance * 0.05
            delta = (positive - negative) * 0.15  # Slow drift rate

            rel.relation += delta
            rel.relation = max(-1.0, min(1.0, rel.relation))

            # Store components for debugging
            rel.trade_volume_effect = trade_effect
            rel.cultural_similarity = culture_sim
            rel.border_friction = border_friction

    return events


def _get_bilateral_trade(world, p_a, p_b) -> float:
    """Total trade volume between two polities."""
    a_regions = set(p_a.controlled_region_ids)
    b_regions = set(p_b.controlled_region_ids)
    total = 0.0
    for c in world.connections.values():
        if ((c.region_a_id in a_regions and c.region_b_id in b_regions) or
                (c.region_a_id in b_regions and c.region_b_id in a_regions)):
            total += c.trade_flow_a_to_b + c.trade_flow_b_to_a
    return total


def _count_shared_borders(world, p_a, p_b) -> int:
    """Count edges between the two polities' territories."""
    a_regions = set(p_a.controlled_region_ids)
    b_regions = set(p_b.controlled_region_ids)
    count = 0
    for c in world.connections.values():
        if ((c.region_a_id in a_regions and c.region_b_id in b_regions) or
                (c.region_a_id in b_regions and c.region_b_id in a_regions)):
            count += 1
    return count


# =============================================================================
# Tension events
# =============================================================================

def generate_tension_events(world: WorldState, rng: np.random.Generator) -> list[Event]:
    """Stochastic events that worsen relations between polities."""
    events = []
    active = world.get_active_polities()

    for i, p_a in enumerate(active):
        for p_b in active[i + 1:]:
            rel = world.diplomacy.get_relation(p_a.id, p_b.id)
            if not rel or rel.is_at_war:
                continue

            shared = _count_shared_borders(world, p_a, p_b)

            # Border incident
            if shared > 0:
                mil_pressure = (p_a.military_spending_ratio + p_b.military_spending_ratio)
                prob = BORDER_INCIDENT_BASE_PROB * shared * (0.5 + mil_pressure)
                if rng.random() < prob:
                    damage = rng.uniform(0.08, 0.25)
                    rel.relation -= damage
                    rel.relation = max(-1.0, rel.relation)
                    events.append(Event(
                        year=world.year, season=world.season,
                        category="diplomacy", severity="warning",
                        summary=f"Border clash: {p_a.name} vs {p_b.name} "
                                f"(relations {rel.relation:+.2f})",
                        tags=["border_incident"],
                    ))

            # Trade dispute
            trade = _get_bilateral_trade(world, p_a, p_b)
            if trade > 20 and rng.random() < TRADE_DISPUTE_PROB:
                damage = rng.uniform(0.05, 0.15)
                rel.relation -= damage
                rel.relation = max(-1.0, rel.relation)
                events.append(Event(
                    year=world.year, season=world.season,
                    category="diplomacy", severity="info",
                    summary=f"Trade dispute: {p_a.name} vs {p_b.name}",
                    tags=["trade_dispute"],
                ))

            # Succession interference (low-legitimacy polity is target)
            for p_weak, p_strong in [(p_a, p_b), (p_b, p_a)]:
                if p_weak.legitimacy < 0.3 and shared > 0:
                    if rng.random() < SUCCESSION_INTERFERENCE_PROB:
                        damage = rng.uniform(0.10, 0.30)
                        rel.relation -= damage
                        rel.relation = max(-1.0, rel.relation)
                        rel.grievances.append(Grievance(
                            description=f"{p_strong.name} meddles in {p_weak.name}'s affairs",
                            magnitude=0.15, decay_half_life_years=30.0
                        ))
                        events.append(Event(
                            year=world.year, season=world.season,
                            category="diplomacy", severity="warning",
                            summary=f"{p_strong.name} intervenes in "
                                    f"{p_weak.name}'s succession crisis",
                            tags=["succession_interference"],
                        ))
                        break

    return events


# =============================================================================
# War initiation
# =============================================================================

def check_war_initiation(world: WorldState, rng: np.random.Generator) -> list[Event]:
    """Check if any polity pair goes to war."""
    events = []
    active = world.get_active_polities()

    for i, p_a in enumerate(active):
        for p_b in active[i + 1:]:
            rel = world.diplomacy.get_relation(p_a.id, p_b.id)
            if rel is None or rel.is_at_war:
                continue
            if rel.relation > WAR_THRESHOLD:
                continue

            # Base war probability from hostility
            hostility = abs(WAR_THRESHOLD - rel.relation)
            prob = WAR_BASE_PROB * hostility

            # Power ratio modifier (stronger side more likely to attack)
            str_a = sum(p_a.get_military_strength(d) for d in CapabilityDomain)
            str_b = sum(p_b.get_military_strength(d) for d in CapabilityDomain)
            if str_a + str_b > 0:
                power_ratio = max(str_a, str_b) / max(10, min(str_a, str_b))
                prob *= min(2.0, power_ratio)

            # Casus belli: shared grievances
            if rel.total_grievance > 0.2:
                prob += CASUS_REVENGE

            # Diversionary war (low legitimacy)
            for p in [p_a, p_b]:
                if p.legitimacy < 0.25:
                    prob *= 1.5

            # Militarist culture increases war probability
            for p in [p_a, p_b]:
                militarism = -p.state_culture_values[1]  # Negative = militarist
                if militarism > 0.2:
                    prob *= (1.0 + militarism)

            prob = min(0.30, prob)  # Cap at 30% per year

            if rng.random() < prob:
                # Determine attacker (stronger or more aggressive side)
                if str_a >= str_b:
                    attacker, defender = p_a, p_b
                else:
                    attacker, defender = p_b, p_a

                war = War(
                    id=f"war_{int(world.year)}_{attacker.id}_{defender.id}",
                    name=f"{attacker.name} vs {defender.name} ({int(world.year)})",
                    attacker_polity_ids=[attacker.id],
                    defender_polity_ids=[defender.id],
                    phase=WarPhase.MOBILISATION,
                    start_year=world.year,
                )

                # Create fronts on shared borders
                a_regions = set(attacker.controlled_region_ids)
                d_regions = set(defender.controlled_region_ids)
                for conn in world.connections.values():
                    if ((conn.region_a_id in a_regions and conn.region_b_id in d_regions)
                            or (conn.region_a_id in d_regions and conn.region_b_id in a_regions)):
                        war.fronts.append(WarFront(
                            edge_id=conn.id,
                            attacker_polity_id=attacker.id,
                            defender_polity_id=defender.id,
                            terrain_modifier=conn.terrain_defence_modifier,
                        ))

                if not war.fronts:
                    continue  # No shared border = no war possible

                # Determine war objective (border region of defender)
                for front in war.fronts:
                    conn = world.connections.get(front.edge_id)
                    if conn:
                        for rid in [conn.region_a_id, conn.region_b_id]:
                            if rid in d_regions and rid != defender.capital_region_id:
                                war.objective_territory_ids.append(rid)
                                break

                world.diplomacy.active_wars[war.id] = war
                rel.is_at_war = True
                rel.war_id = war.id
                rel.grievances.append(Grievance(
                    description=f"War of {int(world.year)}",
                    magnitude=0.4, decay_half_life_years=60.0,
                ))

                events.append(Event(
                    year=world.year, season=world.season,
                    category="diplomacy", severity="catastrophe",
                    summary=f"WAR: {attacker.name} attacks {defender.name}!",
                    tags=["war_declaration"],
                    data={"attacker": attacker.id, "defender": defender.id,
                          "attacker_strength": str_a, "defender_strength": str_b},
                ))

                # War boosts attacker's asabiyyah
                attacker.asabiyyah = min(1.0, attacker.asabiyyah + 0.1)

    return events


# =============================================================================
# Combat resolution
# =============================================================================

def resolve_combat(world: WorldState, rng: np.random.Generator) -> list[Event]:
    """Resolve active wars each season."""
    events = []

    for war_id in list(world.diplomacy.active_wars.keys()):
        war = world.diplomacy.active_wars[war_id]
        if war.is_concluded:
            continue

        war.phase_duration_seasons += 1

        # Mobilisation: 1 season
        if war.phase == WarPhase.MOBILISATION:
            if war.phase_duration_seasons >= 1:
                war.phase = WarPhase.ACTIVE_CONFLICT
                war.phase_duration_seasons = 0

                events.append(Event(
                    year=world.year, season=world.season,
                    category="diplomacy", severity="warning",
                    summary=f"War of {int(war.start_year)}: combat begins",
                    tags=["war_combat_start"],
                ))
            continue

        # Active conflict
        if war.phase == WarPhase.ACTIVE_CONFLICT:
            attacker = world.polities.get(war.attacker_polity_ids[0])
            defender = world.polities.get(war.defender_polity_ids[0])
            if not attacker or not defender:
                war.is_concluded = True
                continue

            n_fronts = max(1, len(war.fronts))

            for front in war.fronts:
                a_total = attacker.get_military_strength(CapabilityDomain.LAND_MILITARY)
                d_total = defender.get_military_strength(CapabilityDomain.LAND_MILITARY)
                a_str = a_total / n_fronts
                d_str = d_total / n_fronts

                front.attacker_strength = a_str
                front.defender_strength = d_str

                # Lanchester: casualties proportional to opposing strength
                a_cas = int(d_str * ATTRITION_RATE * front.terrain_modifier
                            * rng.uniform(0.5, 1.5))
                d_cas = int(a_str * ATTRITION_RATE / max(0.5, front.terrain_modifier)
                            * rng.uniform(0.5, 1.5))

                a_cas = min(a_cas, attacker.military_forces.get(
                    CapabilityDomain.LAND_MILITARY.value).personnel // n_fronts)
                d_cas = min(d_cas, defender.military_forces.get(
                    CapabilityDomain.LAND_MILITARY.value).personnel // n_fronts)

                front.attacker_casualties += a_cas
                front.defender_casualties += d_cas

                # Apply casualties
                a_land = attacker.military_forces.get(CapabilityDomain.LAND_MILITARY.value)
                d_land = defender.military_forces.get(CapabilityDomain.LAND_MILITARY.value)
                if a_land:
                    a_land.personnel = max(0, a_land.personnel - a_cas)
                    a_land.morale = max(0.1, a_land.morale - 0.02)
                if d_land:
                    d_land.personnel = max(0, d_land.personnel - d_cas)
                    d_land.morale = max(0.1, d_land.morale - 0.02)

                # Also apply casualties to regional population
                _apply_war_casualties(world, front, a_cas, d_cas, attacker, defender)

            # War exhaustion
            total_cas = war.total_casualties
            war.attacker_exhaustion += EXHAUSTION_PER_SEASON
            war.defender_exhaustion += EXHAUSTION_PER_SEASON

            # Check army destruction
            a_soldiers = attacker.military_forces.get(
                CapabilityDomain.LAND_MILITARY.value).personnel if attacker.military_forces.get(
                    CapabilityDomain.LAND_MILITARY.value) else 0
            d_soldiers = defender.military_forces.get(
                CapabilityDomain.LAND_MILITARY.value).personnel if defender.military_forces.get(
                    CapabilityDomain.LAND_MILITARY.value) else 0

            # Determine if war ends
            if a_soldiers <= 10:
                war.phase = WarPhase.RESOLUTION
                war.victor_side = "defender"
            elif d_soldiers <= 10:
                war.phase = WarPhase.RESOLUTION
                war.victor_side = "attacker"
            elif (war.attacker_exhaustion > PEACE_EXHAUSTION_THRESHOLD
                  and war.defender_exhaustion > PEACE_EXHAUSTION_THRESHOLD):
                war.phase = WarPhase.RESOLUTION
                war.victor_side = None  # Stalemate
            elif war.attacker_exhaustion > PEACE_EXHAUSTION_THRESHOLD:
                war.phase = WarPhase.RESOLUTION
                war.victor_side = "defender"
            elif war.defender_exhaustion > PEACE_EXHAUSTION_THRESHOLD:
                war.phase = WarPhase.RESOLUTION
                war.victor_side = "attacker"

        # Resolution
        if war.phase == WarPhase.RESOLUTION:
            resolve_events = _resolve_war(world, war)
            events.extend(resolve_events)
            world.diplomacy.war_history.append(war)
            del world.diplomacy.active_wars[war_id]

    return events


def _apply_war_casualties(world, front, a_cas, d_cas, attacker, defender):
    """Apply war casualties to regional populations."""
    conn = world.connections.get(front.edge_id)
    if not conn:
        return

    # Find regions on each side of the front
    for rid in [conn.region_a_id, conn.region_b_id]:
        region = world.regions.get(rid)
        if not region:
            continue
        if rid in attacker.controlled_region_ids:
            cas = a_cas
        elif rid in defender.controlled_region_ids:
            cas = d_cas
        else:
            continue

        # Remove casualties from population (primarily unskilled)
        for cohort in region.population.cohorts:
            share = min(cas, cohort.population // 5)  # Don't wipe out cohort
            cohort.population = max(0, cohort.population - share)
            cas -= share
            if cas <= 0:
                break
        region.population.recompute_aggregates()
        region.population.war_casualties_this_season += a_cas + d_cas


def _resolve_war(world: WorldState, war: War) -> list[Event]:
    """Resolve a concluded war: territory transfer, legitimacy effects."""
    events = []
    war.is_concluded = True
    war.end_year = world.year

    attacker = world.polities.get(war.attacker_polity_ids[0])
    defender = world.polities.get(war.defender_polity_ids[0])

    # Update relations
    for a_id in war.attacker_polity_ids:
        for d_id in war.defender_polity_ids:
            rel = world.diplomacy.get_relation(a_id, d_id)
            if rel:
                rel.is_at_war = False
                rel.war_id = None
                rel.relation = max(-1.0, rel.relation - 0.3)

    victor_name = "Stalemate"

    # Territory transfer on victory
    if war.victor_side and attacker and defender:
        if war.victor_side == "attacker":
            victor, loser = attacker, defender
        else:
            victor, loser = defender, attacker

        victor_name = victor.name

        # Victory legitimacy boost
        victor.legitimacy = min(1.0, victor.legitimacy + 0.15)
        victor.asabiyyah = min(1.0, victor.asabiyyah + 0.10)

        # Defeat legitimacy drain
        loser.legitimacy = max(0.0, loser.legitimacy - 0.20)
        loser.asabiyyah = max(0.05, loser.asabiyyah - 0.10)

        # Transfer territory: objective regions or border regions
        transferred = False
        target_regions = war.objective_territory_ids if war.objective_territory_ids else []

        for rid in target_regions:
            if rid in loser.controlled_region_ids and rid != loser.capital_region_id:
                from world_engine.simulation.polity import transfer_region
                evt = transfer_region(world, rid, loser.id, victor.id)
                events.append(evt)
                transferred = True
                break

        if not transferred and loser.controlled_region_ids:
            # Take any border region
            for front in war.fronts:
                conn = world.connections.get(front.edge_id)
                if not conn:
                    continue
                for rid in [conn.region_a_id, conn.region_b_id]:
                    if (rid in loser.controlled_region_ids
                            and rid != loser.capital_region_id):
                        from world_engine.simulation.polity import transfer_region
                        evt = transfer_region(world, rid, loser.id, victor.id)
                        events.append(evt)
                        transferred = True
                        break
                if transferred:
                    break

    duration = int(war.end_year - war.start_year)
    events.append(Event(
        year=world.year, season=world.season,
        category="diplomacy", severity="crisis",
        summary=f"WAR ENDED: {war.name} — {victor_name} "
                f"({duration}y, {war.total_casualties} casualties)",
        tags=["war_ended"],
        data={"victor": war.victor_side, "casualties": war.total_casualties,
              "duration_years": duration},
    ))

    return events


# =============================================================================
# War effects on economy
# =============================================================================

def apply_war_effects(world: WorldState) -> list[Event]:
    """Apply ongoing war effects: trade disruption on contested edges."""
    events = []

    # Mark edges as blockaded if they connect warring polities
    for war in world.diplomacy.active_wars.values():
        if war.phase != WarPhase.ACTIVE_CONFLICT:
            continue
        for front in war.fronts:
            conn = world.connections.get(front.edge_id)
            if conn:
                conn.is_blockaded = True

    # Clear blockades on peaceful edges
    active_front_edges = set()
    for war in world.diplomacy.active_wars.values():
        for front in war.fronts:
            active_front_edges.add(front.edge_id)

    for conn in world.connections.values():
        if conn.id not in active_front_edges:
            conn.is_blockaded = False

    return events


# =============================================================================
# Main ticks
# =============================================================================

def tick_diplomacy_seasonal(world: WorldState, rng: np.random.Generator) -> list[Event]:
    """Seasonal: sync military, apply war effects, resolve combat."""
    events = []
    sync_military(world)
    events.extend(apply_war_effects(world))
    events.extend(resolve_combat(world, rng))
    return events


def tick_diplomacy_annual(world: WorldState, rng: np.random.Generator) -> list[Event]:
    """Annual: update relations, tension events, war initiation."""
    events = []
    events.extend(update_relations(world))
    events.extend(generate_tension_events(world, rng))
    events.extend(check_war_initiation(world, rng))
    return events
