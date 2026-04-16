"""
World Engine — Faction Agency (WP3)

Feedback loops from faction state → polity & diplomacy.

WP2 gave factions persistent identity and computed properties (radicalism,
organisation, demands_*). WP3 makes those properties actually *matter*:
factions now influence legitimacy, state culture, diplomatic relations, and
can trigger independent secession events.

Four feedback loops:

    1. Legitimacy feedback
       Factions that support the government boost legitimacy;
       opposition factions drain it. Scaled by pop_share × organisation.

    2. Elite capture of state culture
       Highly organised elite-led factions slowly drag
       polity.state_culture_values toward their platform.

    3. War / peace pressure on diplomacy
       Net war-demand across factions biases the polity's bilateral
       relations. Warlike populations push toward conflict; pacifist
       populations push toward reconciliation.

    4. Faction-driven secession
       When a regionally-concentrated faction has demands_secession=True,
       high organisation, and the polity is weak, it can declare
       independence. Distinct from the existing cultural-distance
       secession path — this one is identity-driven.

All four live here. `apply_faction_feedback(world, rng)` is the single
entry point, called at the end of `tick_culture_v2`.

Scope note:
    Existing `check_rebellion` and `check_secession` in simulation/polity.py
    are NOT removed. Both paths can co-exist. In practice they trigger under
    overlapping but not identical conditions; having multiple fragmentation
    mechanisms is historically realistic.
"""

from __future__ import annotations

import numpy as np

from world_engine.enums import Season, CulturalAxis, NUM_CULTURAL_AXES, SkillLevel
from world_engine.models.world import WorldState, Event
from world_engine.models.polity import Polity


# =============================================================================
# Parameters
# =============================================================================

# --- Legitimacy feedback ---
# Factions influence legitimacy asymmetrically: active opposition drains
# meaningfully, passive/default support barely boosts. The "silent majority"
# principle — absence of opposition doesn't actively strengthen a ruler.
# Rationale: with one-faction-per-region common, unchecked boost pegs
# legitimacy at 1.0 and suppresses all rebellion dynamics.
K_LEGIT_FACTION = 0.10
# Radicals (high-radicalism opposition) drain legitimacy more aggressively.
RADICAL_OPPOSITION_BONUS = 0.5   # Contribution multiplier when radicalism > 0.7
# Asymmetric per-tick caps: drains can be substantial, boosts are small.
LEGIT_FEEDBACK_MAX_DRAIN = 0.08   # per year
LEGIT_FEEDBACK_MAX_BOOST = 0.01   # per year

# --- Elite capture ---
# Per-year fraction of platform-vs-state-culture gap closed by the dominant
# elite faction. Bigger than the WP1 institutional attractor because it's
# one-directional (faction → state) rather than both.
K_ELITE_CAPTURE = 0.03
ELITE_CAPTURE_SCORE_THRESHOLD = 0.5  # organisation × cohesion above this

# --- War / peace pressure ---
# Per-year relation shift caused by net faction demand.
# Max relation range is typically [-1, 1], so K=0.05 gives up to ±0.025/yr
# on a single bilateral pair from full war-demand.
K_WAR_PRESSURE = 0.05

# --- Faction-driven secession ---
# Conditions: demands_secession + organisation + polity weakness.
# These are deliberately lenient compared to the existing check_secession,
# because factions already encode identity+radicalism constraints.
SECESSION_ORG_THRESHOLD = 0.5
SECESSION_LEGITIMACY_CEIL = 0.45  # Secession possible below this legitimacy
SECESSION_FACTION_POP_SHARE = 0.40  # Faction must be ≥ 40% of region pop
SECESSION_BASE_PROB = 0.20  # Per-year probability when all conditions hit


# =============================================================================
# Helpers
# =============================================================================

def _polity_total_population(world: WorldState, polity_id: str) -> int:
    return sum(
        r.population.total_population
        for r in world.get_regions_of_polity(polity_id)
    )


# =============================================================================
# 1. Legitimacy feedback
# =============================================================================

def _apply_legitimacy_feedback(world: WorldState) -> list[Event]:
    """Apply net faction support/opposition as a legitimacy adjustment."""
    events: list[Event] = []
    for polity_id, polity in world.polities.items():
        if not polity.is_active:
            continue
        pop_total = _polity_total_population(world, polity_id)
        if pop_total <= 0:
            continue

        contribution = 0.0
        for region in world.get_regions_of_polity(polity_id):
            for f in region.culture.factions.values():
                if not f.is_active:
                    continue
                pop_share = f.total_population / pop_total
                sign = 1.0 if f.supports_current_government else -1.0
                weight = pop_share * f.organisation
                if sign < 0 and f.radicalism > 0.7:
                    weight *= (1.0 + RADICAL_OPPOSITION_BONUS)
                contribution += sign * weight

        delta = contribution * K_LEGIT_FACTION
        # Asymmetric clamp: active opposition can drain hard, passive support
        # only gives a minor boost — prevents legitimacy from pegging at 1.0
        # just because factions default to "supports government".
        delta = float(np.clip(delta, -LEGIT_FEEDBACK_MAX_DRAIN, LEGIT_FEEDBACK_MAX_BOOST))
        polity.legitimacy = float(np.clip(polity.legitimacy + delta, 0.0, 1.0))

        # Emit event only for meaningful drains (boost side is always tiny now)
        if delta < -0.02:
            events.append(Event(
                year=int(world.year), season=world.season,
                category="polity",
                severity="warning",
                polity_id=polity_id,
                summary=(
                    f"{polity.name}: legitimacy drained by {abs(delta):.3f} "
                    f"from faction opposition "
                    f"(net contribution={contribution:+.2f})"
                ),
                tags=["faction_legitimacy_feedback"],
                data={"delta": float(delta), "contribution": float(contribution)},
            ))
    return events


# =============================================================================
# 2. Elite capture of state culture
# =============================================================================

def _apply_elite_capture(world: WorldState) -> list[Event]:
    """Dominant elite-led faction drags polity.state_culture_values toward its platform."""
    events: list[Event] = []
    for polity_id, polity in world.polities.items():
        if not polity.is_active:
            continue

        best_faction = None
        best_score = 0.0
        best_region_id = None
        for region in world.get_regions_of_polity(polity_id):
            for f in region.culture.factions.values():
                if not f.is_active or not f.has_elite_leadership:
                    continue
                score = f.organisation * f.cohesion
                if score > best_score:
                    best_score = score
                    best_faction = f
                    best_region_id = region.id

        if best_faction is None or best_score < ELITE_CAPTURE_SCORE_THRESHOLD:
            continue

        # Drag state_culture_values toward the faction platform.
        # Rate scales with score so only very organised factions bite.
        rate = K_ELITE_CAPTURE * best_score
        max_move_per_axis = 0.0
        for a in range(NUM_CULTURAL_AXES):
            diff = best_faction.platform[a] - polity.state_culture_values[a]
            move = diff * rate
            polity.state_culture_values[a] = float(np.clip(
                polity.state_culture_values[a] + move, -1.0, 1.0
            ))
            max_move_per_axis = max(max_move_per_axis, abs(move))

        # Emit event for observable shifts. The elite capture mechanism
        # applies small moves every year; we only log when a cumulative
        # single-tick move becomes perceptible.
        if max_move_per_axis > 0.005:
            events.append(Event(
                year=int(world.year), season=world.season,
                category="polity", severity="info",
                polity_id=polity_id, region_id=best_region_id,
                summary=(
                    f"{polity.name}: elite faction {best_faction.id} "
                    f"shapes state culture "
                    f"(score={best_score:.2f}, max Δ={max_move_per_axis:.3f})"
                ),
                tags=["elite_cultural_capture"],
                data={"faction_id": best_faction.id,
                      "score": float(best_score),
                      "new_state_culture": list(polity.state_culture_values)},
            ))
    return events


# =============================================================================
# 3. War / peace pressure on bilateral relations
# =============================================================================

def _compute_polity_war_pressure(world: WorldState, polity_id: str) -> float:
    """Net war pressure: +ve = warlike population, -ve = pacifist population.

    Aggregated as Σ factions (pop_share × organisation × {+1 if demands_war,
    -1 if demands_peace, 0 otherwise}).
    """
    pop_total = _polity_total_population(world, polity_id)
    if pop_total <= 0:
        return 0.0

    net = 0.0
    for region in world.get_regions_of_polity(polity_id):
        for f in region.culture.factions.values():
            if not f.is_active:
                continue
            if f.demands_war:
                sign = 1.0
            elif f.demands_peace:
                sign = -1.0
            else:
                continue
            net += sign * (f.total_population / pop_total) * f.organisation
    return float(np.clip(net, -1.0, 1.0))


def _apply_war_pressure(world: WorldState) -> list[Event]:
    """Bias bilateral relations by both polities' net war pressure.

    If both parties are warlike, relations tend downward; if both pacifist,
    upward; mixed, small net effect. Applied to the `.relation` field that
    the existing diplomacy tick already reads.
    """
    events: list[Event] = []
    # Cache per polity
    pressures = {
        pid: _compute_polity_war_pressure(world, pid)
        for pid in world.polities
        if world.polities[pid].is_active
    }

    # Store on world for observability / downstream consumers
    world._faction_war_pressure = pressures  # type: ignore[attr-defined]

    relations = world.diplomacy.relations
    for key, rel in list(relations.items()):
        pa = pressures.get(rel.polity_a_id, 0.0)
        pb = pressures.get(rel.polity_b_id, 0.0)
        # Each side's pressure contributes to relation drift.
        # Warlike A (+) pulls relation down; pacifist A (-) pulls relation up.
        combined = -(pa + pb) / 2.0
        delta = combined * K_WAR_PRESSURE
        rel.relation = float(np.clip(rel.relation + delta, -1.0, 1.0))

    # Diagnostic event for polities with strong pressure
    for pid, p in pressures.items():
        if abs(p) > 0.35:
            polity = world.polities[pid]
            events.append(Event(
                year=int(world.year), season=world.season,
                category="polity", severity="info",
                polity_id=pid,
                summary=(
                    f"{polity.name}: strong "
                    f"{'warlike' if p > 0 else 'pacifist'} "
                    f"pressure from populace (net={p:+.2f})"
                ),
                tags=["faction_war_pressure"],
                data={"pressure": float(p)},
            ))
    return events


# =============================================================================
# 4. Faction-driven secession
# =============================================================================

def _check_faction_secession(
    world: WorldState, rng: np.random.Generator
) -> list[Event]:
    """Identity-driven secession when a secessionist faction dominates a region."""
    events: list[Event] = []

    # Snapshot to avoid mutating while iterating
    polity_ids = list(world.polities.keys())
    for polity_id in polity_ids:
        polity = world.polities.get(polity_id)
        if polity is None or not polity.is_active:
            continue
        if polity.legitimacy > SECESSION_LEGITIMACY_CEIL:
            continue
        if len(polity.controlled_region_ids) <= 1:
            continue  # Can't secede the last region

        for region in list(world.get_regions_of_polity(polity_id)):
            if region.id == polity.capital_region_id:
                continue

            # Find a qualifying secessionist faction
            qualifying = None
            for f in region.culture.factions.values():
                if (f.is_active and f.demands_secession
                        and f.organisation >= SECESSION_ORG_THRESHOLD):
                    pop_share_of_region = (
                        f.total_population / max(1, region.population.total_population)
                    )
                    if pop_share_of_region >= SECESSION_FACTION_POP_SHARE:
                        qualifying = f
                        break
            if qualifying is None:
                continue

            # Probability scales with organisation and legitimacy gap
            legit_gap = SECESSION_LEGITIMACY_CEIL - polity.legitimacy
            prob = SECESSION_BASE_PROB * qualifying.organisation * (0.5 + legit_gap)
            if rng.random() > prob:
                continue

            # --- SECESSION FIRES ---
            new_id = f"secede_{region.id}_y{int(world.year)}"
            new_polity = Polity(
                id=new_id,
                name=(
                    f"Free {qualifying.primary_identity_value} of {region.name}"
                    if qualifying.primary_identity_value
                    else f"Free {region.name}"
                ),
                controlled_region_ids=[region.id],
                capital_region_id=region.id,
                # Governance inherits revolutionary posture from faction
                governance=[0.35, 0.55, 0.65],
                institutional_quality=0.40,
                legitimacy=0.65,      # High initial mandate from the movement
                asabiyyah=0.65,       # Strong in-group solidarity at secession
                tax_rate=0.10,
                tax_efficiency=0.40,
                state_culture_values=list(qualifying.platform),
                state_religion=(
                    qualifying.primary_identity_value
                    if qualifying.primary_identity_type == "religious" else ""
                ),
            )
            world.polities[new_id] = new_polity

            polity.controlled_region_ids.remove(region.id)
            region.polity_id = new_id
            region.is_uncontrolled = False

            events.append(Event(
                year=int(world.year), season=world.season,
                category="polity", severity="catastrophe",
                polity_id=polity_id, region_id=region.id,
                summary=(
                    f"SECESSION: {region.name} breaks away from "
                    f"{polity.name} as {new_polity.name} "
                    f"(faction {qualifying.id} org={qualifying.organisation:.2f}, "
                    f"rad={qualifying.radicalism:.2f})"
                ),
                tags=["faction_secession", "polity_formed"],
                data={
                    "new_polity": new_id,
                    "parent_polity": polity_id,
                    "faction_id": qualifying.id,
                    "identity": (qualifying.primary_identity_type,
                                 qualifying.primary_identity_value),
                },
            ))

            # Grievance between old and new polity
            from world_engine.models.diplomacy import DiplomaticRelation, Grievance
            rel = DiplomaticRelation(
                polity_a_id=polity_id, polity_b_id=new_id,
                relation=-0.6,
            )
            rel.grievances.append(Grievance(
                description=f"Secession of {region.name}",
                magnitude=0.7,
            ))
            world.diplomacy.relations[(polity_id, new_id)] = rel

    return events


# =============================================================================
# Main entry point
# =============================================================================

def apply_faction_feedback(
    world: WorldState, rng: np.random.Generator,
) -> list[Event]:
    """Run all four WP3 agency mechanisms. Call from tick_culture_v2.

    Order matters slightly:
        1. Legitimacy feedback — feeds into whether secession can trigger
        2. Elite capture — changes state_culture, which recomputes radicalism
           next tick (not this one; fine)
        3. War pressure — applied to relations
        4. Secession — uses freshly-updated legitimacy
    """
    events: list[Event] = []
    events.extend(_apply_legitimacy_feedback(world))
    events.extend(_apply_elite_capture(world))
    events.extend(_apply_war_pressure(world))
    events.extend(_check_faction_secession(world, rng))
    return events
