"""
World Engine — Faction Dynamics (WP2)

Persistent factions with computed properties and lifecycle.

Replaces the v1 `detect_factions()` which wipes and rebuilds factions every
tick. Under WP2 factions have stable identities across ticks, accumulate age,
gain/lose organisation, and go through lifecycle events (split/merge/dissolve).

Scope (WP2):
    - Persistence (member-overlap + platform-distance matching)
    - Identity-aware clustering (design §6.5: AND condition)
    - Computed properties: radicalism, organisation, demands_*, cohesion
    - Lifecycle: split (low cohesion), merge (close platforms), dissolve (tiny)

Out of scope (WP3):
    - Feedback onto legitimacy, diplomacy, state culture, secession
      Factions here *carry* computed properties; nothing downstream reads them yet.

Wiring: `culture_v2.tick_culture_v2` imports and calls `update_factions_v2`
in place of the v1 `detect_factions`.
"""

from __future__ import annotations

import math
import numpy as np
from collections import defaultdict

from world_engine.enums import Season, CulturalAxis, NUM_CULTURAL_AXES, SkillLevel
from world_engine.models.world import WorldState, Event
from world_engine.models.culture import CulturalTraits, Faction, CultureState
from world_engine.models.region import Region


# =============================================================================
# Parameters
# =============================================================================

# --- Clustering ---
FACTION_MAX_INTERNAL_DISTANCE = 0.8      # Same as v1; max cultural distance within a faction
FACTION_MIN_POPULATION_FRACTION = 0.05   # Min regional pop share to be a faction
FACTION_MIN_COHORTS = 2                  # Min cohort count

# When a cohort's identity is salient, require identity match to join the
# same faction (design §6.5 AND condition). Below this salience, identity
# doesn't matter for clustering.
IDENTITY_MATCH_SALIENCE_THRESHOLD = 0.4

# --- Persistence / matching ---
# Match a candidate cluster to an existing faction if they share ≥ this
# fraction of members (intersection over union of member cohort IDs).
MEMBER_OVERLAP_MATCH_THRESHOLD = 0.35
# Fallback: if no member-overlap match, match by platform distance ≤ this.
PLATFORM_DISTANCE_MATCH_THRESHOLD = 0.5

# --- Computed properties ---
# Reference distance for normalising radicalism: 2.0 means platforms
# half a hypercube-diameter away score ~1.0 radical.
RADICALISM_REFERENCE_DISTANCE = 2.0

# Organisation dynamics
ORG_GROWTH_RATE = 0.06                   # Per year, toward asymptotic target
ORG_ELITE_BONUS = 0.30                   # Target ceiling boost when elite-led
ORG_COHESION_WEIGHT = 0.40               # How much cohesion contributes to target
ORG_AGE_HALF_LIFE = 30.0                 # Years for age-based maturation to half

# Demand thresholds (platform values interpreted as demands)
DEMAND_AXIS_THRESHOLD = 0.5              # |platform[axis]| above this = strong preference
RADICALISM_REFORM_THRESHOLD = 0.30       # Below this → not radical enough to "demand reform"
RADICALISM_SECESSION_THRESHOLD = 0.55    # Radicalism required for secessionism
SECESSION_REGIONAL_CONCENTRATION = 0.55  # And share of faction in one region above this
SUPPORT_GOVERNMENT_RADICALISM_CEIL = 0.25  # Factions below this radicalism support the government

# --- Lifecycle ---
SPLIT_COHESION_THRESHOLD = 0.30          # Below this cohesion, try to split
SPLIT_MIN_GROUP_POP_FRACTION = 0.02      # Splinter group can be smaller than full-faction minimum
MERGE_PLATFORM_DISTANCE = 0.4            # Close-enough platforms for merge candidate
MERGE_REQUIRES_IDENTITY_MATCH = True     # Only merge if identities match
DISSOLVE_MIN_POP_FRACTION_OF_PEAK = 0.20 # Dissolve if pop drops to 20% of peak
DISSOLVE_MIN_ABSOLUTE_COHORTS = 1        # Dissolve if fewer than this cohort count


# =============================================================================
# Utilities
# =============================================================================

def _cluster_centroid(cohorts, culture: CultureState) -> list[float]:
    """Mean cultural trait vector across a set of cohorts."""
    vecs = [
        culture.cultural_traits[c.cultural_traits_id].values
        for c in cohorts
        if c.cultural_traits_id in culture.cultural_traits
    ]
    if not vecs:
        return [0.0] * NUM_CULTURAL_AXES
    return [float(v) for v in np.mean(vecs, axis=0)]


def _cluster_cohesion(cohorts, culture: CultureState, centroid) -> float:
    """Cohesion = 1 - mean_distance_to_centroid / max_internal_distance.

    Clamped to [0, 1]. High cohesion = tightly grouped.
    """
    if not cohorts:
        return 0.0
    centroid_arr = np.array(centroid)
    dists = []
    for c in cohorts:
        if c.cultural_traits_id in culture.cultural_traits:
            vec = np.array(culture.cultural_traits[c.cultural_traits_id].values)
            dists.append(float(np.linalg.norm(vec - centroid_arr)))
    if not dists:
        return 0.0
    mean_d = float(np.mean(dists))
    return float(np.clip(1.0 - mean_d / FACTION_MAX_INTERNAL_DISTANCE, 0.0, 1.0))


def _regional_concentration(member_regions, region_populations) -> float:
    """Herfindahl-style concentration: fraction in the largest region."""
    if not member_regions:
        return 1.0
    pops = [region_populations.get(r, 0) for r in set(member_regions)]
    total = sum(pops)
    if total <= 0:
        return 1.0
    return max(pops) / total


# =============================================================================
# Identity-aware cluster seeding within a region
# =============================================================================

def _build_candidate_clusters(region: Region) -> list[dict]:
    """Scan cohorts in a region and build candidate clusters.

    Returns list of dicts: {cohorts, centroid, cohesion, identity_sig}

    Clustering rule (identity-aware):
        Seed on each unassigned cohort. Include another cohort in the
        cluster if:
            - cultural distance below FACTION_MAX_INTERNAL_DISTANCE, AND
            - if either cohort's identity salience is above the threshold,
              their shared-identity fraction must be ≥ 0.5
              (design §6.5 AND condition)
    """
    culture = region.culture
    pop = region.population
    if len(pop.cohorts) < FACTION_MIN_COHORTS:
        return []

    min_pop = pop.total_population * FACTION_MIN_POPULATION_FRACTION

    # Map trait_id → cohort for quick lookup
    trait_to_cohort = {}
    for c in pop.cohorts:
        if c.cultural_traits_id in culture.cultural_traits:
            trait_to_cohort[c.cultural_traits_id] = c

    assigned = set()
    clusters = []

    for seed_tid, seed_cohort in trait_to_cohort.items():
        if seed_tid in assigned:
            continue
        seed_traits = culture.cultural_traits[seed_tid]
        seed_identity = culture.identities.get(seed_cohort.identity_id)

        cluster_cohorts = [seed_cohort]
        cluster_pop = seed_cohort.population

        for tid, cohort in trait_to_cohort.items():
            if tid == seed_tid or tid in assigned:
                continue
            traits = culture.cultural_traits[tid]
            dist = seed_traits.distance_to(traits)
            if dist >= FACTION_MAX_INTERNAL_DISTANCE:
                continue

            # Identity check
            other_identity = culture.identities.get(cohort.identity_id)
            identity_matters = (
                (seed_identity and seed_identity.salience >= IDENTITY_MATCH_SALIENCE_THRESHOLD)
                or (other_identity and other_identity.salience >= IDENTITY_MATCH_SALIENCE_THRESHOLD)
            )
            if identity_matters and seed_identity and other_identity:
                if seed_identity.shares_identity(other_identity) < 0.5:
                    continue

            cluster_cohorts.append(cohort)
            cluster_pop += cohort.population

        if cluster_pop >= min_pop and len(cluster_cohorts) >= FACTION_MIN_COHORTS:
            centroid = _cluster_centroid(cluster_cohorts, culture)
            cohesion = _cluster_cohesion(cluster_cohorts, culture, centroid)
            identity_sig = _cluster_identity_signature(cluster_cohorts, culture)
            clusters.append(dict(
                cohorts=cluster_cohorts,
                centroid=centroid,
                cohesion=cohesion,
                identity_sig=identity_sig,
                region_id=region.id,
                total_population=cluster_pop,
            ))
            for c in cluster_cohorts:
                assigned.add(c.cultural_traits_id)

    return clusters


def _cluster_identity_signature(cohorts, culture: CultureState) -> tuple[str, str]:
    """Majority (identity_type, identity_value) in a cluster.

    Returns ("ethnic" | "religious" | "ideological", value) pair.
    """
    # Majority ethnic group, weighted by population
    ethnic_weight = defaultdict(int)
    religious_weight = defaultdict(int)
    for c in cohorts:
        ident = culture.identities.get(c.identity_id)
        if ident:
            if ident.ethnic_group:
                ethnic_weight[ident.ethnic_group] += c.population
            if ident.religious_tradition:
                religious_weight[ident.religious_tradition] += c.population
    if ethnic_weight:
        top_e, ew = max(ethnic_weight.items(), key=lambda kv: kv[1])
        total = sum(ethnic_weight.values())
        if total and ew / total > 0.6:
            return ("ethnic", top_e)
    if religious_weight:
        top_r, rw = max(religious_weight.items(), key=lambda kv: kv[1])
        total = sum(religious_weight.values())
        if total and rw / total > 0.6:
            return ("religious", top_r)
    return ("ideological", "")


# =============================================================================
# Persistence: match candidate clusters to existing factions
# =============================================================================

def _match_cluster_to_faction(
    cluster: dict,
    existing_factions: dict[str, Faction],
) -> str | None:
    """Find the best existing-faction match for a candidate cluster.

    Primary: Jaccard overlap of member cohort IDs ≥ threshold.
    Fallback: platform distance ≤ threshold (and identity compatible).
    """
    cluster_member_ids = set(c.id for c in cluster["cohorts"])

    # Primary match: member overlap
    best_overlap = 0.0
    best_id = None
    for fid, faction in existing_factions.items():
        if not faction.is_active:
            continue
        existing_ids = set(faction.member_cohort_ids)
        if not existing_ids:
            continue
        overlap = len(cluster_member_ids & existing_ids) / len(
            cluster_member_ids | existing_ids
        )
        if overlap > best_overlap and overlap >= MEMBER_OVERLAP_MATCH_THRESHOLD:
            best_overlap = overlap
            best_id = fid

    if best_id is not None:
        return best_id

    # Fallback: platform distance with compatible identity
    cluster_platform = np.array(cluster["centroid"])
    cluster_id_type, cluster_id_val = cluster["identity_sig"]

    best_dist = PLATFORM_DISTANCE_MATCH_THRESHOLD
    for fid, faction in existing_factions.items():
        if not faction.is_active:
            continue
        # Identity compatibility check
        if (faction.primary_identity_type and cluster_id_type
                and faction.primary_identity_type != cluster_id_type):
            continue
        if (faction.primary_identity_value and cluster_id_val
                and faction.primary_identity_value != cluster_id_val):
            continue
        dist = float(np.linalg.norm(cluster_platform - np.array(faction.platform)))
        if dist < best_dist:
            best_dist = dist
            best_id = fid

    return best_id


# =============================================================================
# Computed properties
# =============================================================================

def _compute_radicalism(faction: Faction, polity_state_culture: list[float]) -> float:
    """Normalised distance between faction platform and polity state culture."""
    d = float(np.linalg.norm(
        np.array(faction.platform) - np.array(polity_state_culture)
    ))
    return float(np.clip(d / RADICALISM_REFERENCE_DISTANCE, 0.0, 1.0))


def _update_organisation(faction: Faction, dt_years: float = 1.0):
    """Update faction organisation toward an age/cohesion-based target.

    target = (1 - exp(-age / half_life)) * (base + cohesion_weight * cohesion
                                             + elite_bonus if elite-led)
    """
    age_factor = 1.0 - math.exp(-faction.age_years / ORG_AGE_HALF_LIFE)
    ceiling = 0.5 + ORG_COHESION_WEIGHT * faction.cohesion
    if faction.has_elite_leadership:
        ceiling += ORG_ELITE_BONUS
    ceiling = min(1.0, ceiling)
    target = age_factor * ceiling
    faction.organisation += (target - faction.organisation) * ORG_GROWTH_RATE * dt_years
    faction.organisation = float(np.clip(faction.organisation, 0.0, 1.0))


def _update_demands(faction: Faction):
    """Set boolean demand flags from platform and radicalism.

    Axis conventions (CulturalAxis enum):
        0: TRADITIONALISM_REFORMISM — positive = reformism
        1: MILITARISM_PACIFISM       — positive = pacifism
        2: COLLECTIVISM_INDIVIDUALISM — positive = individualism
        3: INSULARITY_COSMOPOLITANISM — positive = cosmopolitanism
    """
    plat = faction.platform

    faction.demands_reform = (
        plat[0] > DEMAND_AXIS_THRESHOLD
        and faction.radicalism >= RADICALISM_REFORM_THRESHOLD
    )
    faction.demands_war = plat[1] < -DEMAND_AXIS_THRESHOLD
    faction.demands_peace = plat[1] > DEMAND_AXIS_THRESHOLD
    # Secession demand is set in update_factions_v2 (needs regional info)
    faction.supports_current_government = (
        faction.radicalism < SUPPORT_GOVERNMENT_RADICALISM_CEIL
    )


# =============================================================================
# Lifecycle: split / merge / dissolve
# =============================================================================

def _try_split(
    faction: Faction,
    region: Region,
    world_year: int,
    season: Season,
) -> tuple[list[Faction], list[Event]]:
    """Split a low-cohesion faction into two by largest internal divide.

    Returns (new_factions_excluding_original, events). If no split occurs,
    returns ([], []).
    """
    culture = region.culture
    # Gather current members (only those still in cluster assignment)
    members = [
        c for c in region.population.cohorts
        if c.faction_id == faction.id
        and c.cultural_traits_id in culture.cultural_traits
    ]
    if len(members) < 3:  # Need at least 3 for a meaningful 2+1 split
        return [], []

    # Find the two most distant members as split seeds
    max_dist = 0.0
    seed_a, seed_b = None, None
    for i, a in enumerate(members):
        ta = culture.cultural_traits[a.cultural_traits_id]
        for b in members[i + 1:]:
            tb = culture.cultural_traits[b.cultural_traits_id]
            d = ta.distance_to(tb)
            if d > max_dist:
                max_dist = d
                seed_a, seed_b = a, b
    if seed_a is None or max_dist < 0.5:
        return [], []

    # Assign each member to the nearer seed
    group_a, group_b = [], []
    ta = culture.cultural_traits[seed_a.cultural_traits_id]
    tb = culture.cultural_traits[seed_b.cultural_traits_id]
    for m in members:
        tm = culture.cultural_traits[m.cultural_traits_id]
        if tm.distance_to(ta) <= tm.distance_to(tb):
            group_a.append(m)
        else:
            group_b.append(m)

    pop_total = region.population.total_population
    min_pop = pop_total * SPLIT_MIN_GROUP_POP_FRACTION
    pop_a = sum(c.population for c in group_a)
    pop_b = sum(c.population for c in group_b)
    if pop_a < min_pop or pop_b < min_pop:
        return [], []  # Too imbalanced, abort

    # Keep original faction as group A, spawn new faction for group B.
    centroid_a = _cluster_centroid(group_a, culture)
    centroid_b = _cluster_centroid(group_b, culture)
    faction.member_cohort_ids = [c.id for c in group_a]
    faction.total_population = pop_a
    faction.platform = centroid_a
    faction.cohesion = _cluster_cohesion(group_a, culture, centroid_a)

    new_id = f"{faction.id}_split_{world_year}"
    new_faction = Faction(
        id=new_id,
        name=f"{faction.name or faction.id} (splinter)",
        member_cohort_ids=[c.id for c in group_b],
        total_population=pop_b,
        platform=centroid_b,
        cohesion=_cluster_cohesion(group_b, culture, centroid_b),
        has_elite_leadership=any(c.skill_level == SkillLevel.ELITE for c in group_b),
        primary_identity_type=faction.primary_identity_type,
        primary_identity_value=faction.primary_identity_value,
        age_years=0.0,
        is_active=True,
    )
    for c in group_b:
        c.faction_id = new_id

    events = [Event(
        year=world_year, season=season,
        category="culture", severity="warning",
        region_id=region.id,
        summary=(f"Faction split in {region.name}: "
                 f"{faction.id} → {faction.id} + {new_id} "
                 f"(cohesion had dropped to {faction.cohesion:.2f})"),
        tags=["faction_split"],
        data={"parent": faction.id, "child": new_id,
              "pop_a": pop_a, "pop_b": pop_b},
    )]
    return [new_faction], events


def _try_merge_pair(
    faction_a: Faction, faction_b: Faction,
    region: Region, world_year: int, season: Season,
) -> Event | None:
    """Merge faction_b into faction_a (larger absorbs smaller)."""
    culture = region.culture

    # Transfer members
    for c in region.population.cohorts:
        if c.faction_id == faction_b.id:
            c.faction_id = faction_a.id

    # Recompute platform/cohesion/pop
    new_members = [c for c in region.population.cohorts
                   if c.faction_id == faction_a.id]
    faction_a.member_cohort_ids = [c.id for c in new_members]
    faction_a.total_population = sum(c.population for c in new_members)
    faction_a.platform = _cluster_centroid(new_members, culture)
    faction_a.cohesion = _cluster_cohesion(new_members, culture, faction_a.platform)
    faction_a.has_elite_leadership = (
        faction_a.has_elite_leadership or faction_b.has_elite_leadership
    )

    faction_b.is_active = False  # Marked for removal by caller

    return Event(
        year=world_year, season=season,
        category="culture", severity="info",
        region_id=region.id,
        summary=(f"Faction merger in {region.name}: "
                 f"{faction_b.id} absorbed into {faction_a.id}"),
        tags=["faction_merge"],
        data={"absorbing": faction_a.id, "absorbed": faction_b.id},
    )


# =============================================================================
# Main entry point — replaces v1 detect_factions()
# =============================================================================

def update_factions_v2(
    region: Region,
    world: WorldState,
    dt_years: float = 1.0,
) -> list[Event]:
    """One-tick faction update with persistence, properties, and lifecycle.

    Called annually from tick_culture_v2.

    Steps:
        1. Build candidate clusters (identity-aware)
        2. Match clusters to existing factions (persistence)
        3. Update/create factions from cluster matches
        4. Age & update properties on all active factions
        5. Lifecycle: split (low cohesion), merge (close platforms),
           dissolve (population collapse)
        6. Final pass: assign each cohort a faction_id (or None)
    """
    events: list[Event] = []
    culture = region.culture
    polity = world.polities.get(region.polity_id)
    year = int(world.year)
    season = world.season

    # Keep record of prior peak pop per faction for dissolve decisions
    if not hasattr(culture, "_faction_peak_pop"):
        culture._faction_peak_pop = {}  # type: ignore[attr-defined]
    peak_pop = culture._faction_peak_pop  # type: ignore[attr-defined]

    # --- 1. Clusters ---
    clusters = _build_candidate_clusters(region)

    # Remember previous faction IDs for create-event detection
    existing_ids_before = set(culture.factions.keys())

    # --- 2-3. Match clusters to existing factions or create new ---
    matched: set[str] = set()  # faction IDs matched to a current cluster

    for cluster in clusters:
        match_id = _match_cluster_to_faction(cluster, culture.factions)

        if match_id is not None:
            # Update existing faction
            f = culture.factions[match_id]
            f.member_cohort_ids = [c.id for c in cluster["cohorts"]]
            f.total_population = cluster["total_population"]
            f.platform = cluster["centroid"]
            f.cohesion = cluster["cohesion"]
            f.has_elite_leadership = any(
                c.skill_level == SkillLevel.ELITE for c in cluster["cohorts"]
            )
            id_type, id_val = cluster["identity_sig"]
            if id_type != "ideological":
                f.primary_identity_type = id_type
                f.primary_identity_value = id_val
            matched.add(match_id)
        else:
            # New faction
            new_id = f"faction_{region.id}_y{year}_{len(culture.factions)}"
            id_type, id_val = cluster["identity_sig"]
            f = Faction(
                id=new_id,
                member_cohort_ids=[c.id for c in cluster["cohorts"]],
                total_population=cluster["total_population"],
                platform=cluster["centroid"],
                cohesion=cluster["cohesion"],
                has_elite_leadership=any(
                    c.skill_level == SkillLevel.ELITE for c in cluster["cohorts"]
                ),
                primary_identity_type=id_type,
                primary_identity_value=id_val,
                age_years=0.0,
                is_active=True,
            )
            culture.factions[new_id] = f
            matched.add(new_id)
            events.append(Event(
                year=year, season=season,
                category="culture", severity="info",
                region_id=region.id,
                summary=(f"Faction emerging in {region.name}: "
                         f"{f.total_population} people, "
                         f"identity={id_type}:{id_val or '—'}"),
                tags=["faction_formation"],
                data={"faction_id": new_id, "platform": f.platform,
                      "population": f.total_population},
            ))
        peak_pop[f.id] = max(peak_pop.get(f.id, 0), f.total_population)

    # Unmatched factions: did not re-cluster this tick
    # Don't immediately dissolve — shrink pop estimate, recompute cohesion from
    # drifted members, and defer lifecycle decision.
    for fid, f in culture.factions.items():
        if fid not in matched and f.is_active:
            still_present = [
                c for c in region.population.cohorts
                if c.id in f.member_cohort_ids
                and c.cultural_traits_id in culture.cultural_traits
            ]
            f.member_cohort_ids = [c.id for c in still_present]
            f.total_population = sum(c.population for c in still_present)
            if still_present:
                f.platform = _cluster_centroid(still_present, culture)
                f.cohesion = _cluster_cohesion(still_present, culture, f.platform)

    # --- 4. Age & properties ---
    for fid, f in list(culture.factions.items()):
        if not f.is_active:
            continue
        f.age_years += dt_years

        if polity is not None:
            f.radicalism = _compute_radicalism(f, polity.state_culture_values)
        else:
            f.radicalism = 0.5  # No polity to compare to
        _update_organisation(f, dt_years)
        _update_demands(f)

        # Secession demand requires both radicalism and regional concentration.
        # At this stage we only have one region, so concentration = 1.0 by
        # construction. In multi-region worlds (when factions span regions),
        # this should be recomputed with cross-region data.
        f.demands_secession = (
            f.radicalism >= RADICALISM_SECESSION_THRESHOLD
            and _regional_concentration([region.id] * len(f.member_cohort_ids),
                                        {region.id: f.total_population})
                >= SECESSION_REGIONAL_CONCENTRATION
        )

    # --- 5. Lifecycle ---

    # 5a. Merges: identity-compatible pairs with close platforms.
    # Only merge within the same region; cross-region factions are not yet modelled.
    active = [f for f in culture.factions.values() if f.is_active]
    merged_ids: set[str] = set()
    for i, fa in enumerate(active):
        if fa.id in merged_ids:
            continue
        for fb in active[i + 1:]:
            if fb.id in merged_ids:
                continue
            if MERGE_REQUIRES_IDENTITY_MATCH:
                if (fa.primary_identity_type != fb.primary_identity_type
                        or fa.primary_identity_value != fb.primary_identity_value):
                    continue
            pd = float(np.linalg.norm(
                np.array(fa.platform) - np.array(fb.platform)
            ))
            if pd > MERGE_PLATFORM_DISTANCE:
                continue
            # Merge smaller into larger
            if fa.total_population >= fb.total_population:
                ev = _try_merge_pair(fa, fb, region, year, season)
                merged_ids.add(fb.id)
            else:
                ev = _try_merge_pair(fb, fa, region, year, season)
                merged_ids.add(fa.id)
                # fa is now absorbed; stop scanning fa
                if ev:
                    events.append(ev)
                break
            if ev:
                events.append(ev)

    # 5b. Splits: for factions whose cohesion has dropped below threshold
    to_add: list[Faction] = []
    for fid, f in list(culture.factions.items()):
        if not f.is_active or f.id in merged_ids:
            continue
        if f.cohesion < SPLIT_COHESION_THRESHOLD and f.age_years > 5:
            new_factions, split_events = _try_split(f, region, year, season)
            to_add.extend(new_factions)
            events.extend(split_events)
    for f in to_add:
        culture.factions[f.id] = f
        peak_pop[f.id] = f.total_population

    # 5c. Dissolution: tiny or decimated factions
    to_remove: list[str] = []
    for fid, f in culture.factions.items():
        if not f.is_active:
            to_remove.append(fid)
            continue
        if len(f.member_cohort_ids) < DISSOLVE_MIN_ABSOLUTE_COHORTS:
            to_remove.append(fid)
            events.append(Event(
                year=year, season=season,
                category="culture", severity="info",
                region_id=region.id,
                summary=f"Faction {fid} dissolved (no remaining cohorts)",
                tags=["faction_dissolved"],
                data={"faction_id": fid, "reason": "no_cohorts"},
            ))
            continue
        prior_peak = peak_pop.get(fid, f.total_population)
        if (prior_peak > 0
                and f.total_population < prior_peak * DISSOLVE_MIN_POP_FRACTION_OF_PEAK):
            to_remove.append(fid)
            events.append(Event(
                year=year, season=season,
                category="culture", severity="info",
                region_id=region.id,
                summary=(f"Faction {fid} dissolved (pop collapse: "
                         f"{f.total_population}/{prior_peak})"),
                tags=["faction_dissolved"],
                data={"faction_id": fid, "reason": "population_collapse",
                      "final_pop": f.total_population, "peak_pop": prior_peak},
            ))

    for fid in to_remove:
        culture.factions.pop(fid, None)
        peak_pop.pop(fid, None)
        for c in region.population.cohorts:
            if c.faction_id == fid:
                c.faction_id = None

    # --- 6. Ensure cohort.faction_id is up to date ---
    cohort_to_faction: dict[str, str] = {}
    for fid, f in culture.factions.items():
        if not f.is_active:
            continue
        for cid in f.member_cohort_ids:
            cohort_to_faction[cid] = fid
    for c in region.population.cohorts:
        c.faction_id = cohort_to_faction.get(c.id)

    return events
