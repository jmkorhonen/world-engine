"""
World Engine — Scenario Definition (JSON)

Defines the JSON schema for world scenarios and provides
a loader that converts JSON → WorldState.

Usage:
    from world_engine.scenario import load_scenario, save_scenario
    world = load_scenario("inner_sea.json")
    save_scenario(world, "snapshot.json")
"""

from __future__ import annotations

import json
from pathlib import Path

from world_engine.enums import (
    Season, BiomeType, TerrainType, EdgeType, Industry,
    CapabilityDomain, Commodity,
)
from world_engine.models.world import WorldState
from world_engine.models.environment import EnvironmentState, ClimateParams
from world_engine.models.economy import EconomyState
from world_engine.models.demographics import PopulationState, Cohort, SkillLevel
from world_engine.models.culture import CultureState, CulturalTraits, IdentityAttributes
from world_engine.models.technology import TechnologyState
from world_engine.models.resources import RegionalResources, create_regional_resources, MetalType
from world_engine.models.region import Region
from world_engine.models.connection import Connection
from world_engine.models.polity import Polity
from world_engine.models.diplomacy import DiplomacyState, DiplomaticRelation
from world_engine.capabilities import build_capability_registry, get_starting_capabilities
from world_engine.calibration import FOOD_PER_CAPITA_SEASON

import numpy as np


# =============================================================================
# Employment templates
# =============================================================================

EMPLOYMENT_TEMPLATES = {
    "agricultural": {
        Industry.AGRICULTURE: 0.55, Industry.FORESTRY: 0.12,
        Industry.FISHERIES: 0.02, Industry.MINING: 0.02,
        Industry.ENERGY: 0.02, Industry.MANUFACTURING: 0.08,
        Industry.CONSTRUCTION: 0.05, Industry.SERVICES: 0.10,
        Industry.MILITARY: 0.04,
    },
    "coastal_trade": {
        Industry.AGRICULTURE: 0.30, Industry.FORESTRY: 0.08,
        Industry.FISHERIES: 0.10, Industry.MINING: 0.03,
        Industry.ENERGY: 0.03, Industry.MANUFACTURING: 0.15,
        Industry.CONSTRUCTION: 0.07, Industry.SERVICES: 0.18,
        Industry.MILITARY: 0.06,
    },
    "industrial": {
        Industry.AGRICULTURE: 0.25, Industry.FORESTRY: 0.07,
        Industry.FISHERIES: 0.02, Industry.MINING: 0.12,
        Industry.ENERGY: 0.05, Industry.MANUFACTURING: 0.22,
        Industry.CONSTRUCTION: 0.08, Industry.SERVICES: 0.12,
        Industry.MILITARY: 0.07,
    },
    "mining": {
        Industry.AGRICULTURE: 0.30, Industry.FORESTRY: 0.10,
        Industry.FISHERIES: 0.00, Industry.MINING: 0.25,
        Industry.ENERGY: 0.05, Industry.MANUFACTURING: 0.10,
        Industry.CONSTRUCTION: 0.05, Industry.SERVICES: 0.10,
        Industry.MILITARY: 0.05,
    },
    "pastoral": {
        Industry.AGRICULTURE: 0.60, Industry.FORESTRY: 0.10,
        Industry.FISHERIES: 0.00, Industry.MINING: 0.02,
        Industry.ENERGY: 0.01, Industry.MANUFACTURING: 0.05,
        Industry.CONSTRUCTION: 0.03, Industry.SERVICES: 0.10,
        Industry.MILITARY: 0.09,
    },
}


# =============================================================================
# I-O Matrix
# =============================================================================

def make_io_matrix():
    from world_engine.enums import NUM_INDUSTRIES
    io = np.zeros((NUM_INDUSTRIES, NUM_INDUSTRIES), dtype=np.float64)
    A = Industry.AGRICULTURE.value
    F = Industry.FORESTRY.value
    M = Industry.MANUFACTURING.value
    E = Industry.ENERGY.value
    C = Industry.CONSTRUCTION.value
    MI = Industry.MINING.value
    io[A, M] = 0.05   # Manuf needs some agricultural inputs
    io[F, M] = 0.08   # Manuf needs timber/charcoal
    io[F, E] = 0.25   # Energy sector needs lots of biomass
    io[MI, M] = 0.10  # Manuf needs metal ores
    io[M, C] = 0.15   # Construction needs manufactured goods
    io[F, C] = 0.10   # Construction needs timber
    io[A, MI] = 0.03  # Mining needs food for workers
    return io


# =============================================================================
# Loader: JSON → WorldState
# =============================================================================

def load_scenario(path: str | Path) -> WorldState:
    """Load a scenario from a JSON file and build a WorldState."""
    with open(path, "r") as f:
        data = json.load(f)

    meta = data.get("meta", {})
    world = WorldState(
        world_name=meta.get("name", "Unnamed World"),
        year=meta.get("start_year", 10000),
        season=Season[meta.get("start_season", "SPRING")],
        random_seed=meta.get("random_seed", 42),
    )

    # Capability registry
    world.capability_registry = build_capability_registry()
    tech_level = meta.get("tech_level", "early_modern")
    starting_caps = get_starting_capabilities(tech_level)

    # Build regions
    io = make_io_matrix()
    for rdef in data.get("regions", []):
        region = _build_region(rdef, io, starting_caps)
        world.regions[region.id] = region

    # Advanced tech for specific regions
    for rdef in data.get("regions", []):
        adv = rdef.get("advanced_capabilities", [])
        if adv:
            r = world.regions[rdef["id"]]
            for cap_id in adv:
                r.technology.active_capabilities[cap_id] = True
                r.technology.capability_health[cap_id] = 0.6

    # Build connections
    for cdef in data.get("connections", []):
        conn = _build_connection(cdef)
        world.connections[conn.id] = conn

    # Build polities
    for pdef in data.get("polities", []):
        polity = _build_polity(pdef)
        world.polities[polity.id] = polity

    # Diplomacy
    diplo = DiplomacyState()
    for rdef in data.get("relations", []):
        rel = DiplomaticRelation(
            polity_a_id=rdef["a"], polity_b_id=rdef["b"],
            relation=rdef.get("relation", 0.0),
        )
        diplo.set_relation(rel)
    # Auto-create missing relations
    pids = list(world.polities.keys())
    for i, a in enumerate(pids):
        for b in pids[i + 1:]:
            if not diplo.get_relation(a, b):
                diplo.set_relation(DiplomaticRelation(
                    polity_a_id=a, polity_b_id=b,
                    relation=0.0,
                ))
    world.diplomacy = diplo

    return world


def _build_region(rdef: dict, io_matrix, starting_caps: list[str]) -> Region:
    """Build a Region from a JSON dict."""
    rid = rdef["id"]
    pop = rdef.get("population", 5000)

    # Environment
    climate_d = rdef.get("climate", {})
    climate = ClimateParams(
        solar_irradiance=climate_d.get("solar", 0.6),
        mean_annual_temp=climate_d.get("temp", 13),
        annual_precipitation=climate_d.get("precip", 800),
        wind_strength=climate_d.get("wind", 0.5),
        temp_by_season=climate_d.get("temp_season", [9, 20, 12, 3]),
        precip_by_season=climate_d.get("precip_season", [200, 150, 220, 230]),
    )

    env_d = rdef.get("environment", {})
    env = EnvironmentState(
        terrain_types=[TerrainType[t] for t in env_d.get("terrain", ["PLAINS"])],
        terrain_weights=env_d.get("terrain_weights", [1.0]),
        area_hectares=env_d.get("area", 80000),
        is_coastal=env_d.get("coastal", False),
        has_navigable_river=env_d.get("river", False),
        river_flow_index=env_d.get("river_flow", 0.0),
        elevation_mean=env_d.get("elevation", 100),
        climate=climate,
        biome=BiomeType[env_d.get("biome", "TEMPERATE_FOREST")],
        soil_fertility=env_d.get("soil", 0.7),
        forest_cover=env_d.get("forest", 0.4),
        water_availability=env_d.get("water", 0.7),
        marine_ecosystem_health=env_d.get("marine", 0.0),
        land_agriculture=env_d.get("land_ag", 30000),
        land_forest_managed=env_d.get("land_forest", 10000),
        land_urban=env_d.get("land_urban", 2000),
        hydropower_potential=env_d.get("hydropower", 0.0),
    )

    # Population cohorts
    n_u = int(pop * 0.80)
    n_s = int(pop * 0.15)
    n_e = pop - n_u - n_s
    cohorts = [
        Cohort(id=f"{rid}_u", skill_level=SkillLevel.UNSKILLED,
               population=n_u, cultural_traits_id=f"{rid}_ct",
               identity_id=f"{rid}_id"),
        Cohort(id=f"{rid}_s", skill_level=SkillLevel.SKILLED,
               population=n_s, cultural_traits_id=f"{rid}_ct",
               identity_id=f"{rid}_id"),
        Cohort(id=f"{rid}_e", skill_level=SkillLevel.ELITE,
               population=n_e, cultural_traits_id=f"{rid}_ct",
               identity_id=f"{rid}_id"),
    ]
    pop_state = PopulationState(cohorts=cohorts, elite_positions=int(n_e * 1.2))
    pop_state.recompute_aggregates()

    # Economy
    emp_template = rdef.get("economy_type", "agricultural")
    pcts = EMPLOYMENT_TEMPLATES.get(emp_template, EMPLOYMENT_TEMPLATES["agricultural"])
    labour = int(pop * 0.50)
    econ = EconomyState()
    econ.io_matrix = io_matrix
    for ind in Industry:
        s = econ.industries[ind.value]
        s.employment = int(labour * pcts.get(ind, 0))
        s.capital_stock = s.employment * 2.0
    econ.food_stock = pop * FOOD_PER_CAPITA_SEASON * 3
    econ.timber_stock = pop * 0.075 * 2 + 500
    econ.commodity_stocks = {
        Commodity.FOOD.value: econ.food_stock,
        Commodity.TIMBER.value: econ.timber_stock,
        Commodity.METALS.value: 50.0,
        Commodity.MANUFACTURES.value: 50.0,
        Commodity.CHEMICALS.value: 20.0,
        Commodity.LUXURIES.value: 10.0,
    }

    # Culture — per-cohort traits with class-based offsets
    cv = rdef.get("culture", [0.0, 0.0, 0.0, 0.0])
    ethnic = rdef.get("ethnic", "default")
    _CLASS_OFFSETS = {
        "UNSKILLED": [-0.15, -0.05, -0.10, -0.15],
        "SKILLED":   [ 0.00,  0.00,  0.00,  0.00],
        "ELITE":     [ 0.20,  0.05,  0.20,  0.20],
    }
    _INERTIA = {"UNSKILLED": 1.3, "SKILLED": 1.0, "ELITE": 0.8}
    traits = {}
    identity_id = f"{rid}_id"
    identities = {identity_id: IdentityAttributes(id=identity_id, ethnic_group=ethnic)}
    for cohort in cohorts:
        cn = cohort.skill_level.name
        offs = _CLASS_OFFSETS.get(cn, [0.0] * 4)
        vals = [max(-1.0, min(1.0, cv[i] + offs[i])) for i in range(len(cv))]
        tid = f"{rid}_ct_{cn.lower()}"
        traits[tid] = CulturalTraits(id=tid, values=vals, cultural_inertia=_INERTIA[cn])
        cohort.cultural_traits_id = tid
        cohort.identity_id = identity_id
    culture = CultureState(cultural_traits=traits, identities=identities)

    # Technology
    tech = TechnologyState()
    for cap_id in starting_caps:
        tech.active_capabilities[cap_id] = True
        tech.capability_health[cap_id] = 0.8

    # Resources
    resources = create_regional_resources(
        population=pop,
        has_iron_deposits=rdef.get("has_iron", False),
        has_copper_deposits=rdef.get("has_copper", False),
        has_precious_deposits=rdef.get("has_precious", False),
        fertile_hectares=env_d.get("land_ag", 30000),
    )

    neighbors = rdef.get("neighbors", [])

    return Region(
        id=rid, name=rdef.get("name", rid),
        latitude=rdef.get("lat", 0.0),
        longitude=rdef.get("lon", 0.0),
        environment=env, economy=econ, population=pop_state,
        culture=culture, technology=tech, resources=resources,
        polity_id=rdef.get("polity_id"),
        is_uncontrolled=(rdef.get("polity_id") is None),
        neighbor_ids=neighbors,
        has_port=rdef.get("has_port", False),
        port_quality=rdef.get("port_quality", 0.0),
    )


def _build_connection(cdef: dict) -> Connection:
    """Build a Connection from a JSON dict."""
    a, b = cdef["a"], cdef["b"]
    etype = EdgeType[cdef.get("type", "LAND_BORDER")]
    friction = cdef.get("friction", 1.0)
    capacity = cdef.get("capacity", 300)
    distance = cdef.get("distance", 1.0)

    seasonal_friction = cdef.get("seasonal_friction", [1.0, 1.0, 1.0, 1.0])
    seasonal_passable = cdef.get("seasonal_passable", [True, True, True, True])
    terrain_def = cdef.get("terrain_defence", 1.0)

    return Connection(
        id=f"e_{a}_{b}", region_a_id=a, region_b_id=b,
        edge_type=etype,
        base_friction=friction, effective_friction=friction,
        capacity=capacity, distance=distance,
        seasonal_friction_modifier=seasonal_friction,
        seasonal_passable=seasonal_passable,
        terrain_defence_modifier=terrain_def,
        cultural_diffusion_rate=cdef.get("diffusion", 0.5),
        curve_x=cdef.get("cx", 0.0),
        curve_y=cdef.get("cy", 0.0),
    )


def _build_polity(pdef: dict) -> Polity:
    """Build a Polity from a JSON dict."""
    return Polity(
        id=pdef["id"],
        name=pdef.get("name", pdef["id"]),
        controlled_region_ids=pdef.get("regions", []),
        capital_region_id=pdef.get("capital", pdef.get("regions", [""])[0]),
        governance=pdef.get("governance", [0.5, 0.5, 0.5]),
        institutional_quality=pdef.get("institutions", 0.5),
        legitimacy=pdef.get("legitimacy", 0.7),
        asabiyyah=pdef.get("asabiyyah", 0.6),
        tax_rate=pdef.get("tax_rate", 0.12),
        tax_efficiency=pdef.get("tax_efficiency", 0.5),
        state_culture_values=pdef.get("culture", [0.0, 0.0, 0.0, 0.0]),
    )


# =============================================================================
# Saver: WorldState → JSON (snapshot of initial conditions)
# =============================================================================

def export_scenario(world: WorldState) -> dict:
    """Export the current world state as a scenario JSON dict.
    
    This exports the INITIAL CONDITIONS, not the full simulation state.
    Useful for saving a scenario definition.
    """
    data = {
        "meta": {
            "name": world.world_name,
            "start_year": world.year,
            "start_season": world.season.name,
            "random_seed": world.random_seed,
            "tech_level": "early_modern",
        },
        "regions": [],
        "connections": [],
        "polities": [],
        "relations": [],
    }

    for rid, r in world.regions.items():
        env = r.environment
        rdef = {
            "id": rid, "name": r.name,
            "lat": r.latitude, "lon": r.longitude,
            "population": r.population.total_population,
            "polity_id": r.polity_id,
            "economy_type": "agricultural",  # Simplified
            "neighbors": r.neighbor_ids,
            "culture": list(next(iter(r.culture.cultural_traits.values())).values)
                       if r.culture.cultural_traits else [0, 0, 0, 0],
            "ethnic": next(iter(r.culture.identities.values())).ethnic_group
                      if r.culture.identities else "default",
            "has_port": r.has_port,
            "has_iron": r.resources.metal_stocks.get(MetalType.IRON.value, 0) > 10000,
            "has_copper": r.resources.metal_stocks.get(MetalType.COPPER.value, 0) > 500,
            "environment": {
                "terrain": [t.name for t in env.terrain_types],
                "area": env.area_hectares,
                "coastal": env.is_coastal,
                "river": env.has_navigable_river,
                "biome": env.biome.name,
                "soil": round(env.soil_fertility, 2),
                "forest": round(env.forest_cover, 2),
                "water": round(env.water_availability, 2),
                "land_ag": env.land_agriculture,
                "land_forest": env.land_forest_managed,
                "land_urban": env.land_urban,
            },
            "climate": {
                "solar": env.climate.solar_irradiance,
                "temp": env.climate.mean_annual_temp,
                "precip": env.climate.annual_precipitation,
                "wind": env.climate.wind_strength,
            },
        }
        data["regions"].append(rdef)

    for cid, c in world.connections.items():
        cdef = {
            "a": c.region_a_id, "b": c.region_b_id,
            "type": c.edge_type.name,
            "friction": c.base_friction,
            "capacity": c.capacity,
            "distance": c.distance,
            "cx": getattr(c, 'curve_x', 0),
            "cy": getattr(c, 'curve_y', 0),
        }
        data["connections"].append(cdef)

    for pid, p in world.polities.items():
        pdef = {
            "id": pid, "name": p.name,
            "regions": p.controlled_region_ids,
            "capital": p.capital_region_id,
            "governance": p.governance,
            "institutions": round(p.institutional_quality, 2),
            "legitimacy": round(p.legitimacy, 2),
            "asabiyyah": round(p.asabiyyah, 2),
            "tax_rate": round(p.tax_rate, 2),
            "culture": p.state_culture_values,
        }
        data["polities"].append(pdef)

    for key, rel in world.diplomacy.relations.items():
        data["relations"].append({
            "a": rel.polity_a_id, "b": rel.polity_b_id,
            "relation": round(rel.relation, 2),
        })

    return data


def save_scenario(world: WorldState, path: str | Path):
    """Save scenario to a JSON file."""
    data = export_scenario(world)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
