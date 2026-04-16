"""
World Engine — The Inner Sea: A 12-Region Test World

A semi-enclosed sea surrounded by diverse lands, designed to produce
rich emergent dynamics across all simulation layers.

Geography:
    Northern coast: cool, forested, fishing-oriented
    Southern coast: warm, Mediterranean-like, specialty crops
    Interior: river valleys, mountains, trade crossroads
    Islands: archipelago with naval traditions

    ┌──────────────────────────────────────────────────┐
    │  Stormhaven ~~~ (sea) ~~~ Tidemark ~~~ Irondale  │
    │       │                     │    ╲        │       │
    │   Deepwood ── Ashford ── Greenhollow  Highpass    │
    │                  │                    ╱   │       │
    │              Saltmarsh ── Dustmere ─ Copperridge   │
    │                  │                                │
    │              Sunvale ~~~~ (sea) ~~~~ Reefport      │
    └──────────────────────────────────────────────────┘

    ~~~ = sea route    ── = land border    ─ = mountain pass

Polities:
    Maritime Republic of Tidemark  — Tidemark, Greenhollow, Ashford
    Kingdom of Ironhold            — Irondale, Dustmere, Copperridge
    Northern League                — Stormhaven, Deepwood
    Sunward Principality           — Sunvale, Reefport, Saltmarsh
    (Highpass is contested between Ironhold and Tidemark)

Design notes:
    - Total population ~90,000 (roughly a small medieval polity cluster)
    - Diverse climates drive trade in specialty goods
    - Sea routes create maritime advantage for coastal polities
    - Mountain passes create strategic chokepoints
    - Contested Highpass generates diplomatic tension
    - Dustmere is the most ecologically marginal region
    - Copperridge controls rare metals (strategic resource)
"""

from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import defaultdict

from world_engine.enums import *
from world_engine.models.environment import EnvironmentState, ClimateParams
from world_engine.models.economy import EconomyState
from world_engine.models.demographics import Cohort, PopulationState
from world_engine.models.culture import (
    CulturalTraits, IdentityAttributes, CultureState
)
from world_engine.models.technology import TechnologyState
from world_engine.models.polity import Polity
from world_engine.models.diplomacy import DiplomacyState, DiplomaticRelation
from world_engine.models.region import Region
from world_engine.models.connection import Connection
from world_engine.models.world import WorldState
from world_engine.simulation.tick import simulate_tick


# =============================================================================
# Region factory
# =============================================================================

def make_io_matrix():
    """Standard I-O matrix for all regions.

    Entry a[i,j] = input from industry i required per unit output of j.
    Kept identical across regions for simplicity; regional differentiation
    comes from resource endowments and employment structure.
    """
    m = np.zeros((9, 9), dtype=np.float64)
    AG, FR, FI, MI, EN, MF, CO, SV, ML = range(9)
    m[EN, AG] = 0.02;  m[MF, AG] = 0.02   # Agriculture needs tools + energy
    m[MF, FR] = 0.03                        # Forestry needs tools
    m[EN, MF] = 0.10;  m[MI, MF] = 0.08;  m[FR, MF] = 0.05  # Manufacturing
    m[MF, CO] = 0.10;  m[FR, CO] = 0.10;  m[MI, CO] = 0.08  # Construction
    m[FR, EN] = 0.15                        # Energy needs biomass
    m[MF, ML] = 0.15;  m[EN, ML] = 0.05;  m[AG, ML] = 0.10  # Military
    return m


# Employment templates (fraction of labour force per industry)
# These represent distinct economic profiles.
EMPLOYMENT_TEMPLATES = {
    "agricultural": {
        Industry.AGRICULTURE: 0.70, Industry.FORESTRY: 0.08,
        Industry.FISHERIES: 0.00, Industry.MINING: 0.02,
        Industry.ENERGY: 0.01, Industry.MANUFACTURING: 0.06,
        Industry.CONSTRUCTION: 0.04, Industry.SERVICES: 0.07,
        Industry.MILITARY: 0.02,
    },
    "coastal_trade": {
        Industry.AGRICULTURE: 0.45, Industry.FORESTRY: 0.04,
        Industry.FISHERIES: 0.10, Industry.MINING: 0.02,
        Industry.ENERGY: 0.02, Industry.MANUFACTURING: 0.10,
        Industry.CONSTRUCTION: 0.06, Industry.SERVICES: 0.14,
        Industry.MILITARY: 0.07,
    },
    "industrial": {
        Industry.AGRICULTURE: 0.38, Industry.FORESTRY: 0.06,
        Industry.FISHERIES: 0.04, Industry.MINING: 0.14,
        Industry.ENERGY: 0.05, Industry.MANUFACTURING: 0.15,
        Industry.CONSTRUCTION: 0.06, Industry.SERVICES: 0.08,
        Industry.MILITARY: 0.04,
    },
    "mining": {
        Industry.AGRICULTURE: 0.40, Industry.FORESTRY: 0.05,
        Industry.FISHERIES: 0.00, Industry.MINING: 0.25,
        Industry.ENERGY: 0.03, Industry.MANUFACTURING: 0.10,
        Industry.CONSTRUCTION: 0.05, Industry.SERVICES: 0.05,
        Industry.MILITARY: 0.07,
    },
    "pastoral": {
        Industry.AGRICULTURE: 0.75, Industry.FORESTRY: 0.05,
        Industry.FISHERIES: 0.00, Industry.MINING: 0.02,
        Industry.ENERGY: 0.00, Industry.MANUFACTURING: 0.04,
        Industry.CONSTRUCTION: 0.03, Industry.SERVICES: 0.05,
        Industry.MILITARY: 0.06,
    },
    "fishing": {
        Industry.AGRICULTURE: 0.35, Industry.FORESTRY: 0.08,
        Industry.FISHERIES: 0.25, Industry.MINING: 0.02,
        Industry.ENERGY: 0.01, Industry.MANUFACTURING: 0.08,
        Industry.CONSTRUCTION: 0.05, Industry.SERVICES: 0.10,
        Industry.MILITARY: 0.06,
    },
    "trade_hub": {
        Industry.AGRICULTURE: 0.35, Industry.FORESTRY: 0.03,
        Industry.FISHERIES: 0.02, Industry.MINING: 0.02,
        Industry.ENERGY: 0.02, Industry.MANUFACTURING: 0.12,
        Industry.CONSTRUCTION: 0.08, Industry.SERVICES: 0.30,
        Industry.MILITARY: 0.06,
    },
    "forest": {
        Industry.AGRICULTURE: 0.45, Industry.FORESTRY: 0.25,
        Industry.FISHERIES: 0.00, Industry.MINING: 0.03,
        Industry.ENERGY: 0.02, Industry.MANUFACTURING: 0.08,
        Industry.CONSTRUCTION: 0.05, Industry.SERVICES: 0.05,
        Industry.MILITARY: 0.07,
    },
    "fortress": {
        Industry.AGRICULTURE: 0.50, Industry.FORESTRY: 0.05,
        Industry.FISHERIES: 0.00, Industry.MINING: 0.05,
        Industry.ENERGY: 0.01, Industry.MANUFACTURING: 0.06,
        Industry.CONSTRUCTION: 0.10, Industry.SERVICES: 0.05,
        Industry.MILITARY: 0.18,
    },
}


def make_region(rid, name, population, env_kwargs, emp_template,
                culture_vals, ethnic, polity_id, neighbors, **extra):
    """Create a fully initialised region.

    Args:
        rid: Unique region identifier.
        name: Display name.
        population: Total population.
        env_kwargs: Dict of EnvironmentState parameters.
        emp_template: Key into EMPLOYMENT_TEMPLATES.
        culture_vals: 4-element list for cultural trait baseline.
        ethnic: Ethnic group name for identity attributes.
        polity_id: Controlling polity ID.
        neighbors: List of connected region IDs.
        **extra: Additional Region keyword arguments (has_port, etc.)
    """
    n_u = int(population * 0.80)
    n_s = int(population * 0.15)
    n_e = population - n_u - n_s

    cohorts = [
        Cohort(id=f"{rid}_u", skill_level=SkillLevel.UNSKILLED,
               population=n_u, cultural_traits_id=f"{rid}_ct_u",
               identity_id=f"{rid}_id"),
        Cohort(id=f"{rid}_s", skill_level=SkillLevel.SKILLED,
               population=n_s, cultural_traits_id=f"{rid}_ct_s",
               identity_id=f"{rid}_id"),
        Cohort(id=f"{rid}_e", skill_level=SkillLevel.ELITE,
               population=n_e, cultural_traits_id=f"{rid}_ct_e",
               identity_id=f"{rid}_id"),
    ]

    # Cultural traits: unskilled slightly more traditional,
    # elite slightly more reformist.
    traits = {
        f"{rid}_ct_u": CulturalTraits(
            id=f"{rid}_ct_u",
            values=[v + 0.05 for v in culture_vals],
            cultural_inertia=1.2),
        f"{rid}_ct_s": CulturalTraits(
            id=f"{rid}_ct_s",
            values=list(culture_vals),
            cultural_inertia=1.0),
        f"{rid}_ct_e": CulturalTraits(
            id=f"{rid}_ct_e",
            values=[v - 0.1 for v in culture_vals],
            cultural_inertia=0.8),
    }
    identities = {
        f"{rid}_id": IdentityAttributes(id=f"{rid}_id", ethnic_group=ethnic)
    }

    pop = PopulationState(
        cohorts=cohorts,
        elite_positions=int(n_e * 1.2),
    )
    pop.recompute_aggregates()

    # Economy
    employment_pcts = EMPLOYMENT_TEMPLATES[emp_template]
    labour_force = int(population * 0.50)
    econ = EconomyState()
    econ.io_matrix = make_io_matrix()

    for ind in Industry:
        state = econ.industries[ind.value]
        state.employment = int(labour_force * employment_pcts.get(ind, 0))
        state.capital_stock = state.employment * 2.0
        state.energy_demand = state.employment * 0.01

    from world_engine.calibration import FOOD_PER_CAPITA_SEASON
    econ.food_stock = population * FOOD_PER_CAPITA_SEASON * 3   # 3 seasons reserve
    econ.timber_stock = population * 0.075 * 2 + 500

    # Initialize commodity stocks (3 seasons of household consumption)
    from world_engine.enums import Commodity
    econ.commodity_stocks = {
        Commodity.FOOD.value: econ.food_stock,
        Commodity.TIMBER.value: econ.timber_stock,
        Commodity.METALS.value: 50.0,        # Small initial stock
        Commodity.MANUFACTURES.value: 50.0,
        Commodity.CHEMICALS.value: 20.0,
        Commodity.LUXURIES.value: 10.0,
    }

    # Initialize non-renewable resources
    from world_engine.models.resources import create_regional_resources
    has_iron = extra.pop('has_iron_deposits', False)
    has_copper = extra.pop('has_copper_deposits', False)
    has_precious = extra.pop('has_precious_deposits', False)
    fertile_ha = env_kwargs.get('land_agriculture', 5000)
    resources = create_regional_resources(
        population=population,
        has_iron_deposits=has_iron,
        has_copper_deposits=has_copper,
        has_precious_deposits=has_precious,
        fertile_hectares=fertile_ha,
    )

    return Region(
        id=rid, name=name,
        environment=EnvironmentState(**env_kwargs),
        economy=econ,
        population=pop,
        culture=CultureState(cultural_traits=traits, identities=identities),
        technology=TechnologyState(),
        resources=resources,
        polity_id=polity_id,
        is_uncontrolled=(polity_id is None),
        neighbor_ids=neighbors,
        **extra,
    )


# =============================================================================
# World builder
# =============================================================================

def create_inner_sea_world() -> WorldState:
    """Create the 12-region Inner Sea world."""

    world = WorldState(
        world_name="The Inner Sea",
        year=10000, season=Season.SPRING, random_seed=42,
    )

    # --- REGIONS ---
    # Culture axes: [traditionalism↔reformism, militarism↔pacifism,
    #                collectivism↔individualism, insularity↔cosmopolitanism]

    regions = [
        # === Maritime Republic of Tidemark ===
        make_region("tidemark", "Tidemark", 12000,
            env_kwargs=dict(
                terrain_types=[TerrainType.COASTAL, TerrainType.PLAINS],
                terrain_weights=[0.5, 0.5], area_hectares=80000,
                is_coastal=True, has_navigable_river=True, river_flow_index=0.5,
                climate=ClimateParams(solar_irradiance=0.6, mean_annual_temp=14,
                    annual_precipitation=850, wind_strength=0.7,
                    temp_by_season=[10, 21, 13, 4], precip_by_season=[200, 140, 230, 280]),
                biome=BiomeType.TEMPERATE_FOREST,
                soil_fertility=0.75, forest_cover=0.45, water_availability=0.80,
                marine_ecosystem_health=0.85,
                land_agriculture=35000, land_forest_managed=10000, land_urban=8000),
            emp_template="coastal_trade",
            culture_vals=[0.2, 0.3, 0.2, 0.7],  # Reformist, pacifist, cosmopolitan
            ethnic="Tidefolk", polity_id="tidemark",
            neighbors=["greenhollow", "ashford", "irondale", "stormhaven", "reefport"],
            has_port=True, port_quality=0.8),

        make_region("greenhollow", "Greenhollow", 9000,
            env_kwargs=dict(
                terrain_types=[TerrainType.RIVER_VALLEY, TerrainType.PLAINS],
                terrain_weights=[0.4, 0.6], area_hectares=110000,
                has_navigable_river=True, river_flow_index=0.6,
                climate=ClimateParams(solar_irradiance=0.6, mean_annual_temp=13,
                    annual_precipitation=900, temp_by_season=[9, 21, 12, 2],
                    precip_by_season=[210, 170, 240, 280]),
                biome=BiomeType.TEMPERATE_FOREST,
                soil_fertility=0.92, forest_cover=0.50, water_availability=0.90,
                land_agriculture=65000, land_forest_managed=15000, land_urban=1500),
            emp_template="agricultural",
            culture_vals=[-0.3, 0.2, -0.3, -0.2],  # Traditional, collectivist
            ethnic="Tidefolk", polity_id="tidemark",
            neighbors=["tidemark", "ashford"]),

        make_region("ashford", "Ashford", 8000,
            env_kwargs=dict(
                terrain_types=[TerrainType.RIVER_VALLEY, TerrainType.PLAINS],
                terrain_weights=[0.3, 0.7], area_hectares=70000,
                has_navigable_river=True, river_flow_index=0.4,
                climate=ClimateParams(solar_irradiance=0.58, mean_annual_temp=13,
                    annual_precipitation=800, temp_by_season=[9, 20, 12, 3],
                    precip_by_season=[190, 150, 220, 240]),
                biome=BiomeType.TEMPERATE_FOREST,
                soil_fertility=0.70, forest_cover=0.40, water_availability=0.75,
                land_agriculture=30000, land_forest_managed=8000, land_urban=5000),
            emp_template="trade_hub",
            culture_vals=[0.1, 0.1, 0.1, 0.5],  # Moderate, cosmopolitan
            ethnic="Tidefolk", polity_id="tidemark",
            neighbors=["tidemark", "greenhollow", "highpass", "deepwood", "saltmarsh"]),

        # === Kingdom of Ironhold ===
        make_region("irondale", "Irondale", 11000,
            env_kwargs=dict(
                terrain_types=[TerrainType.COASTAL, TerrainType.HILLS],
                terrain_weights=[0.3, 0.7], area_hectares=85000,
                is_coastal=True, elevation_mean=300, river_flow_index=0.5,
                climate=ClimateParams(solar_irradiance=0.55, mean_annual_temp=12,
                    annual_precipitation=700, wind_strength=0.5,
                    temp_by_season=[8, 19, 10, 1], precip_by_season=[170, 120, 190, 220]),
                biome=BiomeType.TEMPERATE_FOREST,
                soil_fertility=0.55, forest_cover=0.35, water_availability=0.65,
                marine_ecosystem_health=0.75,
                common_metal_deposits=250000, rare_metal_deposits=3000,
                land_agriculture=28000, land_forest_managed=12000, land_urban=6000),
            emp_template="industrial",
            culture_vals=[0.0, -0.3, 0.3, 0.1],  # Militarist, individualist
            ethnic="Ironborn", polity_id="ironhold",
            neighbors=["tidemark", "dustmere", "copperridge", "highpass", "reefport"],
            has_port=True, port_quality=0.6, has_iron_deposits=True),

        make_region("dustmere", "Dustmere", 5000,
            env_kwargs=dict(
                terrain_types=[TerrainType.PLAINS, TerrainType.HILLS],
                terrain_weights=[0.7, 0.3], area_hectares=95000,
                elevation_mean=200,
                climate=ClimateParams(solar_irradiance=0.65, mean_annual_temp=11,
                    annual_precipitation=450, temp_by_season=[6, 22, 10, -1],
                    precip_by_season=[100, 80, 130, 140]),
                biome=BiomeType.GRASSLAND,
                soil_fertility=0.45, forest_cover=0.15, water_availability=0.40,
                land_agriculture=40000, land_forest_managed=5000, land_urban=1000),
            emp_template="pastoral",
            culture_vals=[-0.5, -0.4, -0.2, -0.6],  # Very traditional, militarist, insular
            ethnic="Ironborn", polity_id="ironhold",
            neighbors=["irondale", "saltmarsh"]),

        make_region("copperridge", "Copperridge", 4000,
            env_kwargs=dict(
                terrain_types=[TerrainType.MOUNTAINS, TerrainType.HILLS],
                terrain_weights=[0.6, 0.4], area_hectares=60000,
                elevation_mean=800, river_flow_index=0.3,
                climate=ClimateParams(solar_irradiance=0.55, mean_annual_temp=8,
                    annual_precipitation=600, temp_by_season=[3, 15, 7, -3],
                    precip_by_season=[140, 120, 160, 180]),
                biome=BiomeType.ALPINE,
                soil_fertility=0.35, forest_cover=0.30, water_availability=0.60,
                common_metal_deposits=150000, rare_metal_deposits=20000,
                land_agriculture=12000, land_forest_managed=8000, land_urban=1500),
            emp_template="mining",
            culture_vals=[-0.2, -0.1, -0.1, -0.4],  # Traditional, somewhat insular
            ethnic="Ironborn", polity_id="ironhold",
            neighbors=["irondale", "highpass"],
            has_copper_deposits=True, has_iron_deposits=True),

        # === Northern League ===
        make_region("stormhaven", "Stormhaven", 6000,
            env_kwargs=dict(
                terrain_types=[TerrainType.COASTAL, TerrainType.HILLS],
                terrain_weights=[0.5, 0.5], area_hectares=100000,
                is_coastal=True, river_flow_index=0.4,
                climate=ClimateParams(solar_irradiance=0.45, mean_annual_temp=7,
                    annual_precipitation=750, wind_strength=0.8,
                    temp_by_season=[2, 14, 6, -4], precip_by_season=[180, 130, 200, 240]),
                biome=BiomeType.BOREAL_FOREST,
                soil_fertility=0.50, forest_cover=0.75, water_availability=0.80,
                marine_ecosystem_health=0.90,
                land_agriculture=20000, land_forest_managed=25000, land_urban=2000),
            emp_template="fishing",
            culture_vals=[-0.1, -0.2, -0.4, -0.1],  # Collectivist, hardy
            ethnic="Nordling", polity_id="northern_league",
            neighbors=["tidemark", "deepwood"],
            has_port=True, port_quality=0.5),

        make_region("deepwood", "Deepwood", 3500,
            env_kwargs=dict(
                terrain_types=[TerrainType.PLAINS, TerrainType.HILLS],
                terrain_weights=[0.4, 0.6], area_hectares=120000,
                river_flow_index=0.3,
                climate=ClimateParams(solar_irradiance=0.45, mean_annual_temp=6,
                    annual_precipitation=700, temp_by_season=[0, 14, 5, -5],
                    precip_by_season=[160, 120, 190, 230]),
                biome=BiomeType.BOREAL_FOREST,
                soil_fertility=0.45, forest_cover=0.85, water_availability=0.75,
                land_agriculture=15000, land_forest_managed=35000, land_urban=800),
            emp_template="forest",
            culture_vals=[-0.3, 0.0, -0.5, -0.5],  # Traditional, collectivist, insular
            ethnic="Nordling", polity_id="northern_league",
            neighbors=["stormhaven", "ashford"]),

        # === Sunward Principality ===
        make_region("sunvale", "Sunvale", 10000,
            env_kwargs=dict(
                terrain_types=[TerrainType.COASTAL, TerrainType.PLAINS],
                terrain_weights=[0.4, 0.6], area_hectares=90000,
                is_coastal=True, river_flow_index=0.3,
                climate=ClimateParams(solar_irradiance=0.75, mean_annual_temp=18,
                    annual_precipitation=600, wind_strength=0.4,
                    temp_by_season=[13, 26, 17, 8], precip_by_season=[160, 60, 140, 240]),
                biome=BiomeType.SHRUBLAND,
                soil_fertility=0.60, forest_cover=0.25, water_availability=0.50,
                marine_ecosystem_health=0.80,
                land_agriculture=40000, land_forest_managed=8000, land_urban=4000),
            emp_template="coastal_trade",
            culture_vals=[0.1, 0.2, 0.2, 0.4],  # Moderate, cosmopolitan
            ethnic="Sunfolk", polity_id="sunward",
            neighbors=["reefport", "saltmarsh"],
            has_port=True, port_quality=0.7),

        make_region("reefport", "Reefport", 5000,
            env_kwargs=dict(
                terrain_types=[TerrainType.ISLAND, TerrainType.COASTAL],
                terrain_weights=[0.6, 0.4], area_hectares=40000,
                is_coastal=True, climate=ClimateParams(
                    solar_irradiance=0.70, mean_annual_temp=17,
                    annual_precipitation=550, wind_strength=0.6,
                    temp_by_season=[12, 24, 16, 8], precip_by_season=[140, 50, 130, 230]),
                biome=BiomeType.SHRUBLAND,
                soil_fertility=0.40, forest_cover=0.15, water_availability=0.40,
                marine_ecosystem_health=0.90,
                land_agriculture=12000, land_forest_managed=3000, land_urban=3000),
            emp_template="fishing",
            culture_vals=[0.2, -0.1, 0.3, 0.6],  # Reformist, cosmopolitan, naval
            ethnic="Sunfolk", polity_id="sunward",
            neighbors=["sunvale", "tidemark", "irondale"],
            has_port=True, port_quality=0.9),

        make_region("saltmarsh", "Saltmarsh", 4500,
            env_kwargs=dict(
                terrain_types=[TerrainType.COASTAL, TerrainType.DELTA],
                terrain_weights=[0.5, 0.5], area_hectares=65000,
                is_coastal=True, has_navigable_river=True, river_flow_index=0.5,
                climate=ClimateParams(solar_irradiance=0.68, mean_annual_temp=16,
                    annual_precipitation=650, temp_by_season=[11, 23, 15, 7],
                    precip_by_season=[150, 70, 150, 280]),
                biome=BiomeType.WETLAND,
                soil_fertility=0.70, forest_cover=0.20, water_availability=0.85,
                marine_ecosystem_health=0.85,
                land_agriculture=25000, land_forest_managed=5000, land_urban=2000),
            emp_template="fishing",
            culture_vals=[0.0, 0.1, -0.1, 0.2],  # Moderate
            ethnic="Sunfolk", polity_id="sunward",
            neighbors=["sunvale", "ashford", "dustmere"]),

        # === Contested ===
        make_region("highpass", "Highpass", 2500,
            env_kwargs=dict(
                terrain_types=[TerrainType.MOUNTAINS],
                terrain_weights=[1.0], area_hectares=45000,
                elevation_mean=1200, river_flow_index=0.2,
                climate=ClimateParams(solar_irradiance=0.55, mean_annual_temp=5,
                    annual_precipitation=700, temp_by_season=[-2, 13, 4, -8],
                    precip_by_season=[160, 130, 180, 230]),
                biome=BiomeType.ALPINE,
                soil_fertility=0.30, forest_cover=0.25, water_availability=0.55,
                land_agriculture=8000, land_forest_managed=5000, land_urban=1500),
            emp_template="fortress",
            culture_vals=[-0.2, -0.5, -0.3, -0.3],  # Militarist, insular
            ethnic="Ironborn", polity_id="ironhold",
            neighbors=["ashford", "irondale", "copperridge"],
            fortification_level=0.7),
    ]

    world.regions = {r.id: r for r in regions}

    # --- CONNECTIONS ---
    def sea(a, b, friction=0.5, cap=500, dist=2.0, **kw):
        return Connection(id=f"e_{a}_{b}", region_a_id=a, region_b_id=b,
            edge_type=EdgeType.COASTAL_SEA_ROUTE,
            base_friction=friction, effective_friction=friction,
            capacity=cap, distance=dist,
            seasonal_friction_modifier=[1.0, 0.8, 1.0, 1.5],
            cultural_diffusion_rate=0.5, **kw)

    def land(a, b, friction=1.0, cap=300, dist=1.0, **kw):
        return Connection(id=f"e_{a}_{b}", region_a_id=a, region_b_id=b,
            edge_type=EdgeType.LAND_BORDER,
            base_friction=friction, effective_friction=friction,
            capacity=cap, distance=dist,
            cultural_diffusion_rate=0.7, **kw)

    def mpass(a, b, friction=3.0, cap=100, dist=1.5, **kw):
        return Connection(id=f"e_{a}_{b}", region_a_id=a, region_b_id=b,
            edge_type=EdgeType.MOUNTAIN_PASS,
            base_friction=friction, effective_friction=friction,
            capacity=cap, distance=dist,
            seasonal_passable=[True, True, True, False],  # Closed in winter
            terrain_defence_modifier=2.5,
            cultural_diffusion_rate=0.3, **kw)

    connections = [
        # Sea routes (Inner Sea)
        sea("tidemark", "irondale", dist=2.0),
        sea("tidemark", "stormhaven", friction=0.7, dist=3.0, cap=300),
        sea("tidemark", "reefport", friction=0.6, dist=4.0, cap=400),
        sea("irondale", "reefport", friction=0.6, dist=3.0, cap=350),
        sea("sunvale", "reefport", friction=0.4, dist=1.5, cap=500),

        # Land borders
        land("tidemark", "greenhollow", is_river=True, river_flow_direction=1),
        land("tidemark", "ashford"),
        land("greenhollow", "ashford"),
        land("irondale", "dustmere", friction=1.2),
        land("stormhaven", "deepwood", friction=1.3),
        land("ashford", "deepwood", friction=1.5),
        land("saltmarsh", "ashford", friction=1.3),
        land("saltmarsh", "dustmere", friction=2.0),
        land("sunvale", "saltmarsh"),

        # Mountain passes (seasonal, defensible)
        mpass("ashford", "highpass"),
        mpass("irondale", "highpass"),
        mpass("copperridge", "highpass"),
        mpass("irondale", "copperridge", friction=2.5),
    ]
    world.connections = {c.id: c for c in connections}

    # --- POLITIES ---
    world.polities = {
        "tidemark": Polity(
            id="tidemark", name="Maritime Republic of Tidemark",
            controlled_region_ids=["tidemark", "greenhollow", "ashford"],
            capital_region_id="tidemark",
            governance=[0.4, 0.75, 0.65],  # Moderate central, inclusive, collective
            institutional_quality=0.70, legitimacy=0.72, asabiyyah=0.55,
            tax_rate=0.12, tax_efficiency=0.65,
            state_culture_values=[0.1, 0.2, 0.0, 0.5]),
        "ironhold": Polity(
            id="ironhold", name="Kingdom of Ironhold",
            controlled_region_ids=["irondale", "dustmere", "copperridge", "highpass"],
            capital_region_id="irondale",
            governance=[0.8, 0.35, 0.2],  # Centralised, extractive, autocratic
            institutional_quality=0.50, legitimacy=0.60, asabiyyah=0.60,
            tax_rate=0.18, tax_efficiency=0.50,
            state_culture_values=[0.0, -0.3, 0.2, -0.1]),
        "northern_league": Polity(
            id="northern_league", name="Northern League",
            controlled_region_ids=["stormhaven", "deepwood"],
            capital_region_id="stormhaven",
            governance=[0.2, 0.60, 0.85],  # Decentralised, somewhat inclusive, very collective
            institutional_quality=0.55, legitimacy=0.75, asabiyyah=0.70,
            tax_rate=0.10, tax_efficiency=0.55,
            state_culture_values=[-0.2, -0.1, -0.4, -0.2]),
        "sunward": Polity(
            id="sunward", name="Sunward Principality",
            controlled_region_ids=["sunvale", "reefport", "saltmarsh"],
            capital_region_id="sunvale",
            governance=[0.6, 0.55, 0.4],  # Moderate on all axes
            institutional_quality=0.60, legitimacy=0.65, asabiyyah=0.50,
            tax_rate=0.14, tax_efficiency=0.55,
            state_culture_values=[0.1, 0.1, 0.1, 0.4]),
    }

    # --- DIPLOMACY ---
    diplo = DiplomacyState()
    pairs = [
        ("tidemark", "ironhold", -0.1),     # Rivals (contested Highpass)
        ("tidemark", "northern_league", 0.3),  # Friendly
        ("tidemark", "sunward", 0.4),         # Trade partners
        ("ironhold", "northern_league", -0.2), # Tense
        ("ironhold", "sunward", 0.0),          # Neutral
        ("northern_league", "sunward", 0.1),   # Slight positive
    ]
    for a, b, rel in pairs:
        diplo.set_relation(DiplomaticRelation(polity_a_id=a, polity_b_id=b, relation=rel))
    world.diplomacy = diplo

    # --- CAPABILITY REGISTRY ---
    from world_engine.capabilities import build_capability_registry, get_starting_capabilities
    world.capability_registry = build_capability_registry()

    # Initialize regions with "early_modern" technology level
    # (appropriate for the ~10,000 CE renewable steampunk setting)
    early_modern_caps = get_starting_capabilities("early_modern")
    for region in world.regions.values():
        for cap_id in early_modern_caps:
            region.technology.active_capabilities[cap_id] = True
            region.technology.capability_health[cap_id] = 0.8

    # Tidemark and Irondale are more advanced (trade/industry hubs)
    advanced_caps = ["advanced_metallurgy", "precision_engineering",
                     "advanced_chemistry", "explosives"]
    for rid in ["tidemark", "irondale"]:
        for cap_id in advanced_caps:
            world.regions[rid].technology.active_capabilities[cap_id] = True
            world.regions[rid].technology.capability_health[cap_id] = 0.6

    # Stormhaven has strong naval tradition
    world.regions["stormhaven"].technology.active_capabilities["merchant_sail"] = True
    world.regions["stormhaven"].technology.capability_health["merchant_sail"] = 0.9

    # Reefport is the naval powerhouse
    for cap_id in ["merchant_sail", "armed_sail"]:
        world.regions["reefport"].technology.active_capabilities[cap_id] = True
        world.regions["reefport"].technology.capability_health[cap_id] = 0.9

    return world


# =============================================================================
# Recording and visualisation
# =============================================================================

class SimRecorder:
    """Collects time-series data during simulation for analysis."""

    def __init__(self, world: WorldState):
        self.years: list[float] = []
        self.region_ids = list(world.regions.keys())
        self.polity_ids = list(world.polities.keys())
        self.data = {rid: defaultdict(list) for rid in self.region_ids}
        self.polity_data = {pid: defaultdict(list) for pid in self.polity_ids}
        self.world_ref = world

    def record(self, world: WorldState):
        """Snapshot current state."""
        self.years.append(world.year)
        self.world_ref = world

        for rid, region in world.regions.items():
            d = self.data[rid]
            p = region.population
            e = region.economy
            env = region.environment

            d["population"].append(p.total_population)
            d["food_adequacy"].append(
                np.mean([c.food_adequacy for c in p.cohorts]) if p.cohorts else 0)
            d["granary"].append(e.granary_reserves)
            d["soil"].append(env.soil_fertility)
            d["forest"].append(env.forest_cover)
            d["resilience"].append(env.ecosystem_resilience)
            d["hanpp_ratio"].append(min(2.0, env.hanpp_ratio))
            d["ag_output"].append(e.industries[Industry.AGRICULTURE.value].output)
            d["total_output"].append(e.total_output)
            d["polarisation"].append(region.culture.polarisation)
            d["avg_lambda"].append(np.mean([
                tp.labour_productivity for tp in region.technology.tech_profiles.values()]))
            d["knowledge"].append(region.technology.knowledge_stock)
            # Trade metrics
            d["trade_income"].append(region.economy.trade_income)
            d["import_dependency"].append(region.economy.import_dependency)
            # Commodity stocks
            from world_engine.enums import Commodity, CapabilityDomain
            d["metal_stock"].append(region.economy.commodity_stocks.get(Commodity.METALS.value, 0))
            d["manuf_stock"].append(region.economy.commodity_stocks.get(Commodity.MANUFACTURES.value, 0))
            # Capabilities
            n_caps = sum(1 for v in region.technology.active_capabilities.values() if v)
            d["num_capabilities"].append(n_caps)
            naval_tier = region.technology.get_max_tier(
                CapabilityDomain.NAVAL, world.capability_registry)
            land_tier = region.technology.get_max_tier(
                CapabilityDomain.LAND_MILITARY, world.capability_registry)
            d["naval_tier"].append(naval_tier)
            d["land_tier"].append(land_tier)
            # Resource metrics
            from world_engine.models.resources import MetalType
            d["iron_stock"].append(region.resources.metal_stocks.get(MetalType.IRON.value, 0))
            d["copper_stock"].append(region.resources.metal_stocks.get(MetalType.COPPER.value, 0))
            d["phosphorus_adequacy"].append(region.resources.phosphorus_adequacy)

        for pid, polity in world.polities.items():
            if pid not in self.polity_data:
                self.polity_data[pid] = defaultdict(list)
            pd = self.polity_data[pid]
            regions = world.get_regions_of_polity(pid)
            pd["total_pop"].append(sum(r.total_population for r in regions))
            pd["legitimacy"].append(polity.legitimacy)
            pd["asabiyyah"].append(polity.asabiyyah)
            pd["inst_quality"].append(polity.institutional_quality)


def plot_inner_sea(recorder: SimRecorder, base_path: str):
    """Generate comprehensive charts for the Inner Sea world."""

    years = recorder.years
    # Group regions by polity for colouring
    polity_region_colors = {
        "tidemark": ("#2E86AB", "#5BA3C4", "#88C0DD"),    # Blues
        "ironhold": ("#F18F01", "#F4A840", "#F7C17F", "#E8790B"),  # Oranges
        "northern_league": ("#A23B72", "#B86293"),         # Purples
        "sunward": ("#2D936C", "#52B08A", "#77CDA8"),      # Greens
    }
    region_color = {}
    region_polity = {}
    for pid, rids_colors in [
        ("tidemark", (["tidemark", "greenhollow", "ashford"], polity_region_colors["tidemark"])),
        ("ironhold", (["irondale", "dustmere", "copperridge", "highpass"], polity_region_colors["ironhold"])),
        ("northern_league", (["stormhaven", "deepwood"], polity_region_colors["northern_league"])),
        ("sunward", (["sunvale", "reefport", "saltmarsh"], polity_region_colors["sunward"])),
    ]:
        for i, rid in enumerate(rids_colors[0]):
            region_color[rid] = rids_colors[1][min(i, len(rids_colors[1])-1)]
            region_polity[rid] = pid

    polity_color = {"tidemark": "#2E86AB", "ironhold": "#F18F01",
                    "northern_league": "#A23B72", "sunward": "#2D936C"}

    def plot_regions(ax, metric, title, ylabel):
        for rid in recorder.region_ids:
            vals = recorder.data[rid][metric]
            ax.plot(years[:len(vals)], vals, color=region_color.get(rid, "#666"),
                    label=rid.capitalize(), linewidth=1.2, alpha=0.85)
        ax.set_title(title, fontsize=9, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=7)
        ax.legend(fontsize=5, ncol=3, loc='best')
        ax.grid(True, alpha=0.2)
        ax.tick_params(labelsize=6)

    def plot_polities(ax, metric, title, ylabel):
        for pid in recorder.polity_data:
            vals = recorder.polity_data[pid][metric]
            if not vals:
                continue
            # Pad to align with years (new polities start later)
            offset = len(years) - len(vals)
            x = years[offset:offset + len(vals)]
            color = polity_color.get(pid, "#666666")
            label = pid.replace("_", " ").title()
            if len(label) > 25:
                label = label[:22] + "..."
            ax.plot(x, vals, color=color, label=label, linewidth=2)
        ax.set_title(title, fontsize=9, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=7)
        ax.legend(fontsize=5, loc='best')
        ax.grid(True, alpha=0.2)
        ax.tick_params(labelsize=6)

    # --- Page 1: Region dynamics ---
    fig, axes = plt.subplots(4, 3, figsize=(18, 18))
    fig.suptitle("The Inner Sea — Region Dynamics (200 years)", fontsize=14, fontweight='bold')

    plot_regions(axes[0, 0], "population", "Population", "Persons")
    plot_regions(axes[0, 1], "food_adequacy", "Food Adequacy", "Ratio")
    plot_regions(axes[0, 2], "total_output", "Economic Output", "Units/season")
    plot_regions(axes[1, 0], "soil", "Soil Fertility", "0–1")
    plot_regions(axes[1, 1], "forest", "Forest Cover", "0–1")
    plot_regions(axes[1, 2], "resilience", "Ecosystem Resilience", "0–1")
    plot_regions(axes[2, 0], "hanpp_ratio", "HANPP Ratio", "Fraction")
    plot_regions(axes[2, 1], "num_capabilities", "Active Capabilities", "Count")
    plot_regions(axes[2, 2], "land_tier", "Land Military Tier", "Tier")
    plot_regions(axes[3, 0], "iron_stock", "Iron Stock", "Tonnes")
    plot_regions(axes[3, 1], "copper_stock", "Copper Stock", "Tonnes")
    plot_regions(axes[3, 2], "phosphorus_adequacy", "Phosphorus Adequacy", "Ratio")

    for ax in axes[-1]:
        ax.set_xlabel("Year", fontsize=7)
    plt.tight_layout()
    plt.savefig(f"{base_path}_regions.png", dpi=150, bbox_inches='tight')
    plt.close()

    # --- Page 2: Polity dynamics ---
    fig2, axes2 = plt.subplots(2, 3, figsize=(18, 9))
    fig2.suptitle("The Inner Sea — Polity Dynamics (200 years)", fontsize=14, fontweight='bold')

    plot_polities(axes2[0, 0], "total_pop", "Polity Population", "Persons")
    plot_polities(axes2[0, 1], "legitimacy", "Legitimacy", "0–1")
    plot_polities(axes2[0, 2], "asabiyyah", "Solidarity (Asabiyyah)", "0–1")
    plot_polities(axes2[1, 0], "inst_quality", "Institutional Quality", "0–1")

    # Technology comparison by polity (use initial polities only)
    ax = axes2[1, 1]
    for pid in recorder.polity_ids:
        polity_regions = [rid for rid in recorder.region_ids if region_polity.get(rid) == pid]
        if polity_regions:
            # Use minimum length across regions
            min_len = min(len(recorder.data[rid]["avg_lambda"]) for rid in polity_regions)
            avg_tech = np.mean([recorder.data[rid]["avg_lambda"][:min_len]
                                for rid in polity_regions], axis=0)
            ax.plot(years[:len(avg_tech)], avg_tech, color=polity_color.get(pid, "#666"),
                    label=pid.replace("_", " ").title(), linewidth=2)
    ax.set_title("Avg Technology (λ)", fontsize=9, fontweight='bold')
    ax.set_ylabel("Index", fontsize=7)
    ax.legend(fontsize=6)
    ax.grid(True, alpha=0.2)

    # Event summary by category
    ax = axes2[1, 2]
    cats = defaultdict(int)
    for e in recorder.world_ref.history:
        cats[e.category] += 1
    if cats:
        names = list(cats.keys())
        values = [cats[n] for n in names]
        bars = ax.barh(names, values, color="#2E86AB", alpha=0.7)
        ax.set_title("Total Events by Category", fontsize=9, fontweight='bold')
        ax.tick_params(labelsize=7)

    for ax in axes2[-1]:
        ax.set_xlabel("Year", fontsize=7)
    plt.tight_layout()
    plt.savefig(f"{base_path}_polities.png", dpi=150, bbox_inches='tight')
    plt.close()

    print(f"  Saved: {base_path}_regions.png")
    print(f"  Saved: {base_path}_polities.png")


# =============================================================================
# Main
# =============================================================================

def run():
    print("=" * 60)
    print("World Engine — The Inner Sea (200-year simulation)")
    print("=" * 60)

    world = create_inner_sea_world()
    recorder = SimRecorder(world)

    total_pop = sum(r.total_population for r in world.regions.values())
    print(f"\nWorld: {world.world_name}")
    print(f"Regions: {len(world.regions)}, Polities: {len(world.polities)}")
    print(f"Total population: {total_pop:,}")

    for pid, polity in world.polities.items():
        regions = world.get_regions_of_polity(pid)
        ppop = sum(r.total_population for r in regions)
        print(f"  {polity.name}: {len(regions)} regions, {ppop:,} people")

    num_years = 200
    print(f"\n--- Running {num_years}-year simulation ---\n")

    for tick in range(num_years * 4):
        simulate_tick(world)

        if world.season == Season.SUMMER:
            recorder.record(world)

        if world.season == Season.SPRING and (int(world.year) - 10000) % 50 == 0:
            total = sum(r.total_population for r in world.regions.values())
            wars = len(world.diplomacy.active_wars)
            print(f"  Year {int(world.year)}: pop={total:,}, wars={wars}")

        if world.tick % 4 == 0:
            world.flush_events()

    # Final summary
    print(f"\n--- Final State (Year {int(world.year)}) ---")
    total_pop = sum(r.total_population for r in world.regions.values())
    print(f"Total population: {total_pop:,}")
    print(f"Active polities: {len([p for p in world.polities.values() if p.is_active and p.controlled_region_ids])}\n")

    for pid, polity in world.polities.items():
        if not polity.is_active or not polity.controlled_region_ids:
            continue
        regions = world.get_regions_of_polity(pid)
        ppop = sum(r.total_population for r in regions)
        rnames = ", ".join(r.name for r in regions)
        print(f"  {polity.name} ({len(regions)} regions: {rnames})")
        print(f"    Pop: {ppop:,} | Legitimacy: {polity.legitimacy:.2f} | "
              f"Asabiyyah: {polity.asabiyyah:.2f} | Institutions: {polity.institutional_quality:.2f}")

    # Event summary
    cats = defaultdict(int)
    sevs = defaultdict(int)
    for e in world.history:
        cats[e.category] += 1
        sevs[e.severity] += 1
    print(f"\nEvents: {len(world.history)}")
    for cat, n in sorted(cats.items(), key=lambda x: -x[1]):
        print(f"  {cat}: {n}")

    # Political history: key events
    political = [e for e in world.history
                 if any(t in e.tags for t in
                        ["rebellion", "secession", "polity_formed",
                         "polity_dissolved", "war_declaration", "war_ended",
                         "conquest", "absorption", "territory_change"])]
    if political:
        print(f"\n--- Political History ({len(political)} events) ---")
        for e in political:
            print(f"  Year {int(e.year)}: {e.summary}")

    # Charts
    print("\nGenerating charts...")
    plot_inner_sea(recorder, "/mnt/user-data/outputs/inner_sea")
    print("\n✓ Complete.")


if __name__ == "__main__":
    run()
