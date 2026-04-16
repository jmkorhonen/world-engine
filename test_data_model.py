"""
Smoke test for the World Engine data model.

Verifies that all classes import, instantiate, and basic
operations work correctly. Not a full test suite — just
ensures the data model is internally consistent.
"""

from world_engine.enums import (
    Season, BiomeType, TerrainType, EdgeType, Industry, ResourceType,
    EnergySource, SkillLevel, CulturalAxis, CapabilityDomain,
    WarPhase, GovernanceAxis, NUM_INDUSTRIES, NUM_CULTURAL_AXES,
    NUM_GOVERNANCE_AXES,
)
from world_engine.models import (
    ClimateParams, EnvironmentState,
    IndustryState, EconomyState, SpecialCultivar, TradeGood,
    Cohort, PopulationState,
    CulturalTraits, IdentityAttributes, Faction, CultureState,
    TechProfile, Capability, TechnologyState,
    Polity,
    DiplomaticRelation, Alliance, War, DiplomacyState,
    Region, Connection, WorldState,
)
from world_engine.models.world import Event


def test_enums():
    """Verify enum counts and basic properties."""
    assert len(Season) == 4
    assert len(Industry) == 9
    assert NUM_INDUSTRIES == 9
    assert NUM_CULTURAL_AXES == 4
    assert NUM_GOVERNANCE_AXES == 3
    assert Industry.MILITARY.productive is False
    assert Industry.AGRICULTURE.productive is True
    print("  enums: OK")


def test_environment():
    """Create and inspect an environment state."""
    env = EnvironmentState(
        terrain_types=[TerrainType.COASTAL, TerrainType.PLAINS],
        terrain_weights=[0.4, 0.6],
        area_hectares=150_000,
        is_coastal=True,
        biome=BiomeType.TEMPERATE_FOREST,
        soil_fertility=0.75,
        forest_cover=0.6,
        common_metal_deposits=50_000,
    )
    assert env.is_coastal
    assert env.land_available == 150_000  # Nothing allocated yet
    env.land_agriculture = 50_000
    env.land_forest_managed = 30_000
    assert env.land_available == 70_000
    print("  environment: OK")


def test_economy():
    """Create economy state and verify I-O matrix."""
    econ = EconomyState()
    assert econ.io_matrix.shape == (9, 9)
    assert len(econ.industries) == 9
    assert econ.industries[Industry.AGRICULTURE.value].industry == Industry.AGRICULTURE
    econ.food_stock = 1000
    econ.food_demand = 800
    econ.food_surplus = econ.food_stock - econ.food_demand
    assert econ.food_secure
    print("  economy: OK")


def test_demographics():
    """Create cohorts and population state."""
    cohorts = [
        Cohort(id="r1_unskilled", skill_level=SkillLevel.UNSKILLED, population=8000),
        Cohort(id="r1_skilled", skill_level=SkillLevel.SKILLED, population=1500),
        Cohort(id="r1_elite", skill_level=SkillLevel.ELITE, population=500),
    ]
    pop = PopulationState(cohorts=cohorts, elite_positions=400)
    pop.recompute_aggregates()
    assert pop.total_population == 10_000
    assert pop.elite_population == 500
    # 500/400 = 1.25, below the 1.5 threshold
    assert not pop.has_elite_overproduction

    # Make it overproduced
    pop.elite_positions = 300
    pop.recompute_aggregates()
    assert pop.elite_overproduction_ratio > 1.5
    assert pop.has_elite_overproduction
    print("  demographics: OK")


def test_culture():
    """Create cultural traits and test distance calculation."""
    ct_a = CulturalTraits(id="ct_a", values=[-0.5, 0.3, 0.0, 0.7])
    ct_b = CulturalTraits(id="ct_b", values=[0.5, -0.3, 0.0, -0.7])

    dist = ct_a.distance_to(ct_b)
    assert dist > 0
    # These are quite far apart (opposite on most axes)
    assert dist > 1.5

    # Same traits = zero distance
    assert ct_a.distance_to(ct_a) == 0.0

    # Identity sharing
    id_a = IdentityAttributes(
        id="id_a", ethnic_group="Norse", religious_tradition="Aeolic"
    )
    id_b = IdentityAttributes(
        id="id_b", ethnic_group="Norse", religious_tradition="Solar"
    )
    assert id_a.shares_identity(id_b) == 0.25  # Only ethnicity shared
    print("  culture: OK")


def test_technology():
    """Create tech state and capability checks."""
    tech = TechnologyState()
    assert len(tech.tech_profiles) == 9

    # Create a capability
    steel = Capability(
        id="steelmaking",
        name="Steel Production",
        domain=CapabilityDomain.NAVAL,
        tier=3,
        prerequisite_capability_ids=["iron_smelting", "charcoal_production"],
        min_practitioners=200,
    )

    tech.active_capabilities["steelmaking"] = True
    tech.capability_health["steelmaking"] = 0.8
    assert tech.has_capability("steelmaking")

    # Degrade it
    tech.capability_health["steelmaking"] = 0.2
    assert not tech.has_capability("steelmaking")  # Below 0.3 threshold
    print("  technology: OK")


def test_polity():
    """Create a polity and check computed properties."""
    polity = Polity(
        id="p1",
        name="Maritime Republic of Tidemark",
        controlled_region_ids=["r1", "r2", "r3"],
        governance=[0.4, 0.7, 0.6],  # Moderate centralisation, fairly inclusive, somewhat collective
        institutional_quality=0.65,
        legitimacy=0.7,
        asabiyyah=0.6,
        tax_rate=0.15,
        tax_efficiency=0.6,
    )
    assert polity.num_regions == 3
    assert polity.effective_tax_extraction > 0
    assert polity.stability_risk < 0.5  # Should be reasonably stable
    print("  polity: OK")


def test_diplomacy():
    """Create diplomatic relations and wars."""
    diplo = DiplomacyState()

    rel = DiplomaticRelation(
        polity_a_id="p1", polity_b_id="p2", relation=0.3
    )
    diplo.set_relation(rel)
    retrieved = diplo.get_relation("p2", "p1")  # Order-independent
    assert retrieved is not None
    assert retrieved.relation == 0.3

    assert not diplo.are_at_war("p1", "p2")

    alliance = Alliance(
        id="a1", name="Northern Pact",
        member_polity_ids=["p1", "p2"]
    )
    diplo.alliances["a1"] = alliance
    assert diplo.are_allied("p1", "p2")
    print("  diplomacy: OK")


def test_connection():
    """Create an edge and test friction calculations."""
    conn = Connection(
        id="e1",
        region_a_id="r1",
        region_b_id="r2",
        edge_type=EdgeType.MOUNTAIN_PASS,
        base_friction=3.0,
        effective_friction=3.0,
        terrain_defence_modifier=2.5,
        seasonal_passable=[True, True, True, False],  # Closed in winter
    )
    # Summer friction
    assert conn.get_friction(True, Season.SUMMER) > 0
    # Winter: impassable
    import math
    assert math.isinf(conn.get_friction(True, Season.WINTER))
    print("  connection: OK")


def test_region():
    """Create a full region with all layers."""
    region = Region(
        id="r1",
        name="Thornhaven",
        environment=EnvironmentState(
            is_coastal=True,
            biome=BiomeType.TEMPERATE_FOREST,
            soil_fertility=0.7,
        ),
        economy=EconomyState(),
        population=PopulationState(
            cohorts=[
                Cohort(id="r1_u", skill_level=SkillLevel.UNSKILLED, population=5000),
                Cohort(id="r1_s", skill_level=SkillLevel.SKILLED, population=1000),
                Cohort(id="r1_e", skill_level=SkillLevel.ELITE, population=200),
            ]
        ),
        polity_id="p1",
        is_uncontrolled=False,
        has_port=True,
        port_quality=0.6,
    )
    region.population.recompute_aggregates()
    assert region.total_population == 6200
    assert region.is_coastal
    summary = region.summary()
    assert summary["name"] == "Thornhaven"
    print("  region: OK")


def test_world():
    """Create a minimal world and test queries."""
    world = WorldState(
        world_name="Test World",
        year=10000,
        season=Season.SPRING,
    )

    # Add regions
    r1 = Region(id="r1", name="Thornhaven", polity_id="p1")
    r1.neighbor_ids = ["r2"]
    r2 = Region(id="r2", name="Irondale", polity_id="p1")
    r2.neighbor_ids = ["r1"]
    world.regions = {"r1": r1, "r2": r2}

    # Add connection
    conn = Connection(id="e1", region_a_id="r1", region_b_id="r2")
    world.connections = {"e1": conn}

    # Add polity
    polity = Polity(id="p1", name="Tidemark", controlled_region_ids=["r1", "r2"])
    world.polities = {"p1": polity}

    # Test queries
    assert world.get_region("r1") is not None
    assert world.get_polity("p1") is not None
    assert len(world.get_regions_of_polity("p1")) == 2
    assert len(world.get_neighbors("r1")) == 1
    assert world.date_string == "Year 10000, Spring"

    # Test event logging
    world.add_event(Event(
        year=10000, season=Season.SPRING,
        category="economy", severity="info",
        region_id="r1",
        summary="Harvest yields are above average in Thornhaven.",
    ))
    assert len(world.events) == 1

    # Test snapshot/fork
    forked = world.snapshot()
    forked.year = 10001
    assert world.year == 10000  # Original unchanged

    # Test world summary
    summary = world.world_summary()
    assert summary["num_regions"] == 2
    assert summary["num_polities"] == 1
    print("  world: OK")


def test_advance_season():
    """Verify season/year advancement."""
    world = WorldState(year=100, season=Season.SPRING, tick=0)
    world.advance_season()
    assert world.season == Season.SUMMER
    assert world.year == 100
    world.advance_season()
    assert world.season == Season.AUTUMN
    world.advance_season()
    assert world.season == Season.WINTER
    assert world.is_annual_tick
    world.advance_season()
    assert world.season == Season.SPRING
    assert world.year == 101
    assert world.tick == 4
    print("  season advance: OK")


if __name__ == "__main__":
    print("Running World Engine data model smoke tests...\n")
    test_enums()
    test_environment()
    test_economy()
    test_demographics()
    test_culture()
    test_technology()
    test_polity()
    test_diplomacy()
    test_connection()
    test_region()
    test_world()
    test_advance_season()
    print("\n✓ All smoke tests passed.")
