"""
World Engine — Calibrated Integration Test with Visualization

Creates a 4-region test world with historically-grounded employment
ratios and runs a 100-year simulation. Produces diagnostic charts.
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import defaultdict

from world_engine.enums import *
from world_engine.models.environment import EnvironmentState, ClimateParams
from world_engine.models.economy import EconomyState
from world_engine.models.demographics import Cohort, PopulationState
from world_engine.models.culture import CulturalTraits, IdentityAttributes, CultureState
from world_engine.models.technology import TechnologyState
from world_engine.models.polity import Polity
from world_engine.models.diplomacy import DiplomacyState, DiplomaticRelation
from world_engine.models.region import Region
from world_engine.models.connection import Connection
from world_engine.models.world import WorldState
from world_engine.simulation.tick import simulate_tick


def make_io_matrix():
    """Simplified I-O: a[i,j] = input from i per unit output of j."""
    m = np.zeros((9, 9), dtype=np.float64)
    AG, FR, FI, MI, EN, MF, CO, SV, ML = range(9)
    # Agriculture needs tools (manufacturing) and some energy
    m[EN, AG] = 0.02;  m[MF, AG] = 0.02
    # Forestry needs tools
    m[MF, FR] = 0.03
    # Manufacturing needs energy, mining, forestry
    m[EN, MF] = 0.10;  m[MI, MF] = 0.08;  m[FR, MF] = 0.05
    # Construction needs manufacturing, forestry, mining
    m[MF, CO] = 0.10;  m[FR, CO] = 0.10;  m[MI, CO] = 0.08
    # Energy needs forestry (biomass)
    m[FR, EN] = 0.15
    # Military needs manufacturing, energy, food
    m[MF, ML] = 0.15;  m[EN, ML] = 0.05;  m[AG, ML] = 0.10
    return m


def make_region(rid, name, pop_total, env_kwargs, employment_pcts,
                culture_vals, ethnic, polity_id, **extra):
    """Helper to create a properly calibrated region."""

    # Cohorts: 80% unskilled, 15% skilled, 5% elite
    n_u = int(pop_total * 0.80)
    n_s = int(pop_total * 0.15)
    n_e = pop_total - n_u - n_s

    cohorts = [
        Cohort(id=f"{rid}_u", skill_level=SkillLevel.UNSKILLED, population=n_u,
               cultural_traits_id=f"{rid}_ct_u", identity_id=f"{rid}_id"),
        Cohort(id=f"{rid}_s", skill_level=SkillLevel.SKILLED, population=n_s,
               cultural_traits_id=f"{rid}_ct_s", identity_id=f"{rid}_id"),
        Cohort(id=f"{rid}_e", skill_level=SkillLevel.ELITE, population=n_e,
               cultural_traits_id=f"{rid}_ct_e", identity_id=f"{rid}_id"),
    ]

    traits = {}
    for suffix, offset in [("_u", 0.05), ("_s", 0.0), ("_e", -0.1)]:
        traits[f"{rid}_ct{suffix}"] = CulturalTraits(
            id=f"{rid}_ct{suffix}",
            values=[v + offset for v in culture_vals],
            cultural_inertia=1.0 + offset,
        )
    identities = {
        f"{rid}_id": IdentityAttributes(id=f"{rid}_id", ethnic_group=ethnic)
    }
    # Assign same identity to all cohorts
    for c in cohorts:
        c.identity_id = f"{rid}_id"

    pop = PopulationState(
        cohorts=cohorts,
        elite_positions=int(n_e * 1.2),  # Slight surplus of positions initially
    )
    pop.recompute_aggregates()

    # Economy: employment from percentage distribution
    # Labour force ≈ 50% of population
    labour_force = int(pop_total * 0.50)
    econ = EconomyState()
    econ.io_matrix = make_io_matrix()

    for ind in Industry:
        state = econ.industries[ind.value]
        pct = employment_pcts.get(ind, 0.0)
        state.employment = int(labour_force * pct)
        # Capital: high enough to not be binding (~3× labour output)
        state.capital_stock = state.employment * 2.0
        state.energy_demand = state.employment * 0.01

    # Initial food stock = 3 seasons of supply
    econ.food_stock = pop_total * 0.0625 * 3
    # Initial timber stock = 2 seasons of fuel + some surplus
    econ.timber_stock = pop_total * 0.075 * 2 + 500

    env = EnvironmentState(**env_kwargs)

    region = Region(
        id=rid, name=name,
        environment=env,
        economy=econ,
        population=pop,
        culture=CultureState(cultural_traits=traits, identities=identities),
        technology=TechnologyState(),
        polity_id=polity_id,
        is_uncontrolled=False,
        **extra,
    )
    return region


def create_test_world() -> WorldState:
    """4-region world: 2 polities with distinct economies."""

    world = WorldState(
        world_name="Calibration Test World",
        year=10000, season=Season.SPRING, random_seed=42,
    )

    # Employment distributions (fraction of labour force)
    # Agricultural region: ~70% ag
    rural_emp = {
        Industry.AGRICULTURE: 0.70, Industry.FORESTRY: 0.08,
        Industry.FISHERIES: 0.00, Industry.MINING: 0.02,
        Industry.ENERGY: 0.01, Industry.MANUFACTURING: 0.06,
        Industry.CONSTRUCTION: 0.04, Industry.SERVICES: 0.07,
        Industry.MILITARY: 0.02,
    }
    # Coastal/trade region: more diverse
    coastal_emp = {
        Industry.AGRICULTURE: 0.50, Industry.FORESTRY: 0.05,
        Industry.FISHERIES: 0.10, Industry.MINING: 0.02,
        Industry.ENERGY: 0.02, Industry.MANUFACTURING: 0.10,
        Industry.CONSTRUCTION: 0.06, Industry.SERVICES: 0.11,
        Industry.MILITARY: 0.04,
    }
    # Industrial region: more mining/manufacturing
    industrial_emp = {
        Industry.AGRICULTURE: 0.40, Industry.FORESTRY: 0.06,
        Industry.FISHERIES: 0.05, Industry.MINING: 0.12,
        Industry.ENERGY: 0.04, Industry.MANUFACTURING: 0.15,
        Industry.CONSTRUCTION: 0.06, Industry.SERVICES: 0.08,
        Industry.MILITARY: 0.04,
    }
    # Poor/marginal region
    marginal_emp = {
        Industry.AGRICULTURE: 0.75, Industry.FORESTRY: 0.05,
        Industry.FISHERIES: 0.00, Industry.MINING: 0.02,
        Industry.ENERGY: 0.00, Industry.MANUFACTURING: 0.04,
        Industry.CONSTRUCTION: 0.03, Industry.SERVICES: 0.05,
        Industry.MILITARY: 0.06,
    }

    r1 = make_region("thornhaven", "Thornhaven", 10000,
        env_kwargs=dict(
            terrain_types=[TerrainType.COASTAL, TerrainType.PLAINS],
            terrain_weights=[0.4, 0.6], area_hectares=120000,
            is_coastal=True, has_navigable_river=True, river_flow_index=0.6,
            climate=ClimateParams(solar_irradiance=0.6, mean_annual_temp=14.0,
                annual_precipitation=900.0, wind_strength=0.7,
                temp_by_season=[10, 20, 12, 3], precip_by_season=[220, 160, 250, 270]),
            biome=BiomeType.TEMPERATE_FOREST,
            soil_fertility=0.80, forest_cover=0.60, water_availability=0.85,
            marine_ecosystem_health=0.9,
            land_agriculture=50000, land_forest_managed=20000, land_urban=3000,
        ),
        employment_pcts=coastal_emp,
        culture_vals=[-0.1, 0.2, 0.1, 0.5], ethnic="Tidefolk",
        polity_id="tidemark",
        has_port=True, port_quality=0.7,
        neighbor_ids=["irondale", "greenhollow"],
    )

    r2 = make_region("greenhollow", "Greenhollow", 7000,
        env_kwargs=dict(
            terrain_types=[TerrainType.RIVER_VALLEY, TerrainType.PLAINS],
            terrain_weights=[0.3, 0.7], area_hectares=100000,
            has_navigable_river=True, river_flow_index=0.4,
            climate=ClimateParams(solar_irradiance=0.6, mean_annual_temp=13.0,
                annual_precipitation=850.0,
                temp_by_season=[9, 21, 11, 2], precip_by_season=[200, 170, 230, 250]),
            biome=BiomeType.TEMPERATE_FOREST,
            soil_fertility=0.90, forest_cover=0.50, water_availability=0.90,
            land_agriculture=55000, land_forest_managed=15000, land_urban=1000,
        ),
        employment_pcts=rural_emp,
        culture_vals=[-0.3, 0.3, -0.2, -0.3], ethnic="Tidefolk",
        polity_id="tidemark",
        neighbor_ids=["thornhaven"],
    )

    r3 = make_region("irondale", "Irondale", 9000,
        env_kwargs=dict(
            terrain_types=[TerrainType.COASTAL, TerrainType.HILLS],
            terrain_weights=[0.3, 0.7], area_hectares=90000,
            is_coastal=True, elevation_mean=300.0, river_flow_index=0.5,
            climate=ClimateParams(solar_irradiance=0.55, mean_annual_temp=12.0,
                annual_precipitation=700.0, wind_strength=0.5,
                temp_by_season=[8, 19, 10, 1], precip_by_season=[180, 130, 190, 200]),
            biome=BiomeType.TEMPERATE_FOREST,
            soil_fertility=0.60, forest_cover=0.40, water_availability=0.70,
            marine_ecosystem_health=0.8,
            common_metal_deposits=200000, rare_metal_deposits=5000,
            land_agriculture=30000, land_forest_managed=15000, land_urban=5000,
        ),
        employment_pcts=industrial_emp,
        culture_vals=[0.1, -0.2, 0.3, 0.2], ethnic="Ironborn",
        polity_id="ironhold",
        has_port=True, port_quality=0.5,
        neighbor_ids=["thornhaven", "dustmere"],
    )

    r4 = make_region("dustmere", "Dustmere", 4000,
        env_kwargs=dict(
            terrain_types=[TerrainType.PLAINS, TerrainType.HILLS],
            terrain_weights=[0.6, 0.4], area_hectares=80000,
            elevation_mean=200.0,
            climate=ClimateParams(solar_irradiance=0.6, mean_annual_temp=11.0,
                annual_precipitation=500.0,
                temp_by_season=[7, 20, 9, 0], precip_by_season=[120, 100, 140, 140]),
            biome=BiomeType.GRASSLAND,
            soil_fertility=0.50, forest_cover=0.20, water_availability=0.50,
            land_agriculture=35000, land_forest_managed=5000, land_urban=1000,
        ),
        employment_pcts=marginal_emp,
        culture_vals=[-0.4, -0.3, -0.1, -0.5], ethnic="Ironborn",
        polity_id="ironhold",
        neighbor_ids=["irondale"],
    )

    world.regions = {r.id: r for r in [r1, r2, r3, r4]}

    world.connections = {
        "e_th_id": Connection(id="e_th_id",
            region_a_id="thornhaven", region_b_id="irondale",
            edge_type=EdgeType.COASTAL_SEA_ROUTE,
            base_friction=0.5, effective_friction=0.5,
            capacity=500, distance=2.0,
            seasonal_friction_modifier=[1.0, 0.8, 1.0, 1.5],
            cultural_diffusion_rate=0.6),
        "e_th_gh": Connection(id="e_th_gh",
            region_a_id="thornhaven", region_b_id="greenhollow",
            edge_type=EdgeType.LAND_BORDER,
            base_friction=1.0, effective_friction=1.0,
            capacity=300, distance=1.0,
            is_river=True, river_flow_direction=1,
            cultural_diffusion_rate=0.8),
        "e_id_dm": Connection(id="e_id_dm",
            region_a_id="irondale", region_b_id="dustmere",
            edge_type=EdgeType.LAND_BORDER,
            base_friction=1.5, effective_friction=1.5,
            capacity=200, distance=1.5,
            terrain_defence_modifier=1.5,
            cultural_diffusion_rate=0.5),
    }

    world.polities = {
        "tidemark": Polity(id="tidemark", name="Maritime Republic of Tidemark",
            controlled_region_ids=["thornhaven", "greenhollow"],
            capital_region_id="thornhaven",
            governance=[0.4, 0.7, 0.6], institutional_quality=0.65,
            legitimacy=0.7, asabiyyah=0.6, tax_rate=0.12, tax_efficiency=0.6,
            state_culture_values=[-0.1, 0.2, 0.0, 0.4]),
        "ironhold": Polity(id="ironhold", name="Kingdom of Ironhold",
            controlled_region_ids=["irondale", "dustmere"],
            capital_region_id="irondale",
            governance=[0.7, 0.4, 0.3], institutional_quality=0.5,
            legitimacy=0.6, asabiyyah=0.55, tax_rate=0.15, tax_efficiency=0.5,
            state_culture_values=[0.0, -0.2, 0.2, 0.1]),
    }

    diplo = DiplomacyState()
    diplo.set_relation(DiplomaticRelation(
        polity_a_id="ironhold", polity_b_id="tidemark", relation=0.1))
    world.diplomacy = diplo

    return world


# =============================================================================
# Data collection during simulation
# =============================================================================

class SimRecorder:
    """Records time-series data during simulation for plotting."""

    def __init__(self, region_ids: list[str]):
        self.years = []
        self.data = {rid: defaultdict(list) for rid in region_ids}
        self._world_ref = None  # Set externally for event access

    def record(self, world: WorldState):
        """Record current state (call once per year, at spring)."""
        self.years.append(world.year)
        for rid, region in world.regions.items():
            if rid not in self.data:
                continue
            d = self.data[rid]
            d["population"].append(region.population.total_population)
            d["food_stock"].append(region.economy.food_stock)
            d["granary"].append(region.economy.granary_reserves)
            d["food_adequacy"].append(
                np.mean([c.food_adequacy for c in region.population.cohorts])
            )
            d["soil"].append(region.environment.soil_fertility)
            d["forest"].append(region.environment.forest_cover)
            d["water"].append(region.environment.water_availability)
            d["resilience"].append(region.environment.ecosystem_resilience)
            d["hanpp_ratio"].append(min(2.0, region.environment.hanpp_ratio))  # Cap for display
            d["total_output"].append(region.economy.total_output)
            d["energy_supply"].append(region.economy.total_energy_supply)
            d["polarisation"].append(region.culture.polarisation)
            d["ag_output"].append(
                region.economy.industries[Industry.AGRICULTURE.value].output
            )
            d["ag_employment"].append(
                region.economy.industries[Industry.AGRICULTURE.value].employment
            )
            # Technology: average labour productivity across industries
            avg_lambda = np.mean([
                tp.labour_productivity
                for tp in region.technology.tech_profiles.values()
            ])
            d["avg_tech_lambda"].append(avg_lambda)
            d["knowledge"].append(region.technology.knowledge_stock)

        # Polity-level metrics
        if not hasattr(self, 'polity_data'):
            self.polity_data = {pid: defaultdict(list) for pid in world.polities}
        for pid, polity in world.polities.items():
            if pid not in self.polity_data:
                self.polity_data[pid] = defaultdict(list)
            pd = self.polity_data[pid]
            pd["legitimacy"].append(polity.legitimacy)
            pd["asabiyyah"].append(polity.asabiyyah)
            pd["institutional_quality"].append(polity.institutional_quality)
            pd["treasury_food"].append(polity.treasury_food)
            regions = world.get_regions_of_polity(pid)
            pd["total_pop"].append(sum(r.total_population for r in regions))


# =============================================================================
# Visualization
# =============================================================================

def plot_results(recorder: SimRecorder, output_path: str):
    """Generate diagnostic charts — 2 pages."""
    years = recorder.years
    regions = list(recorder.data.keys())
    colors = {"thornhaven": "#2E86AB", "greenhollow": "#A23B72",
              "irondale": "#F18F01", "dustmere": "#C73E1D"}
    polity_colors = {"tidemark": "#2E86AB", "ironhold": "#F18F01"}
    names = {"thornhaven": "Thornhaven", "greenhollow": "Greenhollow",
             "irondale": "Irondale", "dustmere": "Dustmere"}

    def plot_metric(ax, metric, title, ylabel, data_source=None):
        src = data_source or recorder.data
        cols = colors if data_source is None else polity_colors
        nms = names if data_source is None else {"tidemark": "Tidemark", "ironhold": "Ironhold"}
        for key in src:
            vals = src[key][metric]
            ax.plot(years[:len(vals)], vals, color=cols.get(key, "#333"),
                    label=nms.get(key, key), linewidth=1.5)
        ax.set_title(title, fontsize=10, fontweight='bold')
        ax.set_ylabel(ylabel, fontsize=8)
        ax.legend(fontsize=7, loc='best')
        ax.grid(True, alpha=0.3)
        ax.tick_params(labelsize=7)

    # Page 1: Region-level dynamics
    fig, axes = plt.subplots(4, 3, figsize=(16, 16))
    fig.suptitle("World Engine — Region Dynamics (100 years)", fontsize=14, fontweight='bold')

    plot_metric(axes[0, 0], "population", "Population", "Persons")
    plot_metric(axes[0, 1], "food_adequacy", "Food Adequacy", "Ratio")
    plot_metric(axes[0, 2], "granary", "Granary Reserves", "Seasons")

    plot_metric(axes[1, 0], "soil", "Soil Fertility", "0–1")
    plot_metric(axes[1, 1], "forest", "Forest Cover", "0–1")
    plot_metric(axes[1, 2], "resilience", "Ecosystem Resilience", "0–1")

    plot_metric(axes[2, 0], "hanpp_ratio", "HANPP Ratio", "Fraction")
    plot_metric(axes[2, 1], "ag_output", "Agricultural Output", "Tonnes/season")
    plot_metric(axes[2, 2], "ag_employment", "Agricultural Workers", "Persons")

    plot_metric(axes[3, 0], "avg_tech_lambda", "Avg Labour Productivity", "λ")
    plot_metric(axes[3, 1], "knowledge", "Knowledge Stock", "Index")
    plot_metric(axes[3, 2], "polarisation", "Cultural Polarisation", "Std dev")

    for ax in axes[-1]:
        ax.set_xlabel("Year", fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

    # Page 2: Polity-level dynamics
    if hasattr(recorder, 'polity_data') and recorder.polity_data:
        fig2, axes2 = plt.subplots(2, 3, figsize=(16, 8))
        fig2.suptitle("World Engine — Polity Dynamics (100 years)", fontsize=14, fontweight='bold')

        plot_metric(axes2[0, 0], "total_pop", "Polity Population", "Persons",
                    recorder.polity_data)
        plot_metric(axes2[0, 1], "legitimacy", "Legitimacy", "0–1",
                    recorder.polity_data)
        plot_metric(axes2[0, 2], "asabiyyah", "Asabiyyah (Solidarity)", "0–1",
                    recorder.polity_data)
        plot_metric(axes2[1, 0], "institutional_quality", "Institutional Quality", "0–1",
                    recorder.polity_data)
        plot_metric(axes2[1, 1], "treasury_food", "Food Treasury", "Tonnes",
                    recorder.polity_data)

        # Event timeline on the last panel
        ax = axes2[1, 2]
        crises = [e for e in recorder._world_ref.history
                  if e.severity in ("crisis", "catastrophe")]
        if crises:
            crisis_years = [e.year for e in crises]
            ax.hist(crisis_years, bins=50, color="#C73E1D", alpha=0.7)
            ax.set_title("Crisis Events Over Time", fontsize=10, fontweight='bold')
            ax.set_ylabel("Events/bin", fontsize=8)
        else:
            ax.text(0.5, 0.5, "No crises", ha='center', va='center', transform=ax.transAxes)
            ax.set_title("Crisis Events", fontsize=10, fontweight='bold')

        for ax in axes2[-1]:
            ax.set_xlabel("Year", fontsize=8)

        plt.tight_layout()
        polity_path = output_path.replace(".png", "_polities.png")
        plt.savefig(polity_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Polity charts saved to {polity_path}")

    print(f"  Region charts saved to {output_path}")


# =============================================================================
# Main
# =============================================================================

def run():
    print("=" * 60)
    print("World Engine — Calibrated Integration Test")
    print("=" * 60)

    world = create_test_world()
    region_ids = list(world.regions.keys())
    recorder = SimRecorder(region_ids)

    print(f"\nWorld: {world.world_name}")
    print(f"Regions: {len(world.regions)}")
    total_pop = sum(r.total_population for r in world.regions.values())
    print(f"Total population: {total_pop:,}")

    # Initial diagnostics
    for rid, r in world.regions.items():
        pop = r.population
        ag_emp = r.economy.industries[Industry.AGRICULTURE.value].employment
        labour = pop.labour_force
        print(f"\n  {r.name}: pop={pop.total_population:,}, "
              f"labour={labour}, ag_workers={ag_emp} ({ag_emp/max(1,labour):.0%})")
        food_cap = ag_emp * 0.34  # AGRI_BASE_OUTPUT
        food_need = pop.total_population * 0.0625
        print(f"    Expected food/season: {food_cap:.0f}t produced vs {food_need:.0f}t needed "
              f"({food_cap/max(1,food_need):.0%} coverage)")
        print(f"    Initial food stock: {r.economy.food_stock:.0f}t "
              f"({r.economy.food_stock/max(1,food_need):.1f} seasons)")

    # Run simulation
    num_years = 100
    print(f"\n--- Running {num_years}-year simulation ---\n")

    for tick_num in range(num_years * 4):
        events = simulate_tick(world)

        # Record at start of each year
        if world.season == Season.SUMMER:  # Mid-year snapshot
            recorder.record(world)

        # Progress report every 25 years
        if world.season == Season.SPRING and (int(world.year) - 10000) % 25 == 0:
            total = sum(r.total_population for r in world.regions.values())
            crises = sum(1 for e in world.events if e.severity == "crisis")
            print(f"  Year {int(world.year)}: total pop={total:,}, crises this tick={crises}")

        if world.tick % 4 == 0:
            world.flush_events()

    # Final state
    print(f"\n--- Final State (Year {int(world.year)}) ---")
    total_pop = sum(r.total_population for r in world.regions.values())
    print(f"Total population: {total_pop:,}\n")

    for rid, r in world.regions.items():
        env = r.environment
        pop = r.population
        econ = r.economy
        print(f"  {r.name}:")
        print(f"    Pop: {pop.total_population:,} | "
              f"Food adequacy: {np.mean([c.food_adequacy for c in pop.cohorts]):.2f} | "
              f"Granary: {econ.granary_reserves:.1f} seasons")
        print(f"    Soil: {env.soil_fertility:.3f} | "
              f"Forest: {env.forest_cover:.3f} | "
              f"Resilience: {env.ecosystem_resilience:.3f} | "
              f"HANPP: {env.hanpp_ratio:.1%}")

    # Event summary
    cats = defaultdict(int)
    severities = defaultdict(int)
    for e in world.history:
        cats[e.category] += 1
        severities[e.severity] += 1
    print(f"\nEvents: {len(world.history)} total")
    for cat, n in sorted(cats.items()):
        print(f"  {cat}: {n}")
    print(f"Severities: {dict(severities)}")

    # Visualization
    print(f"\nGenerating charts...")
    recorder._world_ref = world
    plot_results(recorder, "/mnt/user-data/outputs/world_engine_simulation.png")

    print("\n✓ Complete.")


if __name__ == "__main__":
    run()
