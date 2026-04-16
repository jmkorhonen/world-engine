"""
World Engine — Capability Definitions

The technology prerequisite graph for a renewable-energy steampunk setting.
Each capability represents a qualitative technological leap with specific
industrial and resource prerequisites.

Design principles:
    - Capabilities require sustained industrial capacity, not one-time research
    - Higher tiers require larger practitioner networks (knowledge maintenance)
    - Loss is possible: if prerequisites stop being met, capability degrades
    - Multiple paths exist: naval vs land vs economic specialisation
    - The graph is a DAG (directed acyclic graph)

Prerequisite notation:
    requires=[A, B] means both A AND B must be active.
    Industries are referenced by Industry enum value.
    Resource needs are per-season maintenance costs.

Setting context (10,000 CE, renewable economy):
    - No coal or petroleum. All heat from biomass, charcoal, or solar.
    - Steel requires charcoal + high-temperature furnaces (expensive).
    - Chemical industry uses solar concentrators + biomass distillation.
    - All engines run on biomass-derived fuels (wood gas, bio-alcohol, charcoal).
"""

from world_engine.enums import Industry, CapabilityDomain, Commodity
from world_engine.models.technology import Capability


def build_capability_registry() -> dict[str, Capability]:
    """Create and return the full capability prerequisite graph.
    
    Returns:
        Dict mapping capability_id → Capability.
    """
    caps = {}

    def cap(id, name, domain, tier, prereqs=None, industries=None,
            tech_levels=None, practitioners=50, combat_mod=1.0,
            econ_mod=1.0, energy_cost=0.0, actions=None, desc=""):
        """Helper to create a Capability with less boilerplate."""
        c = Capability(
            id=id, name=name, domain=domain, tier=tier,
            description=desc,
            prerequisite_capability_ids=prereqs or [],
            required_industry_levels={k: v for k, v in (industries or {}).items()},
            required_tech_levels={k: v for k, v in (tech_levels or {}).items()},
            min_practitioners=practitioners,
            combat_modifier=combat_mod,
            economic_modifier=econ_mod,
            maintenance_energy=energy_cost,
            unlocked_actions=actions or [],
        )
        caps[id] = c
        return c

    # =========================================================================
    # FOUNDATION CAPABILITIES (prerequisites for many others)
    # =========================================================================

    cap("basic_metallurgy", "Basic Metallurgy", CapabilityDomain.NAVAL, tier=0,
        industries={Industry.MINING.value: 5.0, Industry.MANUFACTURING.value: 5.0},
        practitioners=30, econ_mod=1.1,
        desc="Iron smelting, bronze casting, basic smithing. Foundation for tools and weapons.")

    cap("advanced_metallurgy", "Advanced Metallurgy", CapabilityDomain.NAVAL, tier=1,
        prereqs=["basic_metallurgy"],
        industries={Industry.MINING.value: 15.0, Industry.MANUFACTURING.value: 20.0,
                    Industry.ENERGY.value: 10.0},
        practitioners=100, econ_mod=1.15, energy_cost=50.0,
        desc="Steel production using charcoal blast furnaces. Requires significant energy.")

    cap("mechanical_engineering", "Mechanical Engineering", CapabilityDomain.MERCHANT_SHIPPING, tier=0,
        prereqs=["basic_metallurgy"],
        industries={Industry.MANUFACTURING.value: 10.0},
        practitioners=50, econ_mod=1.1,
        desc="Watermills, windmills, gears, basic machinery. Enables mechanised production.")

    cap("precision_engineering", "Precision Engineering", CapabilityDomain.MERCHANT_SHIPPING, tier=1,
        prereqs=["mechanical_engineering", "advanced_metallurgy"],
        industries={Industry.MANUFACTURING.value: 30.0, Industry.ENERGY.value: 15.0},
        practitioners=150, econ_mod=1.2, energy_cost=30.0,
        desc="Precision tools, lathes, standardised parts. Foundation for engines.")

    cap("basic_chemistry", "Basic Chemistry", CapabilityDomain.CHEMICAL_INDUSTRY, tier=0,
        industries={Industry.MANUFACTURING.value: 5.0, Industry.ENERGY.value: 5.0},
        practitioners=30, econ_mod=1.05,
        desc="Soap, dyes, tanning, basic distillation, saltpetre extraction.")

    cap("advanced_chemistry", "Advanced Chemistry", CapabilityDomain.CHEMICAL_INDUSTRY, tier=1,
        prereqs=["basic_chemistry", "solar_concentrators"],
        industries={Industry.ENERGY.value: 20.0, Industry.MANUFACTURING.value: 15.0},
        practitioners=100, econ_mod=1.15, energy_cost=40.0,
        desc="Refined fuels, pharmaceuticals, industrial chemicals. Requires solar heat.")

    cap("solar_concentrators", "Solar Concentrating Furnaces", CapabilityDomain.CHEMICAL_INDUSTRY, tier=0,
        prereqs=["basic_metallurgy", "mechanical_engineering"],
        industries={Industry.MANUFACTURING.value: 10.0, Industry.CONSTRUCTION.value: 5.0},
        practitioners=40, energy_cost=0.0,
        desc="Parabolic mirrors for high-temperature processes. Key enabling technology.")

    cap("gunpowder", "Gunpowder Production", CapabilityDomain.LAND_MILITARY, tier=0,
        prereqs=["basic_chemistry"],
        industries={Industry.MANUFACTURING.value: 5.0},
        practitioners=20,
        desc="Saltpetre + charcoal + sulphur. Enables firearms and cannon.")

    cap("explosives", "Explosives & Propellants", CapabilityDomain.LAND_MILITARY, tier=1,
        prereqs=["gunpowder", "advanced_chemistry"],
        industries={Industry.MANUFACTURING.value: 15.0, Industry.ENERGY.value: 10.0},
        practitioners=60, energy_cost=20.0,
        desc="Nitrocellulose, fulminate primers, advanced propellants. Enables breechloaders.")

    cap("biomass_engines", "Biomass Engines", CapabilityDomain.MERCHANT_SHIPPING, tier=2,
        prereqs=["precision_engineering", "advanced_chemistry"],
        industries={Industry.MANUFACTURING.value: 25.0, Industry.ENERGY.value: 20.0},
        practitioners=200, energy_cost=60.0,
        desc="Steam/gas engines running on charcoal, wood gas, or bio-alcohol.")

    # =========================================================================
    # NAVAL CAPABILITIES
    # =========================================================================

    cap("seagoing_sail", "Seagoing Sailing Ships", CapabilityDomain.NAVAL, tier=1,
        prereqs=["basic_metallurgy"],
        industries={Industry.CONSTRUCTION.value: 10.0, Industry.FORESTRY.value: 15.0,
                    Industry.MANUFACTURING.value: 5.0},
        practitioners=80, combat_mod=1.5,
        actions=["ocean_crossing", "long_range_trade"],
        desc="Ocean-capable wooden ships. Requires shipwrights, quality timber, cordage.")

    cap("armed_sail", "Armed Sailing Warships", CapabilityDomain.NAVAL, tier=2,
        prereqs=["seagoing_sail", "gunpowder", "basic_metallurgy"],
        industries={Industry.CONSTRUCTION.value: 15.0, Industry.MANUFACTURING.value: 15.0},
        practitioners=120, combat_mod=3.0,
        actions=["naval_bombardment"],
        desc="Warships with smoothbore cannon. Naval dominance over Tier 0-1.")

    cap("ironclad_sail", "Ironclad Auxiliary-Steam Warships", CapabilityDomain.NAVAL, tier=3,
        prereqs=["armed_sail", "advanced_metallurgy", "biomass_engines"],
        industries={Industry.CONSTRUCTION.value: 25.0, Industry.MANUFACTURING.value: 30.0,
                    Industry.ENERGY.value: 20.0, Industry.MINING.value: 20.0},
        practitioners=300, combat_mod=6.0, energy_cost=80.0,
        actions=["naval_blockade", "coastal_bombardment"],
        desc="Iron-reinforced hulls, auxiliary engines, rifled guns. Near-decisive vs sail.")

    cap("powered_warship", "Powered Armoured Warships", CapabilityDomain.NAVAL, tier=4,
        prereqs=["ironclad_sail", "explosives", "precision_engineering"],
        industries={Industry.CONSTRUCTION.value: 40.0, Industry.MANUFACTURING.value: 50.0,
                    Industry.ENERGY.value: 30.0, Industry.MINING.value: 30.0},
        practitioners=500, combat_mod=12.0, energy_cost=150.0,
        actions=["deep_ocean_projection"],
        desc="Steel warships, breechloading rifled guns, explosive shell. Absolute naval supremacy.")

    # =========================================================================
    # MERCHANT SHIPPING
    # =========================================================================

    cap("merchant_sail", "Merchant Sailing Fleet", CapabilityDomain.MERCHANT_SHIPPING, tier=1,
        prereqs=["seagoing_sail"],
        industries={Industry.CONSTRUCTION.value: 8.0, Industry.SERVICES.value: 10.0},
        practitioners=60, econ_mod=1.2,
        actions=["long_range_trade"],
        desc="Dedicated cargo ships. Reduces sea trade friction by 30%.")

    cap("merchant_steam", "Steam Merchant Fleet", CapabilityDomain.MERCHANT_SHIPPING, tier=2,
        prereqs=["merchant_sail", "biomass_engines"],
        industries={Industry.CONSTRUCTION.value: 20.0, Industry.ENERGY.value: 15.0},
        practitioners=150, econ_mod=1.4, energy_cost=50.0,
        actions=["reliable_shipping"],
        desc="Powered cargo vessels. Faster, more reliable, seasonal-independent.")

    # =========================================================================
    # LAND MILITARY
    # =========================================================================

    cap("organised_infantry", "Organised Infantry", CapabilityDomain.LAND_MILITARY, tier=1,
        prereqs=["basic_metallurgy"],
        industries={Industry.MANUFACTURING.value: 5.0, Industry.MILITARY.value: 5.0},
        practitioners=50, combat_mod=2.0,
        desc="Disciplined pike/sword infantry with metal armour. Professional soldiers.")

    cap("gunpowder_army", "Gunpowder Army", CapabilityDomain.LAND_MILITARY, tier=2,
        prereqs=["organised_infantry", "gunpowder"],
        industries={Industry.MANUFACTURING.value: 15.0, Industry.MILITARY.value: 10.0},
        practitioners=100, combat_mod=4.0,
        desc="Muskets and smoothbore cannon. Transforms warfare.")

    cap("rifled_army", "Rifled Firearms & Artillery", CapabilityDomain.LAND_MILITARY, tier=3,
        prereqs=["gunpowder_army", "precision_engineering", "explosives"],
        industries={Industry.MANUFACTURING.value: 30.0, Industry.MILITARY.value: 15.0},
        practitioners=200, combat_mod=8.0, energy_cost=30.0,
        desc="Breechloading rifles, rifled artillery, explosive shell. Devastating firepower.")

    cap("advanced_army", "Advanced Combined Arms", CapabilityDomain.LAND_MILITARY, tier=4,
        prereqs=["rifled_army", "biomass_engines"],
        industries={Industry.MANUFACTURING.value: 50.0, Industry.ENERGY.value: 25.0},
        practitioners=400, combat_mod=15.0, energy_cost=100.0,
        desc="Motor transport, rapid-fire weapons, field communications. Modern warfare.")

    # =========================================================================
    # AIR (AIRSHIPS)
    # =========================================================================

    cap("observation_balloon", "Observation Balloons", CapabilityDomain.AIR, tier=0,
        prereqs=["basic_chemistry"],
        industries={Industry.MANUFACTURING.value: 3.0},
        practitioners=15, combat_mod=1.2,
        actions=["aerial_reconnaissance"],
        desc="Hot air or hydrogen balloons for observation. Modest military advantage.")

    cap("powered_airship", "Powered Airships", CapabilityDomain.AIR, tier=2,
        prereqs=["observation_balloon", "biomass_engines", "advanced_chemistry"],
        industries={Industry.MANUFACTURING.value: 20.0, Industry.ENERGY.value: 15.0,
                    Industry.CONSTRUCTION.value: 10.0},
        practitioners=150, combat_mod=2.0, energy_cost=40.0,
        actions=["aerial_reconnaissance", "strategic_bombing"],
        desc="Powered dirigibles. Requires lightweight engines and gas production.")

    cap("military_airship", "Military Airships", CapabilityDomain.AIR, tier=3,
        prereqs=["powered_airship", "explosives"],
        industries={Industry.MANUFACTURING.value: 30.0, Industry.ENERGY.value: 20.0},
        practitioners=250, combat_mod=4.0, energy_cost=70.0,
        actions=["aerial_bombardment", "strategic_reconnaissance"],
        desc="Armed airships with bombing capability. Terrifying new weapon.")

    # =========================================================================
    # CIVILIAN / ECONOMIC
    # =========================================================================

    cap("basic_medicine", "Basic Medicine", CapabilityDomain.MEDICINE, tier=1,
        prereqs=["basic_chemistry"],
        industries={Industry.SERVICES.value: 5.0},
        practitioners=30, econ_mod=1.05,
        desc="Organised herbalism, basic sanitation, wound treatment. Reduces mortality.")

    cap("advanced_medicine", "Advanced Medicine", CapabilityDomain.MEDICINE, tier=2,
        prereqs=["basic_medicine", "advanced_chemistry"],
        industries={Industry.SERVICES.value: 15.0, Industry.MANUFACTURING.value: 5.0},
        practitioners=80, econ_mod=1.1,
        desc="Germ theory, vaccination, antisepsis, basic surgery. Major mortality reduction.")

    cap("scientific_agriculture", "Scientific Agriculture", CapabilityDomain.AGRICULTURE_TECH, tier=1,
        prereqs=["basic_chemistry", "mechanical_engineering"],
        industries={Industry.AGRICULTURE.value: 20.0, Industry.SERVICES.value: 5.0},
        practitioners=60, econ_mod=1.2,
        desc="Crop rotation, selective breeding, soil management, mechanical implements.")

    cap("industrial_agriculture", "Industrial Agriculture", CapabilityDomain.AGRICULTURE_TECH, tier=2,
        prereqs=["scientific_agriculture", "biomass_engines", "advanced_chemistry"],
        industries={Industry.AGRICULTURE.value: 40.0, Industry.ENERGY.value: 15.0},
        practitioners=150, econ_mod=1.4, energy_cost=50.0,
        desc="Mechanised farming, chemical fertilisers, advanced irrigation.")

    cap("deep_water_navigation", "Deep Water Navigation", CapabilityDomain.MERCHANT_SHIPPING, tier=0,
        prereqs=["mechanical_engineering"],
        industries={Industry.SERVICES.value: 3.0},
        practitioners=20,
        actions=["ocean_crossing"],
        desc="Compass, charts, celestial navigation. Enables open-ocean voyages.")

    cap("printing", "Printing & Literacy", CapabilityDomain.MEDICINE, tier=0,
        industries={Industry.MANUFACTURING.value: 3.0, Industry.SERVICES.value: 3.0},
        practitioners=20, econ_mod=1.05,
        desc="Movable type printing. Accelerates knowledge diffusion and education.")

    return caps


# =============================================================================
# Starting capabilities by development level
# =============================================================================

def get_starting_capabilities(level: str) -> list[str]:
    """Get a list of capability IDs for a given development level.
    
    Levels:
        'primitive':   No capabilities (tribal/subsistence)
        'basic':       Basic metallurgy, basic chemistry
        'medieval':    + organised infantry, seagoing sail, printing
        'early_modern': + gunpowder, armed sail, mechanical engineering
        'industrial':  + advanced metallurgy, precision eng, biomass engines
    """
    levels = {
        "primitive": [],
        "basic": [
            "basic_metallurgy", "basic_chemistry", "printing",
        ],
        "medieval": [
            "basic_metallurgy", "basic_chemistry", "printing",
            "organised_infantry", "seagoing_sail", "merchant_sail",
            "mechanical_engineering", "deep_water_navigation",
            "basic_medicine",
        ],
        "early_modern": [
            "basic_metallurgy", "basic_chemistry", "printing",
            "organised_infantry", "seagoing_sail", "merchant_sail",
            "mechanical_engineering", "deep_water_navigation",
            "basic_medicine", "gunpowder", "gunpowder_army",
            "armed_sail", "solar_concentrators", "observation_balloon",
            "scientific_agriculture",
        ],
        "industrial": [
            "basic_metallurgy", "advanced_metallurgy",
            "basic_chemistry", "advanced_chemistry",
            "printing", "mechanical_engineering", "precision_engineering",
            "solar_concentrators", "biomass_engines",
            "organised_infantry", "gunpowder", "gunpowder_army", "rifled_army",
            "seagoing_sail", "armed_sail", "ironclad_sail",
            "merchant_sail", "merchant_steam",
            "deep_water_navigation",
            "basic_medicine", "advanced_medicine",
            "observation_balloon", "powered_airship",
            "explosives", "scientific_agriculture", "industrial_agriculture",
        ],
    }
    return levels.get(level, levels["basic"])
