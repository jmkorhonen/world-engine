"""
World Engine — Shared Enumerations

All categorical types used across model layers.
"""

from enum import Enum, auto


class Season(Enum):
    """Four seasons per year. Tick resolution."""
    SPRING = 0
    SUMMER = 1
    AUTUMN = 2
    WINTER = 3


# =============================================================================
# Environment
# =============================================================================

class BiomeType(Enum):
    """Primary biome classification for a region."""
    TROPICAL_FOREST = auto()
    TEMPERATE_FOREST = auto()
    BOREAL_FOREST = auto()
    GRASSLAND = auto()
    SAVANNA = auto()
    SHRUBLAND = auto()
    WETLAND = auto()
    DESERT = auto()
    TUNDRA = auto()
    ALPINE = auto()


class TerrainType(Enum):
    """Terrain features present in a region (a region may have a mix)."""
    PLAINS = auto()
    HILLS = auto()
    MOUNTAINS = auto()
    RIVER_VALLEY = auto()
    COASTAL = auto()
    ISLAND = auto()
    DELTA = auto()
    LAKE = auto()


class EdgeType(Enum):
    """Connection type between regions."""
    LAND_BORDER = auto()
    MOUNTAIN_PASS = auto()
    NAVIGABLE_RIVER = auto()
    COASTAL_SEA_ROUTE = auto()
    OPEN_OCEAN_ROUTE = auto()
    STRAIT = auto()


# =============================================================================
# Economy
# =============================================================================

class Industry(Enum):
    """Nine productive sectors.
    
    Chosen to create meaningful economic differentiation while
    remaining tractable for the I-O matrix (9×9 = 81 coefficients).
    """
    AGRICULTURE = 0
    FORESTRY = 1       # Forestry / Biomass
    FISHERIES = 2      # Fisheries / Aquaculture
    MINING = 3         # Mining / Extraction
    ENERGY = 4         # Energy Conversion
    MANUFACTURING = 5
    CONSTRUCTION = 6
    SERVICES = 7
    MILITARY = 8

    @property
    def productive(self) -> bool:
        """Military consumes resources without productive output."""
        return self != Industry.MILITARY


NUM_INDUSTRIES = len(Industry)


class ResourceType(Enum):
    """Tracked resource categories.
    
    Tier 1 (universal): FOOD, TIMBER, FRESHWATER
    Tier 2 (localised): HYDROPOWER, MARINE_HARVEST, COMMON_METALS,
                        RARE_METALS, BUILDING_STONE
    Tier 3 (derived):   MANUFACTURED_GOODS, REFINED_MATERIALS, CHEMICALS
    """
    # Tier 1 — universal, tightly coupled to environment
    FOOD = auto()
    TIMBER = auto()           # Timber and biomass fuel
    FRESHWATER = auto()

    # Tier 2 — localised, geography-dependent
    HYDROPOWER = auto()       # Energy potential, not a stock
    MARINE_HARVEST = auto()   # Fish, shellfish, seaweed
    COMMON_METALS = auto()    # Iron, copper, tin
    RARE_METALS = auto()      # Precious / scarce metals
    BUILDING_STONE = auto()

    # Tier 3 — derived from industrial processes
    MANUFACTURED_GOODS = auto()
    REFINED_MATERIALS = auto()  # Charcoal, processed metals, textiles
    CHEMICALS = auto()          # Dyes, medicines, explosives, fuels


class EnergySource(Enum):
    """Primary energy sources available in the setting."""
    HUMAN_LABOUR = auto()     # Muscle power
    ANIMAL_LABOUR = auto()    # Draft animals
    BIOMASS_COMBUSTION = auto()  # Wood, charcoal, biofuel
    HYDROPOWER = auto()       # Water mills, turbines
    WIND = auto()             # Windmills, sails
    SOLAR_THERMAL = auto()    # Concentrating furnaces


class Commodity(Enum):
    """Tradeable commodity categories.
    
    Each maps to one or more industries' output and has distinct
    transport costs and trade value.
    
    Trade value (relative, FOOD=1.0):
        FOOD=1.0, TIMBER=1.2, METALS=3.0, MANUFACTURES=5.0,
        CHEMICALS=4.0, LUXURIES=10.0
    
    Transport cost multiplier (heavier/bulkier = higher):
        FOOD=1.0, TIMBER=1.5, METALS=2.0, MANUFACTURES=0.8,
        CHEMICALS=0.6, LUXURIES=0.3
    """
    FOOD = 0            # Agriculture + fisheries
    TIMBER = 1          # Forestry
    METALS = 2          # Mining (common + rare)
    MANUFACTURES = 3    # Manufacturing output
    CHEMICALS = 4       # Refined fuels, dyes, medicines
    LUXURIES = 5        # Specialty cultivars, rare metals, fine goods


NUM_COMMODITIES = len(Commodity)

# Trade value per tonne (relative, food = 1.0)
COMMODITY_VALUE = {
    Commodity.FOOD: 1.0,
    Commodity.TIMBER: 1.2,
    Commodity.METALS: 3.0,
    Commodity.MANUFACTURES: 5.0,
    Commodity.CHEMICALS: 4.0,
    Commodity.LUXURIES: 10.0,
}

# Transport cost multiplier (higher = harder to move)
COMMODITY_TRANSPORT_COST = {
    Commodity.FOOD: 1.0,
    Commodity.TIMBER: 1.5,
    Commodity.METALS: 2.0,
    Commodity.MANUFACTURES: 0.8,
    Commodity.CHEMICALS: 0.6,
    Commodity.LUXURIES: 0.3,
}


# =============================================================================
# Demographics
# =============================================================================

class SkillLevel(Enum):
    """Population skill stratification.
    
    Three levels, following EUROGREEN's approach but simplified.
    What matters for century-scale simulation is the labour force
    composition, not detailed occupational classification.
    """
    UNSKILLED = 0
    SKILLED = 1
    ELITE = 2       # Educated / ruling class


# =============================================================================
# Culture & Opinion
# =============================================================================

class CulturalAxis(Enum):
    """Continuous opinion/value dimensions.
    
    Each axis runs from -1.0 (left label) to +1.0 (right label).
    Kept to 4 dimensions for tractability; can extend later.
    """
    TRADITIONALISM_REFORMISM = 0       # -1 = traditionalist, +1 = reformist
    MILITARISM_PACIFISM = 1            # -1 = militarist, +1 = pacifist
    COLLECTIVISM_INDIVIDUALISM = 2     # -1 = collectivist, +1 = individualist
    INSULARITY_COSMOPOLITANISM = 3     # -1 = insular, +1 = cosmopolitan


NUM_CULTURAL_AXES = len(CulturalAxis)


# =============================================================================
# Technology
# =============================================================================

class CapabilityDomain(Enum):
    """Domains for capability tiers."""
    NAVAL = auto()
    LAND_MILITARY = auto()
    AIR = auto()
    MERCHANT_SHIPPING = auto()
    AGRICULTURE_TECH = auto()
    MEDICINE = auto()
    CHEMICAL_INDUSTRY = auto()


# =============================================================================
# Polity & Diplomacy
# =============================================================================

class WarPhase(Enum):
    """Phases of a structured war process."""
    TENSION = auto()
    MOBILISATION = auto()
    ACTIVE_CONFLICT = auto()
    RESOLUTION = auto()


class GovernanceAxis(Enum):
    """Dimensions of governance space.
    
    Each runs from 0.0 to 1.0.
    """
    CENTRALISATION = 0      # 0 = loose confederation, 1 = absolute centralised
    INCLUSIVITY = 1         # 0 = extractive, 1 = inclusive (Acemoglu & Robinson)
    COLLECTIVE_DECISION = 2 # 0 = autocratic, 1 = fully collective


NUM_GOVERNANCE_AXES = len(GovernanceAxis)
