"""
World Engine — Economy Layer Data Model

Simplified input–output framework inspired by EUROGREEN (D'Alessandro
et al. 2020), adapted for multi-region physical accounting.

Key differences from EUROGREEN:
    - Primarily physical units (tonnes, joules) not monetary
    - Multi-region with endogenous trade
    - 9 sectors tailored to pre-industrial / renewable economy
    - Materials efficiency (μ) added alongside labour (λ) and energy (η)

Units:
    - Output: abstract "production units" per season, convertible to
      physical quantities via sector-specific conversion factors
    - Energy: GJ (gigajoules) per season
    - Capital: dimensionless stock (depreciates, augmented by investment)
    - Prices: relative exchange ratios (no currency unit; a numeraire
      good can be chosen per polity)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from typing import Optional

from world_engine.enums import Industry, EnergySource, NUM_INDUSTRIES


@dataclass
class IndustryState:
    """State of a single industry within a region.
    
    Each region has one IndustryState per Industry enum value.
    """
    industry: Industry

    # --- Production ---
    output: float = 0.0                 # Production units this season
    capacity: float = 0.0               # Full-capacity output
    capacity_utilisation: float = 0.75  # Actual / full-capacity (0–1)

    # --- Capital stock ---
    capital_stock: float = 0.0          # Productive infrastructure
    depreciation_rate: float = 0.035    # Per year (~1% per season)
    investment: float = 0.0             # New capital added this season

    # --- Labour ---
    employment: int = 0                 # Workers employed
    employment_by_skill: dict[int, int] = field(
        default_factory=lambda: {0: 0, 1: 0, 2: 0}  # Indexed by SkillLevel.value
    )

    # --- Energy consumption ---
    energy_demand: float = 0.0          # GJ this season
    energy_by_source: dict[int, float] = field(
        default_factory=lambda: {s.value: 0.0 for s in EnergySource}
    )

    # --- Prices ---
    price_level: float = 1.0           # Relative price index
    markup: float = 0.1               # Price = (1 + markup) × unit cost


@dataclass
class SpecialCultivar:
    """A location-specific biological resource.
    
    Uses trait-matching: each cultivar has growth requirements
    (temperature range, precipitation range, soil fertility minimum)
    that are matched against region climate/soil profiles.
    
    This is extensible: new cultivars are defined by their requirements,
    not by hardcoding geography.
    """
    id: str                                 # Unique identifier
    name: str                               # Human-readable name
    category: str = ""                      # E.g. "dye", "fibre", "medicinal", "spice"

    # Growth requirements
    temp_min: float = 5.0                   # °C, growing season average
    temp_max: float = 35.0
    precip_min: float = 300.0               # mm per growing season
    precip_max: float = 2000.0
    soil_fertility_min: float = 0.3         # Minimum soil fertility (0–1)
    requires_coastal: bool = False

    # Production
    yield_per_hectare: float = 1.0          # Tonnes/hectare at optimal conditions
    labour_intensity: float = 1.0           # Relative to basic agriculture
    trade_value: float = 5.0               # Relative value (food = 1.0)


@dataclass
class TradeGood:
    """A good being traded between regions.
    
    Trade goods correspond to ResourceType categories but carry
    quantity and price information for the trade flow calculation.
    """
    resource_type: int      # ResourceType.value
    quantity: float = 0.0   # Physical units
    price: float = 1.0      # Relative price at origin


@dataclass
class EconomyState:
    """Full economic state for a single region.
    
    The I-O matrix (technical coefficients) is stored as a numpy array
    for efficient computation. Entry a[i,j] represents how much output
    from industry i is required per unit of output in industry j.
    """

    # --- Industry states ---
    industries: dict[int, IndustryState] = field(default_factory=dict)

    # --- Input-Output matrix (9×9) ---
    # Initialised to zeros; configured during world setup.
    # a_coefficients[i, j] = input from industry i per unit output of industry j
    # ASSUMPTION: This is a key parameter requiring calibration.
    # For the initial prototype, we use rough estimates inspired by
    # pre-industrial economies. See design doc Section 4.3.
    _io_matrix: Optional[np.ndarray] = field(default=None, repr=False)

    # --- Aggregate accounting ---
    total_output: float = 0.0           # Sum of all industry outputs
    total_energy_supply: float = 0.0    # GJ available this season
    total_energy_demand: float = 0.0    # GJ required this season
    energy_deficit: float = 0.0         # Shortfall (constrains production)

    # --- Resource stocks (physical quantities) ---
    food_stock: float = 0.0             # Tonnes of grain-equivalent
    timber_stock: float = 0.0           # Cubic metres
    freshwater_stock: float = 0.0       # Megalitres
    common_metal_stock: float = 0.0     # Tonnes
    rare_metal_stock: float = 0.0       # Tonnes
    manufactured_goods_stock: float = 0.0
    refined_materials_stock: float = 0.0
    chemicals_stock: float = 0.0

    # --- Food security ---
    food_demand: float = 0.0            # Tonnes needed for population this season
    food_surplus: float = 0.0           # Stock - demand (negative = famine risk)
    granary_reserves: float = 0.0       # Strategic reserves (seasons of supply)

    # --- Energy budget by source ---
    energy_supply_by_source: dict[int, float] = field(
        default_factory=lambda: {s.value: 0.0 for s in EnergySource}
    )

    # --- Trade ---
    trade_balance: float = 0.0          # Net exports - imports (in value terms)
    terms_of_trade: float = 1.0         # Export price / import price ratio
    exports: list[TradeGood] = field(default_factory=list)
    imports: list[TradeGood] = field(default_factory=list)

    # --- Commodity balances (per Commodity enum) ---
    # Production, consumption, surplus, imports, exports per commodity
    # Indexed by Commodity.value (0-5)
    commodity_production: dict[int, float] = field(default_factory=dict)
    commodity_consumption: dict[int, float] = field(default_factory=dict)
    commodity_surplus: dict[int, float] = field(default_factory=dict)
    commodity_imports: dict[int, float] = field(default_factory=dict)
    commodity_exports: dict[int, float] = field(default_factory=dict)
    commodity_stocks: dict[int, float] = field(default_factory=dict)

    # Trade income (value units): exports × value - imports × value
    trade_income: float = 0.0
    # Import dependency: fraction of critical inputs sourced from imports
    import_dependency: float = 0.0

    # --- Special cultivars produced in this region ---
    cultivar_production: dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        """Initialise industries and I-O matrix if not provided."""
        if not self.industries:
            self.industries = {
                ind.value: IndustryState(industry=ind)
                for ind in Industry
            }
        if self._io_matrix is None:
            self._io_matrix = np.zeros(
                (NUM_INDUSTRIES, NUM_INDUSTRIES), dtype=np.float64
            )

    @property
    def io_matrix(self) -> np.ndarray:
        """The I-O technical coefficients matrix."""
        if self._io_matrix is None:
            self._io_matrix = np.zeros(
                (NUM_INDUSTRIES, NUM_INDUSTRIES), dtype=np.float64
            )
        return self._io_matrix

    @io_matrix.setter
    def io_matrix(self, value: np.ndarray):
        assert value.shape == (NUM_INDUSTRIES, NUM_INDUSTRIES)
        self._io_matrix = value

    @property
    def energy_constrained(self) -> bool:
        """Is production limited by energy supply?"""
        return self.energy_deficit > 0

    @property
    def food_secure(self) -> bool:
        """Does the region have adequate food this season?"""
        return self.food_surplus >= 0
