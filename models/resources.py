"""
World Engine — Non-Renewable Resource Data Model

Models metals as recyclable pools with dissipative losses, and
phosphorus as a circular-economy flow variable.

Source: [CAL3] Resources and Bioengineering at 10,000 CE

Key design:
    - Each region has metal stocks (tonnes) that decay per use cycle
    - Metals with geological backstops (iron, aluminum) can be
      extracted from low-grade ore at higher energy cost
    - Phosphorus flows: soil ↔ crop ↔ population ↔ waste → (collection) → soil
    - Leakage from the P cycle to waterways is the binding loss
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto


class MetalType(Enum):
    """Metal categories relevant to a renewable-energy civilisation."""
    IRON = auto()         # Structural, tools, weapons
    COPPER = auto()       # Conductors, alloys (bronze, brass)
    PRECIOUS = auto()     # Gold + silver (currency, decoration, electronics)
    ALLOYING = auto()     # Nickel, chromium, tungsten, manganese (steel alloys)


# Per-cycle dissipative loss rates (fraction lost per use cycle)
# Source: [CAL3] — Charpentier Poncelet et al. 2022
METAL_LOSS_PER_CYCLE = {
    MetalType.IRON: 0.02,       # 2% — corrosion, wear
    MetalType.COPPER: 0.05,     # 5% — thin wire, dispersive alloys
    MetalType.PRECIOUS: 0.005,  # 0.5% — chemically inert, high value
    MetalType.ALLOYING: 0.08,   # 8% — mixed into steels, hard to separate
}

# Use cycle duration (years between recycling events)
METAL_CYCLE_YEARS = {
    MetalType.IRON: 30,
    MetalType.COPPER: 25,
    MetalType.PRECIOUS: 30,
    MetalType.ALLOYING: 25,
}

# Whether this metal has a geological backstop (low-grade extraction possible)
METAL_HAS_BACKSTOP = {
    MetalType.IRON: True,       # 5% of Earth's crust
    MetalType.COPPER: False,    # No economic low-grade source
    MetalType.PRECIOUS: False,  # No backstop
    MetalType.ALLOYING: False,  # Mixed; some elements have none
}

# Energy cost to extract from backstop vs recycling (multiplier)
METAL_BACKSTOP_ENERGY_MULT = {
    MetalType.IRON: 3.0,        # Laterite ore requires ~3× recycling energy
    MetalType.COPPER: 0,        # No backstop
    MetalType.PRECIOUS: 0,
    MetalType.ALLOYING: 0,
}


@dataclass
class RegionalResources:
    """Non-renewable resource state for a region.
    
    Metal stocks are in tonnes. Phosphorus is in tonnes of P element.
    """

    # --- Metal pools (tonnes) ---
    # Initialised based on region type and ancient ruins
    metal_stocks: dict[int, float] = field(default_factory=dict)

    # Backstop extraction this season (tonnes from low-grade ore)
    backstop_extraction: dict[int, float] = field(default_factory=dict)

    # --- Phosphorus cycling ---
    # Soil phosphorus (tonnes P in agricultural soil)
    soil_phosphorus: float = 100.0

    # P collection efficiency: fraction of human/animal waste returned to soil
    # Range: 0.0 (none, modern linear economy) to 0.90 (excellent closed loop)
    # Default 0.85 for 10,000 CE society with scientific waste management
    phosphorus_collection_efficiency: float = 0.85

    # P leakage rate: fraction of soil P lost to waterways per year
    # Source: [CAL3] — well-managed: 0.5–1%; careless: 2–5%
    phosphorus_leakage_rate: float = 0.01

    # P demand per capita per year (kg P element)
    # Human body needs ~1.0 g P/day = 0.365 kg/yr; crops need ~20 kg P/ha
    # At 0.1 ha per person → 2.0 kg P/person/yr from soil
    phosphorus_per_capita_year: float = 2.0  # kg

    # Natural P input from rock weathering (kg/ha/yr)
    # Very slow: 0.05–0.5 kg P/ha/yr
    phosphorus_weathering_rate: float = 0.1  # kg/ha/yr

    # --- Derived ---
    # Phosphorus adequacy: soil_P / demand (1.0 = adequate)
    phosphorus_adequacy: float = 1.0

    # Metal scarcity index per type (1.0 = abundant, 0.0 = exhausted)
    metal_availability: dict[int, float] = field(default_factory=dict)

    # Urban mining bonus (one-time stock from ancient ruins)
    urban_mining_remaining: float = 0.0

    def __post_init__(self):
        if not self.metal_stocks:
            self.metal_stocks = {m.value: 0.0 for m in MetalType}
        if not self.backstop_extraction:
            self.backstop_extraction = {m.value: 0.0 for m in MetalType}
        if not self.metal_availability:
            self.metal_availability = {m.value: 1.0 for m in MetalType}


def create_regional_resources(
    population: int,
    has_iron_deposits: bool = False,
    has_copper_deposits: bool = False,
    has_precious_deposits: bool = False,
    has_ancient_ruins: bool = True,
    fertile_hectares: float = 5000.0,
) -> RegionalResources:
    """Factory for initialising regional resources.
    
    Default assumes a region in the 10,000 CE setting with some
    recycled metal stocks and closed-loop phosphorus.
    """
    res = RegionalResources()

    # Base metal stocks (tonnes) — from recycling economy
    # A region of ~10,000 people at ~500 kg iron/capita = 5,000 t
    pop_factor = population / 10000.0
    res.metal_stocks[MetalType.IRON.value] = 5000 * pop_factor
    res.metal_stocks[MetalType.COPPER.value] = 200 * pop_factor
    res.metal_stocks[MetalType.PRECIOUS.value] = 2 * pop_factor
    res.metal_stocks[MetalType.ALLOYING.value] = 100 * pop_factor

    # Regional deposits add to stocks
    if has_iron_deposits:
        res.metal_stocks[MetalType.IRON.value] += 10000
    if has_copper_deposits:
        res.metal_stocks[MetalType.COPPER.value] += 2000
    if has_precious_deposits:
        res.metal_stocks[MetalType.PRECIOUS.value] += 50

    # Ancient ruins provide one-time bonus
    if has_ancient_ruins:
        res.urban_mining_remaining = 500 * pop_factor  # Mixed metals

    # Phosphorus: ~20 kg P/ha in topsoil is typical
    res.soil_phosphorus = fertile_hectares * 20.0 / 1000.0  # Convert to tonnes

    return res
