"""
World Engine — Environment Layer Data Model

Represents the biophysical substrate constraining all human activity.
Core framework: Human Appropriation of Net Primary Production (HANPP).

Units:
    - NPP: tonnes of dry biomass equivalent per year
    - Soil fertility: 0.0–1.0 (fraction of maximum)
    - Forest cover: 0.0–1.0 (fraction of potential)
    - Water availability: 0.0–1.0 (fraction of climate-determined max)
    - Marine health: 0.0–1.0 (fraction of undisturbed state)
    - Resilience: 0.0–1.0 (distance from regime-shift threshold)
    - Temperature: degrees Celsius
    - Precipitation: mm per season
    - Solar irradiance: relative index 0.0–1.0
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from world_engine.enums import BiomeType, TerrainType, Season


@dataclass
class ClimateParams:
    """Climate parameters for a region. Relatively static.
    
    These drive Potential NPP and determine which biomes and
    special cultivars can exist in the region.
    
    Seasonal values are 4-element lists indexed by Season.value.
    """

    # Annual averages
    solar_irradiance: float = 0.5       # 0–1 relative index (equator ~1.0, poles ~0.2)
    mean_annual_temp: float = 15.0      # °C
    annual_precipitation: float = 800.0  # mm/year total

    # Seasonal variation (indexed by Season.value: spring, summer, autumn, winter)
    temp_by_season: list[float] = field(
        default_factory=lambda: [12.0, 22.0, 14.0, 4.0]
    )
    precip_by_season: list[float] = field(
        default_factory=lambda: [200.0, 150.0, 200.0, 250.0]
    )
    wind_strength: float = 0.5          # 0–1 relative (affects wind energy, sailing)

    # Long-term variability (for multi-decadal climate oscillations)
    climate_trend: float = 0.0          # Slow drift applied per year to temperature
    variability: float = 0.1            # Magnitude of random annual fluctuation


@dataclass
class EnvironmentState:
    """Full environmental state for a single region.
    
    NOTE on regime shifts: When resilience drops below a critical
    threshold (configurable, default ~0.2), perturbations can trigger
    rapid, hard-to-reverse state changes. The simulation layer will
    implement this as nonlinear degradation acceleration.
    """

    # --- Terrain (static after world generation) ---
    terrain_types: list[TerrainType] = field(default_factory=list)
    terrain_weights: list[float] = field(default_factory=list)  # Same length, sums to 1.0
    area_hectares: float = 100_000.0    # Total region area
    elevation_mean: float = 100.0       # metres above sea level
    is_coastal: bool = False
    has_navigable_river: bool = False
    river_flow_index: float = 0.0       # 0–1, for hydropower potential

    # --- Climate (slowly varying) ---
    climate: ClimateParams = field(default_factory=ClimateParams)
    biome: BiomeType = BiomeType.TEMPERATE_FOREST

    # --- Ecosystem stocks (dynamic, 0.0–1.0) ---
    # Each represents current level as fraction of region's maximum
    soil_fertility: float = 0.8
    forest_cover: float = 0.7
    water_availability: float = 0.8
    marine_ecosystem_health: float = 0.8    # Only meaningful if is_coastal
    ecosystem_resilience: float = 0.8       # Meta-variable: distance from regime shift

    # --- NPP accounting (tonnes dry biomass equivalent / year) ---
    # These are computed each tick by the simulation layer
    potential_npp: float = 0.0      # What ecosystem would produce undisturbed
    actual_npp: float = 0.0         # After ecosystem health modifiers
    hanpp: float = 0.0              # Human appropriation this tick
    hanpp_ratio: float = 0.0        # hanpp / actual_npp (key sustainability indicator)

    # --- Hydropower (derived from terrain + river flow) ---
    hydropower_potential: float = 0.0   # MW-equivalent, computed from elevation × river_flow

    # --- Land use (hectares, must sum to ≤ area_hectares) ---
    land_agriculture: float = 0.0
    land_forest_managed: float = 0.0    # Managed forestry (subset of forest cover area)
    land_urban: float = 0.0
    land_wild: float = 0.0             # Unmanaged / wilderness

    # --- Mineral endowments (finite stocks, tonnes) ---
    common_metal_deposits: float = 0.0
    rare_metal_deposits: float = 0.0
    building_stone_deposits: float = 1e9  # Effectively unlimited for most regions

    # --- Upstream/downstream coupling ---
    # IDs of regions upstream and downstream (for river system coupling)
    upstream_region_ids: list[str] = field(default_factory=list)
    downstream_region_ids: list[str] = field(default_factory=list)

    # --- Shared marine zones ---
    # ID of shared marine ecosystem (if coastal), for commons-problem dynamics
    marine_zone_id: Optional[str] = None

    @property
    def land_available(self) -> float:
        """Unallocated land in hectares."""
        used = (self.land_agriculture + self.land_forest_managed
                + self.land_urban)
        return max(0.0, self.area_hectares - used)

    @property
    def is_environmentally_stressed(self) -> bool:
        """Quick check: is this region approaching ecological limits?"""
        return (self.hanpp_ratio > 0.6
                or self.soil_fertility < 0.4
                or self.ecosystem_resilience < 0.3)
