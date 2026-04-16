"""
World Engine — Region Data Model

A Region is a node in the world graph, aggregating state from
all simulation layers. It is the fundamental spatial unit.

Regions are generated from a map (e.g., Voronoi tessellation)
but the simulation runs on the graph structure, not the geometry.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from world_engine.models.environment import EnvironmentState
from world_engine.models.economy import EconomyState
from world_engine.models.demographics import PopulationState
from world_engine.models.culture import CultureState
from world_engine.models.technology import TechnologyState
from world_engine.models.resources import RegionalResources


@dataclass
class Region:
    """A geographic region — the fundamental node in the world graph.
    
    Each region aggregates state from all simulation layers.
    The simulation advances each layer per-region (with inter-region
    coupling handled through edges).
    """
    id: str
    name: str = ""

    # --- Geographic position (for visualisation / map display) ---
    # Not used in simulation logic (that runs on the graph).
    latitude: float = 0.0
    longitude: float = 0.0

    # --- Layer states ---
    environment: EnvironmentState = field(default_factory=EnvironmentState)
    economy: EconomyState = field(default_factory=EconomyState)
    population: PopulationState = field(default_factory=PopulationState)
    culture: CultureState = field(default_factory=CultureState)
    technology: TechnologyState = field(default_factory=TechnologyState)
    resources: RegionalResources = field(default_factory=RegionalResources)

    # --- Polity affiliation ---
    polity_id: Optional[str] = None     # Which polity controls this region
    is_contested: bool = False          # Claimed by multiple polities
    is_uncontrolled: bool = True        # No polity controls this region

    # --- Connected region IDs ---
    # Maintained for quick traversal; edges carry the details.
    neighbor_ids: list[str] = field(default_factory=list)

    # --- Infrastructure ---
    # Improvements that modify edge properties or local production
    has_port: bool = False
    port_quality: float = 0.0           # 0–1, affects naval/trade capacity
    road_quality: float = 0.0           # 0–1, affects land transport friction
    irrigation_level: float = 0.0       # 0–1, affects agricultural output
    fortification_level: float = 0.0    # 0–1, affects defensive combat modifier

    # --- Narrative tags ---
    # Freeform tags for event generation and narrative output
    tags: list[str] = field(default_factory=list)

    @property
    def is_coastal(self) -> bool:
        return self.environment.is_coastal

    @property
    def total_population(self) -> int:
        return self.population.total_population

    @property
    def is_food_secure(self) -> bool:
        return self.economy.food_secure

    @property
    def is_environmentally_stressed(self) -> bool:
        return self.environment.is_environmentally_stressed

    def summary(self) -> dict:
        """Return a human/LLM-readable summary of region state.
        
        Designed for the narrative log and future umpire integration.
        """
        return {
            "id": self.id,
            "name": self.name,
            "polity": self.polity_id,
            "population": self.total_population,
            "food_secure": self.is_food_secure,
            "env_stressed": self.is_environmentally_stressed,
            "biome": self.environment.biome.name,
            "urbanisation": self.population.urbanisation_rate,
            "elite_overproduction": self.population.has_elite_overproduction,
            "polarisation": self.culture.polarisation,
            "num_factions": len(self.culture.factions),
        }
