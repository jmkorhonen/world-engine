"""
World Engine — World State (Top-Level Container)

The WorldState is the complete, serialisable state of the simulation.
It is designed to be:
    - Queryable: any component accessible by ID
    - Serialisable: for save/load and LLM umpire integration
    - Forkable: snapshot and branch for scenario exploration
    - Auditable: every tick produces a narrative event log

The simulation layer (future) takes a WorldState and produces
a new WorldState + EventLog. Pure function:
    (WorldState, Actions, Seed) → (WorldState, EventLog)
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from typing import Optional

from world_engine.enums import Season
from world_engine.models.region import Region
from world_engine.models.connection import Connection
from world_engine.models.polity import Polity
from world_engine.models.diplomacy import DiplomacyState
from world_engine.models.technology import Capability
from world_engine.models.economy import SpecialCultivar


@dataclass
class Event:
    """A structured event produced by the simulation.
    
    Events form the narrative log — human-readable and LLM-readable
    records of what happened and why. Essential for worldbuilding
    output, debugging, and umpire integration.
    """
    year: float
    season: Season
    category: str               # "economy", "military", "culture", "environment", etc.
    severity: str = "info"      # "info", "warning", "crisis", "catastrophe"
    region_id: Optional[str] = None
    polity_id: Optional[str] = None
    summary: str = ""           # One-line description
    detail: str = ""            # Fuller narrative
    tags: list[str] = field(default_factory=list)

    # Quantitative data for the event (optional, for analysis)
    data: dict = field(default_factory=dict)


@dataclass
class WorldState:
    """Complete simulation state.
    
    All model state lives here. The simulation layer advances
    this state each tick without side effects.
    """

    # --- Time ---
    year: float = 0.0
    season: Season = Season.SPRING
    tick: int = 0                       # Total ticks elapsed

    # --- Spatial graph ---
    regions: dict[str, Region] = field(default_factory=dict)
    connections: dict[str, Connection] = field(default_factory=dict)

    # --- Polities ---
    polities: dict[str, Polity] = field(default_factory=dict)

    # --- Diplomacy (inter-polity) ---
    diplomacy: DiplomacyState = field(default_factory=DiplomacyState)

    # --- Global registries ---
    # Capability definitions (shared across all regions)
    capability_registry: dict[str, Capability] = field(default_factory=dict)

    # Special cultivar definitions (shared; regions check if they can grow them)
    cultivar_registry: dict[str, SpecialCultivar] = field(default_factory=dict)

    # --- Event log (current tick) ---
    events: list[Event] = field(default_factory=list)

    # --- History (accumulated event log) ---
    # NOTE: For long simulations, consider writing to disk periodically
    # rather than keeping all history in memory.
    history: list[Event] = field(default_factory=list)

    # --- Random state ---
    # Seed for reproducibility. The simulation layer should use this
    # to initialise its RNG so that runs are deterministic.
    random_seed: int = 42

    # --- Metadata ---
    world_name: str = "Unnamed World"
    description: str = ""
    config: dict = field(default_factory=dict)  # Model parameters / settings

    # =========================================================================
    # Time management
    # =========================================================================

    def advance_season(self):
        """Move to the next season (called by simulation layer)."""
        current = self.season.value
        if current == 3:  # Winter → Spring of next year
            self.season = Season.SPRING
            self.year += 1.0
        else:
            self.season = Season(current + 1)
        self.tick += 1

    @property
    def is_annual_tick(self) -> bool:
        """Is this the 4th-season (annual update) tick?"""
        return self.season == Season.WINTER

    @property
    def date_string(self) -> str:
        """Human-readable date."""
        return f"Year {int(self.year)}, {self.season.name.capitalize()}"

    # =========================================================================
    # Queries (for interface / umpire layer)
    # =========================================================================

    def get_region(self, region_id: str) -> Optional[Region]:
        return self.regions.get(region_id)

    def get_polity(self, polity_id: str) -> Optional[Polity]:
        return self.polities.get(polity_id)

    def get_connection(self, conn_id: str) -> Optional[Connection]:
        return self.connections.get(conn_id)

    def get_regions_of_polity(self, polity_id: str) -> list[Region]:
        """Get all regions controlled by a polity."""
        return [
            r for r in self.regions.values()
            if r.polity_id == polity_id
        ]

    def get_neighbors(self, region_id: str) -> list[Region]:
        """Get all regions connected to a given region."""
        region = self.regions.get(region_id)
        if not region:
            return []
        return [
            self.regions[nid] for nid in region.neighbor_ids
            if nid in self.regions
        ]

    def get_connections_for_region(self, region_id: str) -> list[Connection]:
        """Get all edges touching a region."""
        return [
            c for c in self.connections.values()
            if c.region_a_id == region_id or c.region_b_id == region_id
        ]

    def get_active_polities(self) -> list[Polity]:
        return [p for p in self.polities.values() if p.is_active]

    def get_active_wars(self) -> list:
        return list(self.diplomacy.active_wars.values())

    # =========================================================================
    # State management
    # =========================================================================

    def snapshot(self) -> WorldState:
        """Create a deep copy of the current state.
        
        Used for scenario forking, rollback, and umpire reasoning.
        """
        return copy.deepcopy(self)

    def add_event(self, event: Event):
        """Add an event to the current tick's log."""
        self.events.append(event)

    def flush_events(self):
        """Move current events to history and clear the buffer."""
        self.history.extend(self.events)
        self.events = []

    # =========================================================================
    # Summary (for narrative output / umpire)
    # =========================================================================

    def world_summary(self) -> dict:
        """High-level world state summary.
        
        Designed for human/LLM consumption.
        """
        active_polities = self.get_active_polities()
        return {
            "date": self.date_string,
            "tick": self.tick,
            "num_regions": len(self.regions),
            "num_polities": len(active_polities),
            "total_population": sum(
                r.total_population for r in self.regions.values()
            ),
            "active_wars": len(self.diplomacy.active_wars),
            "polities": [
                {
                    "id": p.id,
                    "name": p.name,
                    "regions": p.num_regions,
                    "stability_risk": round(p.stability_risk, 2),
                }
                for p in active_polities
            ],
            "recent_events": [
                {"summary": e.summary, "severity": e.severity}
                for e in self.events[-10:]  # Last 10 events
            ],
        }
