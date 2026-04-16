"""
World Engine — Data Model Classes

All simulation state is represented by dataclasses in this package.
Every object is designed to be serialisable (via dataclasses_json or
similar) and queryable, supporting future LLM umpire integration.
"""

from world_engine.models.environment import ClimateParams, EnvironmentState
from world_engine.models.economy import (
    IndustryState, EconomyState, SpecialCultivar, TradeGood
)
from world_engine.models.demographics import Cohort, PopulationState
from world_engine.models.culture import (
    CulturalTraits, IdentityAttributes, Faction, CultureState
)
from world_engine.models.technology import (
    TechProfile, Capability, TechnologyState
)
from world_engine.models.polity import Polity
from world_engine.models.diplomacy import (
    DiplomaticRelation, Alliance, War, DiplomacyState
)
from world_engine.models.region import Region
from world_engine.models.connection import Connection
from world_engine.models.world import WorldState

__all__ = [
    "ClimateParams", "EnvironmentState",
    "IndustryState", "EconomyState", "SpecialCultivar", "TradeGood",
    "Cohort", "PopulationState",
    "CulturalTraits", "IdentityAttributes", "Faction", "CultureState",
    "TechProfile", "Capability", "TechnologyState",
    "Polity",
    "DiplomaticRelation", "Alliance", "War", "DiplomacyState",
    "Region", "Connection", "WorldState",
]
