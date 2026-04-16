"""
World Engine — Demographics Layer Data Model

Population modelled as cohorts stratified by skill level.
Follows Turchin's structural-demographic theory for the key
feedback loops (elite overproduction, Malthusian constraint).

Units:
    - Population: persons
    - Rates: per year (converted to per season in simulation)
    - Food requirement: tonnes grain-equivalent per person per year
      (~0.25 tonnes/person/year for subsistence)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from world_engine.enums import SkillLevel


@dataclass
class Cohort:
    """A population cohort within a region.
    
    Each cohort represents a group of people sharing the same skill
    level within a region. Cultural traits are attached to cohorts
    (see culture.py), making cohorts the carriers of opinion dynamics.
    
    A region typically has one cohort per SkillLevel (3 total), but
    may have additional cohorts representing distinct ethnic/cultural
    groups at the same skill level (e.g., an immigrant skilled-worker
    cohort culturally distinct from the native one).
    """
    id: str                             # Unique cohort identifier
    skill_level: SkillLevel = SkillLevel.UNSKILLED
    population: int = 0

    # --- Demographic rates (per year) ---
    birth_rate: float = 0.035           # Baseline, modified by food/wealth
    death_rate: float = 0.025           # Baseline, modified by food/disease/war
    net_growth_rate: float = 0.01       # birth - death, computed each tick

    # --- Economic status ---
    employment_rate: float = 0.9        # Fraction employed
    wage_level: float = 1.0             # Relative wage (unskilled baseline = 1.0)
    wealth_stock: float = 0.0           # Accumulated household wealth

    # --- Food and wellbeing ---
    food_adequacy: float = 1.0          # Ratio of actual to needed food (1.0 = adequate)
    # ASSUMPTION: Food requirement per person is ~0.25 tonnes grain-eq/year.
    # This is a rough average; actual varies by age, activity, climate.
    food_requirement_per_capita: float = 0.25  # tonnes/person/year

    # --- Disease ---
    disease_resistance: float = 0.5     # 0–1, builds slowly with exposure
    current_disease_severity: float = 0.0  # 0–1, current epidemic impact

    # --- Cultural traits (reference to CulturalTraits object) ---
    # Stored separately in CultureState; linked by cohort_id
    cultural_traits_id: Optional[str] = None

    # --- Identity (reference to IdentityAttributes object) ---
    identity_id: Optional[str] = None

    # --- Faction membership ---
    faction_id: Optional[str] = None

    @property
    def is_elite(self) -> bool:
        return self.skill_level == SkillLevel.ELITE

    @property
    def food_demand_annual(self) -> float:
        """Total food demand for this cohort, tonnes/year."""
        return self.population * self.food_requirement_per_capita

    @property
    def food_demand_seasonal(self) -> float:
        """Total food demand for this cohort, tonnes/season."""
        return self.food_demand_annual / 4.0


@dataclass
class PopulationState:
    """Full demographic state for a single region."""

    cohorts: list[Cohort] = field(default_factory=list)

    # --- Aggregate demographics ---
    total_population: int = 0
    population_by_skill: dict[int, int] = field(
        default_factory=lambda: {s.value: 0 for s in SkillLevel}
    )

    # --- Carrying capacity ---
    # Estimated max sustainable population given current food production
    # and environmental state. Computed by simulation layer.
    carrying_capacity: int = 0
    population_pressure: float = 0.0    # total_pop / carrying_capacity

    # --- Elite overproduction (Turchin) ---
    elite_positions: int = 0            # Government, religious, high-status economic roles
    elite_population: int = 0           # Size of elite cohort(s)
    elite_overproduction_ratio: float = 0.0  # elite_pop / elite_positions
    # ASSUMPTION: Instability threshold is ~1.5 (50% more elites than positions).
    # Historical cases (late Roman Republic, late Ming) suggest this range.
    # Needs calibration.

    # --- Migration ---
    immigration_this_season: int = 0
    emigration_this_season: int = 0

    # --- Urbanisation ---
    urbanisation_rate: float = 0.1      # Fraction of population in urban settings
    # Affects: disease transmission, cultural influence speed, services demand

    # --- Mortality events ---
    war_casualties_this_season: int = 0
    disease_deaths_this_season: int = 0
    famine_deaths_this_season: int = 0

    def recompute_aggregates(self):
        """Recalculate aggregate values from cohort data."""
        self.total_population = sum(c.population for c in self.cohorts)
        self.population_by_skill = {s.value: 0 for s in SkillLevel}
        for c in self.cohorts:
            self.population_by_skill[c.skill_level.value] += c.population
        self.elite_population = self.population_by_skill[SkillLevel.ELITE.value]
        if self.elite_positions > 0:
            self.elite_overproduction_ratio = (
                self.elite_population / self.elite_positions
            )
        else:
            self.elite_overproduction_ratio = 0.0

    @property
    def total_food_demand_seasonal(self) -> float:
        """Aggregate seasonal food demand, tonnes."""
        return sum(c.food_demand_seasonal for c in self.cohorts)

    @property
    def has_elite_overproduction(self) -> bool:
        """Is the elite cohort larger than available positions?"""
        return self.elite_overproduction_ratio > 1.5

    @property
    def labour_force(self) -> int:
        """Total employable population (all skill levels)."""
        return sum(
            int(c.population * c.employment_rate) for c in self.cohorts
        )
