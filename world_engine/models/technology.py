"""
World Engine — Technology System Data Model

Technology is modelled as:
    1. Continuous parameters (λ, η, μ) per industry — quantitative
    2. Capability prerequisite graph — qualitative

No tech tree. Innovation is stochastic, diffusion is network-based,
and technology loss is possible.

Theoretical grounding:
    - EUROGREEN (D'Alessandro et al. 2020): λ and η parameters,
      stochastic innovation, cost-minimising adoption
    - Extended with materials efficiency (μ)
    - Capability graph for qualitative leaps (prerequisite-based)

Units:
    - λ (labour productivity): output per person-season
    - η (energy efficiency): output per GJ
    - μ (materials efficiency): output per tonne of material input
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from world_engine.enums import (
    Industry, CapabilityDomain, NUM_INDUSTRIES
)


@dataclass
class TechProfile:
    """Three-parameter technology profile for one industry.
    
    Following EUROGREEN's approach but extended with materials
    efficiency. These evolve through stochastic innovation and
    adoption proportional to investment (capital renewal).
    """
    industry: Industry

    # Output per person-season at current technology
    labour_productivity: float = 1.0        # λ

    # Output per GJ of energy input
    energy_efficiency: float = 1.0          # η

    # Output per tonne of material input
    materials_efficiency: float = 1.0       # μ

    # --- Innovation frontier ---
    # Best available (but not yet fully adopted) technology.
    # Adoption happens in proportion to investment / capital stock,
    # following EUROGREEN's mechanism.
    best_available_lambda: float = 1.0
    best_available_eta: float = 1.0
    best_available_mu: float = 1.0

    # Fraction of production using the new technology (0–1)
    # Increases with investment, decreases with capital depreciation
    adoption_fraction: float = 0.0


@dataclass
class Capability:
    """A qualitative technological capability.
    
    Capabilities are nodes in a directed acyclic prerequisite graph.
    They represent qualitative leaps (e.g., "can produce steel",
    "can build powered airships") rather than incremental improvement.
    
    A region/polity achieves a capability when all prerequisites are met.
    Maintenance requires ongoing satisfaction of prerequisites.
    """
    id: str
    name: str
    domain: CapabilityDomain
    tier: int = 0                       # 0–4 within its domain
    description: str = ""

    # --- Prerequisites ---
    # IDs of capabilities that must be achieved first
    prerequisite_capability_ids: list[str] = field(default_factory=list)

    # Minimum industry levels required (industry_value → min output level)
    required_industry_levels: dict[int, float] = field(default_factory=dict)

    # Minimum resource access (resource_type_value → min stock)
    required_resources: dict[int, float] = field(default_factory=dict)

    # Minimum tech profile values (industry_value → (min_λ, min_η, min_μ))
    required_tech_levels: dict[int, tuple[float, float, float]] = field(
        default_factory=dict
    )

    # Minimum practitioner network size (number of skilled/elite workers
    # in relevant industries). Below this, capability degrades.
    # ASSUMPTION: This is a critical mechanism for technology loss.
    # The threshold should be calibrated so that a major population
    # loss (~50%) risks losing advanced capabilities.
    min_practitioners: int = 100

    # --- Effects ---
    # Modifier to combat effectiveness in its domain
    combat_modifier: float = 1.0

    # Modifier to economic productivity (applied to relevant industries)
    economic_modifier: float = 1.0

    # Unlocks specific actions (e.g., "ocean_crossing", "aerial_recon")
    unlocked_actions: list[str] = field(default_factory=list)

    # --- Maintenance ---
    # Energy cost per season to maintain the capability (GJ)
    maintenance_energy: float = 0.0

    # Material cost per season (resource_type_value → tonnes)
    maintenance_materials: dict[int, float] = field(default_factory=dict)


@dataclass
class TechnologyState:
    """Full technology state for a single region.
    
    Note: Some capabilities (especially military) are tracked at the
    polity level rather than the region level, since a polity pools
    its regions' industrial output for military production. The
    simulation layer handles this aggregation.
    """

    # --- Continuous tech profiles per industry ---
    tech_profiles: dict[int, TechProfile] = field(default_factory=dict)

    # --- Achieved capabilities ---
    # capability_id → True if currently maintained
    active_capabilities: dict[str, bool] = field(default_factory=dict)

    # --- Capability health ---
    # capability_id → 0.0–1.0 (1.0 = fully maintained, degrades toward 0)
    # When health drops below a threshold (~0.3), the capability is lost.
    capability_health: dict[str, float] = field(default_factory=dict)

    # --- Knowledge stock ---
    # Accumulated knowledge (increases with education investment,
    # cross-cultural contact; decreases with population loss).
    # Affects innovation probability.
    knowledge_stock: float = 1.0

    # --- Innovation modifiers ---
    # These are computed from other layers and stored here for convenience
    education_investment_level: float = 0.0     # From services sector
    cross_cultural_contact: float = 0.0         # From trade diversity
    innovation_probability_modifier: float = 1.0  # Aggregate modifier

    # --- Practitioner network ---
    # Total skilled + elite workers in industries relevant to each capability
    # Computed from demographics + economy state
    practitioner_count: int = 0

    def __post_init__(self):
        if not self.tech_profiles:
            self.tech_profiles = {
                ind.value: TechProfile(industry=ind)
                for ind in Industry
            }

    def has_capability(self, capability_id: str) -> bool:
        """Check if a capability is currently active and healthy."""
        return (
            self.active_capabilities.get(capability_id, False)
            and self.capability_health.get(capability_id, 0.0) > 0.3
        )

    def get_max_tier(self, domain: CapabilityDomain,
                     capability_registry: dict[str, Capability]) -> int:
        """Get the highest active tier in a given domain."""
        max_tier = -1
        for cap_id, active in self.active_capabilities.items():
            if active and cap_id in capability_registry:
                cap = capability_registry[cap_id]
                if cap.domain == domain:
                    health = self.capability_health.get(cap_id, 0.0)
                    if health > 0.3 and cap.tier > max_tier:
                        max_tier = cap.tier
        return max_tier
