"""
World Engine — Culture and Opinion Dynamics Data Model

Three interacting subsystems:
    1. Material interest pressures (from economy/demographics)
    2. Social influence (bounded confidence with modifications)
    3. Identity activation and faction formation

Theoretical grounding:
    - Deffuant et al. (2000), Hegselmann-Krause: bounded confidence
    - Axelrod (1997): cultural dissemination
    - Tajfel & Turner (1979): social identity theory
    - Turchin: structural-demographic feedback on culture

Units:
    - Cultural axes: -1.0 to +1.0 (continuous)
    - Identity attributes: categorical strings
    - Influence rates: per year (dimensioned for calibration)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional
import numpy as np

from world_engine.enums import CulturalAxis, NUM_CULTURAL_AXES


@dataclass
class CulturalTraits:
    """Continuous cultural trait vector for a cohort.
    
    Each axis runs from -1.0 to +1.0. The trait vector is the
    cohort's position in cultural space and determines:
    - which other cohorts it can influence / be influenced by
    - its political preferences and faction affinity
    - its response to material conditions
    
    Calibration reference points for axis values:
        Traditionalism (-1) ↔ Reformism (+1):
            -0.8 = deeply conservative rural community
            +0.8 = revolutionary intellectual circle
        Militarism (-1) ↔ Pacifism (+1):
            -0.8 = Spartan-like warrior culture
            +0.8 = Quaker-like pacifist community
        Collectivism (-1) ↔ Individualism (+1):
            -0.8 = communal ownership norms
            +0.8 = strong private property / laissez-faire norms
        Insularity (-1) ↔ Cosmopolitanism (+1):
            -0.8 = xenophobic isolationist
            +0.8 = cosmopolitan trading-city culture
    """
    id: str                 # Matches cohort.cultural_traits_id

    # The trait vector: 4 continuous values in [-1, 1]
    values: list[float] = field(
        default_factory=lambda: [0.0] * NUM_CULTURAL_AXES
    )

    # --- Inertia (resistance to change) ---
    # Higher = slower opinion shift. Increases with age of the tradition
    # and homogeneity of the community.
    # ASSUMPTION: Default 1.0 corresponds to roughly 8-year half-life
    # of opinion shift under sustained economic pressure. This is an
    # important calibration parameter.
    cultural_inertia: float = 1.0

    def distance_to(self, other: CulturalTraits) -> float:
        """Euclidean distance in cultural space."""
        return float(np.linalg.norm(
            np.array(self.values) - np.array(other.values)
        ))

    def get_axis(self, axis: CulturalAxis) -> float:
        """Get value on a specific cultural axis."""
        return self.values[axis.value]

    def set_axis(self, axis: CulturalAxis, value: float):
        """Set value on a specific axis, clamped to [-1, 1]."""
        self.values[axis.value] = max(-1.0, min(1.0, value))


@dataclass
class IdentityAttributes:
    """Categorical identity attributes for a cohort.
    
    These are mostly stable and inherited. They become politically
    salient (activated) only when correlated with material grievances
    (social identity theory).
    """
    id: str                     # Matches cohort.identity_id

    # Categorical attributes (string labels, user-defined per world)
    ethnic_group: str = ""
    linguistic_group: str = ""
    religious_tradition: str = ""
    regional_origin: str = ""   # Where the cohort's ancestors came from

    # --- Identity salience ---
    # 0.0 = dormant (identity doesn't affect political behaviour)
    # 1.0 = fully activated (identity is primary political axis)
    # Activation increases when identity correlates with material
    # grievance; decreases during prosperity and cultural convergence.
    salience: float = 0.1

    def shares_identity(self, other: IdentityAttributes) -> float:
        """Fraction of identity attributes shared (0.0–1.0).
        
        Simple matching: each shared attribute contributes 0.25.
        """
        score = 0.0
        if self.ethnic_group and self.ethnic_group == other.ethnic_group:
            score += 0.25
        if self.linguistic_group and self.linguistic_group == other.linguistic_group:
            score += 0.25
        if self.religious_tradition and self.religious_tradition == other.religious_tradition:
            score += 0.25
        if self.regional_origin and self.regional_origin == other.regional_origin:
            score += 0.25
        return score


@dataclass
class Faction:
    """An emergent political faction.
    
    Factions crystallise when a cluster of cohorts shares both
    similar opinion vectors and a salient identity marker. They
    are detected by clustering algorithms, not scripted.
    
    Once formed, factions are self-reinforcing through in-group
    influence effects and can grow, split, merge, or dissolve.
    """
    id: str
    name: str = ""                      # Generated or player-assigned

    # --- Composition ---
    member_cohort_ids: list[str] = field(default_factory=list)
    total_population: int = 0

    # --- Platform (centroid in cultural space) ---
    platform: list[float] = field(
        default_factory=lambda: [0.0] * NUM_CULTURAL_AXES
    )

    # --- Identity basis ---
    # Which identity attributes are salient for this faction
    primary_identity_type: str = ""     # "ethnic", "religious", "regional", "ideological"
    primary_identity_value: str = ""    # The specific identity value

    # --- Faction properties ---
    cohesion: float = 0.5              # How tightly clustered members are (0–1)
    has_elite_leadership: bool = False  # Factions with elite members have different dynamics
    radicalism: float = 0.0            # How far the platform is from the polity's governance
    organisation: float = 0.1          # Capacity for coordinated action (0–1)

    # --- Political stance ---
    # What the faction wants, derived from its platform
    demands_reform: bool = False
    demands_secession: bool = False
    demands_war: bool = False
    demands_peace: bool = False
    supports_current_government: bool = True

    # --- Lifecycle ---
    age_years: float = 0.0
    is_active: bool = True


@dataclass
class CultureState:
    """Full culture/opinion state for a region.
    
    Aggregates cultural traits, identities, and factions.
    """

    # Cultural traits indexed by trait ID (one per cohort)
    cultural_traits: dict[str, CulturalTraits] = field(default_factory=dict)

    # Identity attributes indexed by identity ID (one per cohort)
    identities: dict[str, IdentityAttributes] = field(default_factory=dict)

    # Active factions in this region
    factions: dict[str, Faction] = field(default_factory=dict)

    # --- Cultural prestige ---
    # The dominant culture's "pull" on minority cohorts.
    # Higher when the dominant group is wealthy, powerful, and high-status.
    # Computed from economy + polity state.
    cultural_prestige: float = 0.5      # 0–1

    # --- Bounded confidence threshold ---
    # Distance in cultural space below which cohorts influence each other.
    # WIDENS during prosperity, NARROWS during crisis.
    # Default 1.0 is a moderate threshold (~half the max possible distance).
    # ASSUMPTION: This is a critical calibration parameter. Sensitivity
    # testing needed.
    influence_threshold: float = 1.0

    # --- Polarisation index ---
    # Computed: standard deviation of cultural trait vectors across cohorts.
    # High polarisation → faction formation, instability.
    polarisation: float = 0.0

    def get_cultural_distance_matrix(self) -> dict[tuple[str, str], float]:
        """Compute pairwise cultural distances between all cohorts.
        
        Returns dict mapping (trait_id_a, trait_id_b) → distance.
        Used by the social influence simulation step.
        """
        distances = {}
        trait_ids = list(self.cultural_traits.keys())
        for i, id_a in enumerate(trait_ids):
            for id_b in trait_ids[i + 1:]:
                d = self.cultural_traits[id_a].distance_to(
                    self.cultural_traits[id_b]
                )
                distances[(id_a, id_b)] = d
                distances[(id_b, id_a)] = d
        return distances
