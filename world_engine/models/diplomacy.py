"""
World Engine — Diplomacy and Conflict Data Model

Inter-polity relations, alliances, and structured war process.

Units:
    - Relations: -1.0 (hostile) to +1.0 (allied)
    - Grievance decay: per year (calibrated so major grievances
      take ~50–100 years to fade, minor ones ~10–20 years)
    - War duration: seasons
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from world_engine.enums import WarPhase, CapabilityDomain


@dataclass
class DiplomaticRelation:
    """Bilateral relationship between two polities.
    
    The relation value is a continuous variable that drives
    alliance formation, trade openness, and war probability.
    
    Calibration anchors:
        -1.0 = active war / blood feud
        -0.5 = hostile, trade restricted
         0.0 = neutral
        +0.5 = friendly, trade encouraged
        +1.0 = formal alliance / deep partnership
    """
    polity_a_id: str
    polity_b_id: str

    relation: float = 0.0              # -1 to +1

    # --- Modifiers (contribute to relation) ---
    trade_volume_effect: float = 0.0    # Higher trade → better relations
    cultural_similarity: float = 0.0    # Computed from state cultures
    border_friction: float = 0.0        # Shared borders create friction
    competing_claims: float = 0.0       # Territorial disputes (negative)

    # --- Historical grievances ---
    # Each grievance has a magnitude and a decay rate.
    # Major events (broken alliance, unprovoked attack, atrocity)
    # create large, slow-decaying grievances.
    grievances: list[Grievance] = field(default_factory=list)
    total_grievance: float = 0.0        # Summed magnitude of active grievances

    # --- Flags ---
    has_alliance: bool = False
    has_trade_agreement: bool = False
    has_non_aggression_pact: bool = False
    is_at_war: bool = False
    war_id: Optional[str] = None


@dataclass
class Grievance:
    """A historical grievance between polities.
    
    Grievances are persistent negative shocks that decay slowly.
    They represent collective memory of wrongs and create a path
    dependency in interstate relations.
    """
    description: str = ""
    magnitude: float = 0.1              # Contribution to total_grievance
    age_years: float = 0.0
    # ASSUMPTION: Half-life of ~30 years for moderate grievances,
    # ~100 years for severe ones (broken alliances, massacres).
    decay_half_life_years: float = 30.0

    @property
    def current_magnitude(self) -> float:
        """Decayed magnitude based on age."""
        if self.decay_half_life_years <= 0:
            return 0.0
        decay_factor = 0.5 ** (self.age_years / self.decay_half_life_years)
        return self.magnitude * decay_factor


@dataclass
class Alliance:
    """A mutual defence commitment between polities."""
    id: str
    name: str = ""
    member_polity_ids: list[str] = field(default_factory=list)

    # --- Strength ---
    # How likely members are to honour commitments.
    # Depends on cultural affinity and shared threats.
    reliability: float = 0.7            # 0–1

    # Formation date for age tracking
    formation_year: float = 0.0

    is_active: bool = True


@dataclass
class WarFront:
    """A specific front in a war, tied to a graph edge."""
    edge_id: str                        # Connection being fought over
    attacker_polity_id: str
    defender_polity_id: str

    # Forces committed to this front
    attacker_strength: float = 0.0
    defender_strength: float = 0.0

    # Terrain modifier for defender (>1.0 = defender advantage)
    terrain_modifier: float = 1.0

    # Current momentum (-1 = attacker losing, +1 = attacker winning)
    momentum: float = 0.0

    # Casualties this season
    attacker_casualties: int = 0
    defender_casualties: int = 0


@dataclass
class War:
    """A structured war between polities.
    
    Wars proceed through phases: tension → mobilisation →
    active conflict → resolution. Each phase has minimum
    duration and transition conditions.
    """
    id: str
    name: str = ""

    # --- Belligerents ---
    attacker_polity_ids: list[str] = field(default_factory=list)
    defender_polity_ids: list[str] = field(default_factory=list)

    # --- Phase ---
    phase: WarPhase = WarPhase.TENSION
    phase_duration_seasons: int = 0     # How long in current phase

    # --- Fronts ---
    fronts: list[WarFront] = field(default_factory=list)

    # --- War exhaustion ---
    # Accumulates with duration and casualties. When high enough,
    # polities seek peace regardless of military situation.
    attacker_exhaustion: float = 0.0
    defender_exhaustion: float = 0.0

    # --- Objectives ---
    # What the attacker wants (determines resolution terms)
    objective_territory_ids: list[str] = field(default_factory=list)
    objective_tribute: bool = False
    objective_regime_change: bool = False

    # --- Outcome ---
    is_concluded: bool = False
    victor_side: Optional[str] = None   # "attacker", "defender", or None (stalemate)
    start_year: float = 0.0
    end_year: Optional[float] = None

    # --- Naval dimension ---
    # Does this war have a significant naval component?
    has_naval_front: bool = False
    naval_dominance: float = 0.0        # -1 = defender controls seas, +1 = attacker

    @property
    def duration_seasons(self) -> int:
        """Total duration in seasons since tension phase began."""
        return self.phase_duration_seasons  # Simplified; should sum all phases

    @property
    def total_casualties(self) -> int:
        """Sum of casualties across all fronts."""
        return sum(
            f.attacker_casualties + f.defender_casualties
            for f in self.fronts
        )


@dataclass
class DiplomacyState:
    """Global diplomacy state.
    
    Stored at the world level, not per-region, since diplomatic
    relations are between polities.
    """

    # Bilateral relations indexed by (polity_a_id, polity_b_id)
    # Convention: polity_a_id < polity_b_id lexicographically
    relations: dict[tuple[str, str], DiplomaticRelation] = field(
        default_factory=dict
    )

    # Active alliances
    alliances: dict[str, Alliance] = field(default_factory=dict)

    # Active and concluded wars
    active_wars: dict[str, War] = field(default_factory=dict)
    war_history: list[War] = field(default_factory=list)

    def get_relation(self, polity_a_id: str, polity_b_id: str
                     ) -> Optional[DiplomaticRelation]:
        """Get the relation between two polities (order-independent)."""
        key = tuple(sorted([polity_a_id, polity_b_id]))
        return self.relations.get(key)

    def set_relation(self, relation: DiplomaticRelation):
        """Store a bilateral relation (normalises key order)."""
        key = tuple(sorted([relation.polity_a_id, relation.polity_b_id]))
        self.relations[key] = relation

    def are_at_war(self, polity_a_id: str, polity_b_id: str) -> bool:
        """Check if two polities are currently at war."""
        rel = self.get_relation(polity_a_id, polity_b_id)
        return rel.is_at_war if rel else False

    def are_allied(self, polity_a_id: str, polity_b_id: str) -> bool:
        """Check if two polities share an active alliance."""
        for alliance in self.alliances.values():
            if (alliance.is_active
                    and polity_a_id in alliance.member_polity_ids
                    and polity_b_id in alliance.member_polity_ids):
                return True
        return False
