"""
World Engine — Polity Layer Data Model

Polities are the primary agent-level entities and the main
interface for player interaction. A polity controls a set of
regions and has governance, institutions, treasury, and military.

Theoretical grounding:
    - Acemoglu & Robinson (2012): inclusive vs. extractive institutions
    - Turchin (2003, 2006): structural-demographic theory, secular cycles
    - Ibn Khaldun (1377): asabiyyah and imperial cycles
    - Tilly (1990): fiscal-military state formation

Units:
    - Legitimacy, asabiyyah, institutional quality: 0.0–1.0 indices,
      anchored to historical reference points (see design doc 1.3.4)
    - Treasury: physical resource units (not currency)
    - Military: number of soldiers + equipment tiers
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from world_engine.enums import (
    GovernanceAxis, NUM_GOVERNANCE_AXES, CapabilityDomain
)


@dataclass
class MilitaryForce:
    """Military forces of a polity in one domain."""
    domain: CapabilityDomain
    personnel: int = 0                  # Soldiers / sailors / crew
    equipment_tier: int = 0             # Capability tier in this domain
    morale: float = 0.7                 # 0–1
    readiness: float = 0.5             # 0–1, affected by funding and training
    # Equipment degrades without maintenance (resources + skilled workers)
    equipment_condition: float = 1.0    # 0–1

    @property
    def effective_strength(self) -> float:
        """Combat power incorporating numbers, tech, morale, readiness.
        
        Tier provides a multiplicative bonus. A 2-tier gap is
        near-decisive per the design document.
        
        ASSUMPTION: Each tier roughly doubles effective strength.
        This is the simplest model; may need refinement based on
        historical battle outcome data.
        """
        tier_multiplier = 2.0 ** self.equipment_tier
        return (
            self.personnel
            * tier_multiplier
            * self.morale
            * self.readiness
            * self.equipment_condition
        )


@dataclass
class Polity:
    """A political entity controlling one or more regions.
    
    Polities are born through settlement, revolution, secession,
    or conquest; they die through conquest, merger, or fragmentation.
    """
    id: str
    name: str = ""

    # --- Territory ---
    controlled_region_ids: list[str] = field(default_factory=list)
    capital_region_id: Optional[str] = None

    # --- Governance ---
    # Position in governance space (0.0–1.0 per axis).
    # Calibration anchors:
    #   Centralisation: 0.1 ≈ tribal confederation; 0.9 ≈ Chinese imperial bureaucracy
    #   Inclusivity: 0.2 ≈ colonial extraction; 0.8 ≈ Dutch Republic
    #   Collective decision: 0.1 ≈ absolute monarchy; 0.9 ≈ Athenian democracy
    governance: list[float] = field(
        default_factory=lambda: [0.5] * NUM_GOVERNANCE_AXES
    )

    # --- Institutional quality ---
    # 0–1 index. Affects taxation efficiency, economic productivity,
    # innovation rate, and long-term stability. Changes slowly.
    # ASSUMPTION: Institutions are sticky — incremental change ~0.01/year
    # under sustained pressure; revolutions can shift by 0.2–0.4.
    institutional_quality: float = 0.5

    # --- Legitimacy ---
    # Stock variable, 0–1. Drains under stress, accumulates slowly.
    # Below ~0.3: rebellion/secession risk increases sharply.
    legitimacy: float = 0.6

    # --- Asabiyyah (collective solidarity) ---
    # 0–1. High for young frontier polities; decays with age, luxury,
    # and internal cultural diversity. Renewed by external threat.
    # Calibration: 0.9 ≈ early Ottoman or Mongol empire;
    #              0.3 ≈ late Western Roman Empire
    asabiyyah: float = 0.5
    polity_age_years: float = 0.0

    # --- Treasury (physical resource stocks) ---
    # Polity-level reserves extracted through taxation
    treasury_food: float = 0.0
    treasury_materials: float = 0.0     # Aggregated non-food resources
    treasury_wealth: float = 0.0        # Tradeable value (metals, luxury goods)

    # --- Taxation ---
    tax_rate: float = 0.1              # Fraction of regional output extracted
    tax_efficiency: float = 0.5        # Fraction of levied tax actually collected
    # Effective extraction = tax_rate × tax_efficiency × institutional_quality

    # --- Military ---
    military_forces: dict[int, MilitaryForce] = field(default_factory=dict)
    military_spending_ratio: float = 0.1  # Fraction of treasury allocated to military

    # --- Cultural profile ---
    # The "state culture" — which cultural position the polity's
    # institutions promote. Affects cultural influence dynamics.
    state_culture_values: list[float] = field(
        default_factory=lambda: [0.0, 0.0, 0.0, 0.0]
    )
    state_religion: str = ""

    # --- Player control ---
    is_player_controlled: bool = False
    player_id: Optional[str] = None

    # --- Status ---
    is_active: bool = True              # False if conquered/dissolved
    vassal_of: Optional[str] = None     # Polity ID of overlord, if any

    def __post_init__(self):
        """Initialise military forces if not provided."""
        if not self.military_forces:
            self.military_forces = {
                CapabilityDomain.LAND_MILITARY.value: MilitaryForce(
                    domain=CapabilityDomain.LAND_MILITARY
                ),
                CapabilityDomain.NAVAL.value: MilitaryForce(
                    domain=CapabilityDomain.NAVAL
                ),
                CapabilityDomain.AIR.value: MilitaryForce(
                    domain=CapabilityDomain.AIR
                ),
            }

    @property
    def effective_tax_extraction(self) -> float:
        """What fraction of GDP the polity actually collects."""
        return self.tax_rate * self.tax_efficiency * self.institutional_quality

    @property
    def stability_risk(self) -> float:
        """Quick assessment of internal instability (0 = stable, 1 = crisis).
        
        Combines legitimacy deficit and asabiyyah decay.
        """
        legitimacy_risk = max(0.0, 1.0 - self.legitimacy * 2)
        solidarity_risk = max(0.0, 1.0 - self.asabiyyah * 2)
        return min(1.0, (legitimacy_risk + solidarity_risk) / 2)

    @property
    def num_regions(self) -> int:
        return len(self.controlled_region_ids)

    def get_military_strength(self, domain: CapabilityDomain) -> float:
        """Get effective military strength in a domain."""
        force = self.military_forces.get(domain.value)
        if force:
            return force.effective_strength
        return 0.0
