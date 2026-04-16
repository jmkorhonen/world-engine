"""
World Engine — Connection (Edge) Data Model

Connections link regions in the world graph. They carry type,
transport friction, and capacity attributes that govern movement,
trade, and cultural diffusion between regions.

Edge properties can be modified by:
    - Infrastructure investment (roads, bridges, ports)
    - Seasonal conditions (frozen rivers, storm seasons)
    - Polity control (tariffs, border closures)
    - War (blockades, destruction)

Units:
    - Friction: dimensionless multiplier (1.0 = baseline land border;
      lower = easier passage; higher = harder)
    - Capacity: abstract "flow units" per season
    - Distance: arbitrary units (calibrated relative to each other)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from world_engine.enums import EdgeType, Season


@dataclass
class Connection:
    """An edge connecting two regions in the world graph.
    
    Connections are bidirectional by default but can have
    asymmetric properties (e.g., river flow direction affects
    upstream vs. downstream transport cost).
    """
    id: str
    region_a_id: str
    region_b_id: str
    edge_type: EdgeType = EdgeType.LAND_BORDER

    # --- Transport properties ---
    # Base friction (1.0 = standard land border)
    # Lower = easier (e.g., river: 0.3, open sea with good ships: 0.5)
    # Higher = harder (e.g., mountain pass: 3.0, desert: 5.0)
    base_friction: float = 1.0

    # Current effective friction (base × seasonal × infrastructure × policy)
    effective_friction: float = 1.0

    # Capacity: how much can flow per season (trade volume, army size)
    capacity: float = 100.0

    # Distance (relative, for gravity model trade calculation)
    distance: float = 1.0

    # Directional asymmetry (for rivers: downstream is cheaper)
    # Friction from A→B = effective_friction × (1 - asymmetry)
    # Friction from B→A = effective_friction × (1 + asymmetry)
    # 0.0 = symmetric; positive = A→B is easier
    asymmetry: float = 0.0

    # --- Seasonal modifiers ---
    # Multiplier on friction per season (e.g., frozen in winter)
    # Indexed by Season.value
    seasonal_friction_modifier: list[float] = field(
        default_factory=lambda: [1.0, 1.0, 1.0, 1.0]
    )

    # Is this edge passable in each season?
    seasonal_passable: list[bool] = field(
        default_factory=lambda: [True, True, True, True]
    )

    # --- Infrastructure ---
    road_quality: float = 0.0           # 0–1, reduces land friction
    bridge: bool = False                # Removes river-crossing penalty
    port_a_quality: float = 0.0         # Port quality at region A end
    port_b_quality: float = 0.0         # Port quality at region B end

    # --- Control ---
    controlled_by_polity_id: Optional[str] = None  # For straits, passes
    tariff_rate: float = 0.0            # Trade cost imposed by controlling polity
    is_blockaded: bool = False          # Wartime blockade
    is_closed: bool = False             # Border closure

    # --- River system ---
    is_river: bool = False
    river_flow_direction: int = 0       # 1 = A→B, -1 = B→A, 0 = N/A
    river_flow_volume: float = 0.0      # Affects hydropower and transport

    # --- Military ---
    terrain_defence_modifier: float = 1.0  # >1 = favours defender
    # Mountain passes, river crossings, straits = high defence modifier
    # Open plains = low defence modifier (~1.0)

    # --- Cultural diffusion ---
    # Rate at which cultural traits diffuse across this edge.
    # Proportional to trade volume and inversely to friction.
    cultural_diffusion_rate: float = 0.5

    # --- Visualisation ---
    # Bezier curve offset for map display (from editor)
    curve_x: float = 0.0
    curve_y: float = 0.0

    # --- Trade flow (computed each season) ---
    trade_flow_a_to_b: float = 0.0
    trade_flow_b_to_a: float = 0.0
    migration_flow_a_to_b: int = 0
    migration_flow_b_to_a: int = 0

    def get_friction(self, direction_a_to_b: bool, season: Season) -> float:
        """Get directional, seasonal friction for this edge.
        
        Returns:
            Effective friction value (higher = harder to traverse).
        """
        if not self.seasonal_passable[season.value]:
            return float('inf')

        base = self.effective_friction * self.seasonal_friction_modifier[season.value]

        # Apply directional asymmetry
        if direction_a_to_b:
            base *= (1.0 - self.asymmetry)
        else:
            base *= (1.0 + self.asymmetry)

        # Infrastructure reduces friction
        if self.edge_type == EdgeType.LAND_BORDER:
            base *= (1.0 - 0.5 * self.road_quality)  # Good roads halve friction

        # Blockade / closure
        if self.is_blockaded or self.is_closed:
            base *= 10.0  # Not infinite, but very costly

        return max(0.01, base)  # Floor to prevent division by zero

    def get_trade_capacity(self, season: Season) -> float:
        """Effective trade capacity for this season."""
        if not self.seasonal_passable[season.value]:
            return 0.0
        if self.is_closed:
            return 0.0
        if self.is_blockaded:
            return self.capacity * 0.1  # Some smuggling gets through

        cap = self.capacity * self.seasonal_friction_modifier[season.value]

        # Ports increase maritime capacity
        if self.edge_type in (EdgeType.COASTAL_SEA_ROUTE,
                               EdgeType.OPEN_OCEAN_ROUTE):
            port_bonus = 1.0 + (self.port_a_quality + self.port_b_quality)
            cap *= port_bonus

        return cap
