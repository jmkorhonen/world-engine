"""
World Engine — Map & Network Visualisation

Produces:
    1. Static network map at any point in time
    2. Animated GIF showing 200-year political evolution
    3. Both use a hand-placed geographic layout for the Inner Sea

Nodes = regions, sized by population, coloured by polity.
Edges = connections, styled by type, thickness by trade flow.
"""

from __future__ import annotations

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.animation import FuncAnimation, PillowWriter
from collections import defaultdict
import networkx as nx

from world_engine.enums import Season, EdgeType, Industry
from world_engine.models.world import WorldState
from world_engine.simulation.tick import simulate_tick


# =============================================================================
# Geographic layout for the Inner Sea
# =============================================================================

# Hand-placed positions (x, y) matching the described geography.
# x: west→east, y: south→north
REGION_POSITIONS = {
    "stormhaven":   (-3.0,  3.5),
    "tidemark":     ( 0.0,  3.0),
    "irondale":     ( 3.5,  3.0),
    "deepwood":     (-2.5,  1.5),
    "greenhollow":  (-1.0,  1.5),
    "ashford":      ( 0.5,  1.0),
    "highpass":     ( 3.0,  1.0),
    "copperridge":  ( 4.5,  0.5),
    "saltmarsh":    ( 0.0, -1.0),
    "dustmere":     ( 2.5, -0.5),
    "sunvale":      (-1.0, -3.0),
    "reefport":     (-3.5, -2.5),
}

# Polity colour palette (stable across frames)
POLITY_PALETTE = [
    "#2E86AB",  # Blue
    "#F18F01",  # Orange
    "#A23B72",  # Purple
    "#2D936C",  # Green
    "#C73E1D",  # Red
    "#6B4C9A",  # Indigo
    "#E8590C",  # Vermillion
    "#1B9AAA",  # Teal
    "#D4A843",  # Gold
    "#7B2D8E",  # Violet
    "#3D8B37",  # Forest green
    "#B84A62",  # Rose
]

EDGE_STYLES = {
    EdgeType.COASTAL_SEA_ROUTE: {"linestyle": "--", "color": "#6AAED6", "alpha": 0.5},
    EdgeType.OPEN_OCEAN_ROUTE:  {"linestyle": "--", "color": "#6AAED6", "alpha": 0.4},
    EdgeType.LAND_BORDER:       {"linestyle": "-",  "color": "#888888", "alpha": 0.5},
    EdgeType.MOUNTAIN_PASS:     {"linestyle": ":",  "color": "#A0522D", "alpha": 0.6},
    EdgeType.NAVIGABLE_RIVER:   {"linestyle": "-",  "color": "#4682B4", "alpha": 0.5},
    EdgeType.STRAIT:            {"linestyle": "--", "color": "#6AAED6", "alpha": 0.5},
}

# Water background polygon (rough Inner Sea shape)
SEA_POLYGON = [
    (-4.5, -4), (5.5, -4), (5.5, 4.5), (-4.5, 4.5)
]
LAND_PATCHES = []  # Could add coastline detail later


# =============================================================================
# Frame data recorder
# =============================================================================

class MapRecorder:
    """Records per-year data needed for map visualisation."""

    def __init__(self):
        self.frames: list[dict] = []  # One dict per recorded year

    def record(self, world: WorldState):
        """Capture one frame of map data."""
        frame = {
            "year": world.year,
            "regions": {},
            "edges": {},
            "polities": {},
            "events": [e.summary for e in world.events
                       if e.severity in ("crisis", "catastrophe")],
        }

        # Build polity→colour mapping (stable assignment)
        polity_ids = sorted(world.polities.keys())
        polity_color = {}
        for i, pid in enumerate(polity_ids):
            polity_color[pid] = POLITY_PALETTE[i % len(POLITY_PALETTE)]

        for rid, region in world.regions.items():
            pid = region.polity_id
            frame["regions"][rid] = {
                "population": region.population.total_population,
                "polity_id": pid,
                "color": polity_color.get(pid, "#CCCCCC") if pid else "#CCCCCC",
                "food_adequacy": np.mean([
                    c.food_adequacy for c in region.population.cohorts
                ]) if region.population.cohorts else 0,
                "resilience": region.environment.ecosystem_resilience,
            }

        for eid, conn in world.connections.items():
            frame["edges"][eid] = {
                "a": conn.region_a_id,
                "b": conn.region_b_id,
                "type": conn.edge_type,
                "trade": conn.trade_flow_a_to_b + conn.trade_flow_b_to_a,
                "cx": getattr(conn, 'curve_x', 0),
                "cy": getattr(conn, 'curve_y', 0),
            }

        for pid, polity in world.polities.items():
            if polity.is_active and polity.controlled_region_ids:
                frame["polities"][pid] = {
                    "name": polity.name,
                    "color": polity_color.get(pid, "#CCCCCC"),
                    "legitimacy": polity.legitimacy,
                    "regions": list(polity.controlled_region_ids),
                }

        self.frames.append(frame)


# =============================================================================
# Static map renderer
# =============================================================================

def render_frame(ax, frame: dict, positions: dict, title: str = "",
                 bg_image=None):
    """Render a single frame of the network map."""
    ax.clear()

    # Background
    if bg_image is not None:
        ax.imshow(bg_image, extent=[-5.5, 6.0, -4.5, 5.0],
                  aspect='auto', alpha=0.3, zorder=0)
        ax.set_facecolor("#f4ecd8")  # Parchment behind image
    else:
        ax.set_facecolor("#D6EAF8")
    ax.set_xlim(-5.5, 6.0)
    ax.set_ylim(-4.5, 5.0)
    ax.set_aspect('equal')
    ax.axis('off')

    # Title
    year = int(frame["year"])
    if title:
        ax.set_title(title, fontsize=14, fontweight='bold', pad=10)
    ax.text(0.5, 1.02, f"Year {year}", transform=ax.transAxes,
            ha='center', fontsize=11, color='#555555')

    # Draw edges (with bezier curve support)
    for eid, edge_data in frame["edges"].items():
        a_id = edge_data["a"]
        b_id = edge_data["b"]
        if a_id not in positions or b_id not in positions:
            continue

        ax_pos, ay_pos = positions[a_id]
        bx_pos, by_pos = positions[b_id]
        etype = edge_data["type"]
        style = EDGE_STYLES.get(etype, EDGE_STYLES[EdgeType.LAND_BORDER])

        trade = edge_data["trade"]
        lw = 0.8 + min(3.0, trade / 50.0)

        # Curve offset (from scenario JSON cx/cy values)
        cx = edge_data.get("cx", 0)
        cy = edge_data.get("cy", 0)

        if abs(cx) > 0.01 or abs(cy) > 0.01:
            # Draw as quadratic bezier using matplotlib Path
            from matplotlib.path import Path as MplPath
            import matplotlib.patches as mpatches_path
            mid_x = (ax_pos + bx_pos) / 2 + cx * 2
            mid_y = (ay_pos + by_pos) / 2 + cy * 2
            verts = [(ax_pos, ay_pos), (mid_x, mid_y), (bx_pos, by_pos)]
            codes = [MplPath.MOVETO, MplPath.CURVE3, MplPath.CURVE3]
            path = MplPath(verts, codes)
            patch = mpatches_path.PathPatch(
                path, fill=False,
                linewidth=lw, zorder=1,
                **{k: v for k, v in style.items() if k != 'color'},
                edgecolor=style.get('color', '#888'),
            )
            ax.add_patch(patch)
        else:
            ax.plot([ax_pos, bx_pos], [ay_pos, by_pos],
                    linewidth=lw, **style, zorder=1)

    # Draw nodes
    max_pop = max((r["population"] for r in frame["regions"].values()), default=1)
    max_pop = max(max_pop, 1000)

    for rid, rdata in frame["regions"].items():
        if rid not in positions:
            continue
        x, y = positions[rid]
        pop = rdata["population"]
        color = rdata["color"]

        # Size proportional to population (sqrt scaling)
        size = 100 + 800 * (pop / max_pop) ** 0.5

        # Border darkness indicates food stress
        food_adeq = rdata["food_adequacy"]
        edge_color = "#CC0000" if food_adeq < 0.7 else "#333333"
        edge_width = 2.5 if food_adeq < 0.7 else 1.0

        ax.scatter(x, y, s=size, c=color, edgecolors=edge_color,
                   linewidths=edge_width, zorder=3, alpha=0.9)

        # Label
        label = rid.capitalize()
        if len(label) > 10:
            label = label[:10]
        ax.text(x, y - 0.45, label, ha='center', va='top',
                fontsize=6, fontweight='bold', color='#333333', zorder=4)

        # Population count
        if pop > 0:
            pop_str = f"{pop//1000}k" if pop >= 1000 else str(pop)
            ax.text(x, y + 0.35, pop_str, ha='center', va='bottom',
                    fontsize=5, color='#555555', zorder=4)

    # Legend: polities
    legend_handles = []
    for pid, pdata in frame["polities"].items():
        name = pdata["name"]
        if len(name) > 25:
            name = name[:22] + "..."
        leg = f"{name} (L:{pdata['legitimacy']:.0%})"
        patch = mpatches.Patch(color=pdata["color"], label=leg)
        legend_handles.append(patch)

    if legend_handles:
        ax.legend(handles=legend_handles, loc='lower left',
                  fontsize=5, framealpha=0.8, edgecolor='#CCCCCC')

    # Event ticker (bottom right)
    events = frame.get("events", [])
    if events:
        event_text = events[-1][:60]  # Most recent crisis
        ax.text(0.98, 0.02, f"⚡ {event_text}", transform=ax.transAxes,
                ha='right', va='bottom', fontsize=5, color='#CC0000',
                fontstyle='italic')


# =============================================================================
# Animation
# =============================================================================

def create_animation(recorder: MapRecorder, output_path: str,
                     positions: dict = REGION_POSITIONS,
                     fps: int = 4, dpi: int = 120, bg_image=None):
    """Create an animated GIF of the simulation history."""
    if not recorder.frames:
        print("  No frames to animate.")
        return

    fig, ax = plt.subplots(1, 1, figsize=(10, 8))

    def update(frame_idx):
        frame = recorder.frames[frame_idx]
        render_frame(ax, frame, positions, title="The Inner Sea",
                     bg_image=bg_image)
        return []

    anim = FuncAnimation(
        fig, update,
        frames=len(recorder.frames),
        interval=1000 // fps,
        blit=False,
    )

    writer = PillowWriter(fps=fps)
    anim.save(output_path, writer=writer, dpi=dpi)
    plt.close()
    print(f"  Animation saved: {output_path} ({len(recorder.frames)} frames)")


def create_static_map(frame: dict, output_path: str,
                      positions: dict = REGION_POSITIONS,
                      bg_image=None):
    """Save a single static map frame as PNG."""
    fig, ax = plt.subplots(1, 1, figsize=(12, 9))
    render_frame(ax, frame, positions, title="The Inner Sea",
                 bg_image=bg_image)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Static map saved: {output_path}")


# =============================================================================
# Main: run simulation with map recording
# =============================================================================

def run():
    from test_inner_sea import create_inner_sea_world, SimRecorder, plot_inner_sea
    from collections import defaultdict

    print("=" * 60)
    print("World Engine — Animated Map Visualisation")
    print("=" * 60)

    world = create_inner_sea_world()
    map_rec = MapRecorder()
    chart_rec = SimRecorder(world)

    num_years = 200
    print(f"\nRunning {num_years}-year simulation with map recording...\n")

    for tick in range(num_years * 4):
        simulate_tick(world)

        # Record map every 2 years (at summer) for smooth animation
        if world.season == Season.SUMMER and int(world.year) % 2 == 0:
            map_rec.record(world)

        # Record charts annually
        if world.season == Season.SUMMER:
            chart_rec.record(world)

        # Progress
        if world.season == Season.SPRING and (int(world.year) - 10000) % 50 == 0:
            total = sum(r.total_population for r in world.regions.values())
            n_polities = len([p for p in world.polities.values()
                              if p.is_active and p.controlled_region_ids])
            print(f"  Year {int(world.year)}: pop={total:,}, polities={n_polities}")

        if world.tick % 4 == 0:
            world.flush_events()

    # Political history
    political = [e for e in world.history
                 if any(t in e.tags for t in
                        ["rebellion", "secession", "polity_formed",
                         "polity_dissolved", "war_declaration", "war_ended",
                         "conquest", "absorption", "territory_change"])]
    if political:
        print(f"\n--- Political History ({len(political)} events) ---")
        for e in political:
            print(f"  Year {int(e.year)}: {e.summary}")

    # Generate outputs
    base = "/mnt/user-data/outputs/inner_sea"
    print(f"\nGenerating visualisations...")

    # Static maps: start, middle, end
    if map_rec.frames:
        create_static_map(map_rec.frames[0], f"{base}_map_start.png")
        mid = len(map_rec.frames) // 2
        create_static_map(map_rec.frames[mid], f"{base}_map_mid.png")
        create_static_map(map_rec.frames[-1], f"{base}_map_end.png")

    # Animated GIF
    print("  Creating animation (this may take a minute)...")
    create_animation(map_rec, f"{base}_animated.gif", fps=4, dpi=100)

    # Charts
    plot_inner_sea(chart_rec, base)

    print("\n✓ Complete.")


if __name__ == "__main__":
    run()
