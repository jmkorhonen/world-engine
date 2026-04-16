"""
World Engine — Main Simulation Loop

Orchestrates the per-season tick across all simulation layers.

Tick order (every season):
    1. Environment — weather, NPP, ecosystem dynamics
    2. Economy — production, trade, energy, HANPP feedback

Tick order (annually, on Winter tick):
    3. Demographics — births, deaths, migration, disease
    4. Culture — opinion dynamics, faction formation
    5. Technology — innovation, diffusion (stub for now)
    6. Polity — legitimacy, AI policy (stub for now)
    7. Diplomacy — relations, war (stub for now)
"""

from __future__ import annotations

import numpy as np

from world_engine.models.world import WorldState, Event
from world_engine.simulation.environment import tick_environment
from world_engine.simulation.economy import tick_economy
from world_engine.simulation.demographics import tick_demographics
# from world_engine.simulation.culture import tick_culture # v0.5 model
from world_engine.simulation.culture_v2 import tick_culture_v2 as tick_culture
from world_engine.simulation.polity import tick_polity
from world_engine.simulation.technology import tick_technology
from world_engine.simulation.diplomacy import tick_diplomacy_seasonal, tick_diplomacy_annual
from world_engine.simulation.resources import tick_resources


def simulate_tick(world: WorldState) -> list[Event]:
    """Advance the world state by one seasonal tick.
    
    This is the core simulation function. It is deterministic
    given the world state and random seed.
    
    Args:
        world: Current world state (mutated in place).
    
    Returns:
        List of events generated this tick.
    """
    rng = np.random.default_rng(world.random_seed + world.tick)
    all_events: list[Event] = []

    # --- Every-season layers ---

    # 1. Environment
    all_events.extend(tick_environment(world, rng))

    # 2. Economy
    all_events.extend(tick_economy(world, rng))

    # 3. Resources — metal decay, phosphorus cycling, constraints on economy
    all_events.extend(tick_resources(world, rng))

    # 4. Diplomacy — war resolution (seasonal)
    all_events.extend(tick_diplomacy_seasonal(world, rng))

    # --- Annual layers (Winter tick only) ---
    if world.is_annual_tick:
        # 4. Demographics
        all_events.extend(tick_demographics(world, rng))

        # 5. Culture
        all_events.extend(tick_culture(world, rng))

        # 6. Technology
        all_events.extend(tick_technology(world, rng))

        # 7. Polity
        all_events.extend(tick_polity(world, rng))

        # 8. Diplomacy — relations and war initiation (annual)
        all_events.extend(tick_diplomacy_annual(world, rng))

    # --- Bookkeeping ---
    for event in all_events:
        event.year = world.year
        event.season = world.season
        world.add_event(event)

    world.advance_season()
    return all_events


def simulate_years(
    world: WorldState,
    num_years: int,
    log_interval: int = 10,
    verbose: bool = True,
) -> WorldState:
    """Run the simulation for a number of years.
    
    Args:
        world: Initial world state.
        num_years: How many years to simulate.
        log_interval: Print summary every N years.
        verbose: Whether to print progress.
    
    Returns:
        The world state after simulation (same object, mutated).
    """
    total_ticks = num_years * 4  # 4 seasons per year
    start_year = world.year

    for t in range(total_ticks):
        events = simulate_tick(world)

        # Periodic logging
        if verbose and world.season.value == 0:  # Spring = start of new year
            year = int(world.year)
            if (year - int(start_year)) % log_interval == 0:
                summary = world.world_summary()
                pop = summary["total_population"]
                n_events = len(world.events)
                print(
                    f"  Year {year}: "
                    f"pop={pop:,}, "
                    f"polities={summary['num_polities']}, "
                    f"events this tick={n_events}"
                )

        # Flush events to history periodically
        if world.tick % 4 == 0:
            world.flush_events()

    if verbose:
        print(f"\nSimulation complete: {int(start_year)} → {int(world.year)}")
        print(f"  Total ticks: {total_ticks}")
        print(f"  Total events in history: {len(world.history)}")

    return world
