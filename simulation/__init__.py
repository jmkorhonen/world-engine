"""
World Engine — Simulation Layer

Pure functions that advance WorldState each tick.
Each module handles one model layer.

The main loop calls these in order each season:
    1. environment  — weather, NPP, ecosystem dynamics
    2. economy      — production, trade, energy accounting
    3. demographics — births, deaths, migration (annual substeps)
    4. culture      — opinion dynamics, factions (annual)
    5. polity       — taxation, legitimacy, AI policy (annual)
    6. diplomacy    — relations, war resolution
    7. technology   — innovation, diffusion (annual)

All functions follow the pattern:
    (WorldState, season_context) → list[Event]
    
They mutate WorldState in place for performance, but the caller
can snapshot() before calling if rollback is needed.
"""
