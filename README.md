# World Engine

A hybrid agent-based and systems-dynamics simulation for worldbuilding, emergent-history generation, and strategy gaming. Designed primarily to generate plausible histories for a "realistic steampunk" world circa 10,000 CE whose near-steady-state economy runs on renewable resources — but structured to support other settings, including simplified historical scenarios.

**Status:** v0.5, ~9,800 lines of Python across 32 modules. Runs a 12-region test world ("The Inner Sea") across 200-year simulations with seasonal ticks. Includes a browser-based scenario editor and a JSON scenario definition system.

## What it does

Given an initial world state — regions, connections, polities, and their properties — the World Engine simulates centuries of history through seasonal ticks. It generates emergent dynamics rather than scripted events:

- **Demographics**: births, deaths, migration, epidemics, elite overproduction
- **Economy**: physical-unit input-output production, multi-commodity trade, labour allocation, resource extraction
- **Environment**: NPP, ecosystem stocks, regime shifts, HANPP feedback
- **Polity**: legitimacy, asabiyyah (Ibn Khaldun-style cohesion), institutional drift, rebellions, secessions, dissolutions
- **Diplomacy & conflict**: tension events, war initiation, Lanchester combat, conquest, war exhaustion
- **Culture**: bounded-confidence opinion dynamics, identity salience, faction formation
- **Technology**: 30-capability prerequisite graph across 7 domains, innovation, diffusion, capability loss
- **Non-renewable resources**: metals as recyclable pools with dissipative losses, phosphorus as a circular-economy constraint

A typical 200-year run produces ~2,500 events including wars, rebellions, conquests, polity dissolutions, epidemics, and resource crises — none of them scripted.

## Design principles

- **Emergence over scripting.** No hardcoded historical events; everything arises from mechanics. Migration, factions, state collapse, and technological change arise endogenously from layer interactions.
- **Prerequisite graphs over tech trees.** Capabilities depend on other capabilities, infrastructure, and knowledge — not on a linear "tech level" score.
- **Mechanics grounded in research, with explicit assumptions.** Every calibration constant in `world_engine/calibration.py` cites a source or flags its uncertainty.
- **Parametric interpretability** — Parameters have physical units and
   historical anchoring. Assumptions are flagged with `# ASSUMPTION:` comments.
- **Tractability over complexity.** No added depth unless it clearly pays off in richer behaviour.
- **Dimensional consistency** — Population in persons, food in tonnes,
   energy in GJ, land in hectares, time in seasons.
- **Architecture ready for LLM umpires and web UIs** without building them prematurely. Serialisable state, queryable API, structured event logs, snapshot/fork capability.

## Simulation Layers

### Environment
Computes Net Primary Production (NPP) from climate via the Miami model
(Lieth 1975). Tracks ecosystem stocks (soil, forest, water, marine) with
logistic regeneration and nonlinear degradation driven by HANPP ratio.
Regime shifts occur when resilience drops below a critical threshold.

### Economy
Input-output production with 9 industries. Agriculture is land-limited and
labour-constrained; manufacturing is capital- and energy-constrained.
Labour force participation varies with food stress (50-65%). Trade follows
a gravity model along graph edges. Food spoilage at 5%/season.

### Demographics
Cohort-based population with Malthusian growth constraint. Skill transitions
(unskilled → skilled → elite) depend on education investment. Push-pull
migration along edges. Stochastic epidemics spread along trade routes.
Elite overproduction tracked per Turchin's structural-demographic theory.

### Culture & Opinion
Bounded confidence model on 4 cultural axes. Material conditions create
directional pressure on opinions. Social influence with asymmetric elite
effects and institutional amplification. Identity salience activates when
correlated with material grievance. Factions emerge via clustering.

### Technology
Three-parameter profiles (λ, η, μ) per industry evolve through stochastic
innovation, investment-proportional adoption, and network diffusion.
Capability prerequisite graph for qualitative leaps. Technology loss when
practitioner networks shrink.

### Polity
Legitimacy stock driven by policy alignment, food adequacy, and elite
pressure. Asabiyyah decays with age/luxury, renewed by external threat.
Institutions drift slowly toward governance-type attractors. Taxation
proportional to institutional quality.

### Diplomacy & Conflict
Continuous bilateral relations. War as structured process (tension →
mobilisation → combat → resolution). Lanchester-based combat with tier
modifiers. War exhaustion drives peace-seeking. Grievances decay slowly.

## Tick Structure

4 seasons per year. Environment, economy, resources, and war-resolution run every season. Demographics, culture, technology, polity, and diplomatic initiation run annually (on the winter tick).

## Data model 

`WorldState` is a fully serialisable container of `Region`, `Connection`, `Polity`, and `DiplomacyState` objects. Each `Region` aggregates state from all simulation layers. This makes it straightforward to snapshot, serialise to JSON, and eventually hand to an LLM umpire as context.

## Key References

- Turchin (2003): *Historical Dynamics* — secular cycles, asabiyyah
- D'Alessandro et al. (2020): EUROGREEN model — I-O structure, tech change
- Haberl et al. (2007): HANPP framework
- Smil (2017): *Energy and Civilization* — energy budget calibration
- Deffuant et al. (2000): bounded confidence opinion dynamics
- Acemoglu & Robinson (2012): inclusive vs extractive institutions
- Lieth (1975): Miami model for NPP estimation


## Architecture

Three layers, cleanly separated:

```
world_engine/
├── enums.py            — Industries, commodities, biomes, etc.
├── capabilities.py     — 30-capability prerequisite graph
├── calibration.py      — All empirical parameters, centralised, with sources
├── scenario.py         — JSON scenario loader/saver
├── models/             — State (pure dataclasses, serialisable)
│   ├── environment.py
│   ├── economy.py
│   ├── demographics.py
│   ├── culture.py
│   ├── technology.py
│   ├── polity.py
│   ├── diplomacy.py
│   ├── resources.py
│   ├── region.py
│   ├── connection.py
│   └── world.py
└── simulation/         — Pure tick functions operating on state
    ├── environment.py
    ├── economy.py
    ├── demographics.py
    ├── culture.py
    ├── technology.py
    ├── polity.py
    ├── diplomacy.py
    ├── resources.py
    └── tick.py         — Orchestrator
```

## Calibration

All empirical parameters live in `world_engine/calibration.py` with source citations to three research documents (see `docs/`):

- **[CAL1]** Early modern Europe as baseline, with cross-civilisational extensions
- **[CAL2]** Temporal extensions (1900, 1950, renewable-maximum, collapse floor)
- **[CAL3]** Resources and bioengineering at 10,000 CE

Key calibrated values include:
- Agricultural output 0.30 t food/worker/season (~one farmer feeds 6 people)
- Food consumption 200 kg/person/year
- Asabiyyah half-life 60 years (Ibn Khaldun)
- Trade gravity β = 2.0 (calibrated to Roman pottery distribution)
- War onset ~10–13%/yr per major power (Levy 1983)
- Phosphorus collection efficiency 85% (closed-loop 10,000 CE society)

Every constant includes a confidence level (HIGH/MEDIUM/LOW) and a source reference.

## Running a simulation

```bash
python test_inner_sea.py
```

This loads the 12-region Inner Sea world, simulates 200 years, and outputs:
- Per-region time-series charts (population, food, legitimacy, resources, etc.)
- Per-polity charts (territory, military, asabiyyah, institutions)
- A narrative political history log

## Scenario system

Worlds are defined in JSON. The format captures regions (with environment, climate, resources), connections (with curve offsets for map display), polities, and diplomatic relations. Background maps can be embedded as data URLs.

```python
from world_engine.scenario import load_scenario, save_scenario

world = load_scenario("inner_sea.json")
# ... simulate ...
save_scenario(world, "snapshot.json")
```

## Browser scenario editor

`scenario_editor.html` is a single-file browser app (no build step, no dependencies) that lets you:

- Create, edit, and delete regions, connections, and polities
- Drag regions to position them
- Ctrl+drag connection midpoints to create curved routes
- Upload a background map image (embedded in the JSON)
- Autosave to `localStorage`, import/export JSON files

Designed with an 1800s-printed-book aesthetic (parchment, IM Fell English + Playfair Display + Source Code Pro, copper accents) to match the steampunk setting.

## What's next

Roughly in order of priority:

1. **Sensitivity analysis.** Parameter sweeps across hundreds of simulations to identify which constants matter most.
2. **LLM umpire prototype.** Connect to Claude API for gamemaster roleplay — the architecture is ready.
3. **Historical validation.** Simplified Mediterranean scenario (~1000–1500 CE) to test against known patterns.
4. **Bioengineering as a technology layer.** Compounding biological innovation over millennia (the other half of [CAL3]).
5. **Cultural dynamics improvements.** Currently opinions are too inert and factions rarely drive events independently.
6. **Disease model refinement.** Currently a simple stochastic mortality shock.
7. **Polity mergers.** Only conquest and rebellion are implemented; voluntary federation is not.

## Requirements

- Python 3.10+
- numpy, matplotlib, networkx
- No other runtime dependencies

## License
GNU General Public License.

## Acknowledgements

The economy draws on EUROGREEN (D'Alessandro et al. 2020). The secular cycle mechanics draw on Turchin's work on elite overproduction. Ibn Khaldun's asabiyyah concept and Lieth's Miami NPP model appear throughout. Calibration data synthesises Allen and Broadberry on early modern demography, Levy on war frequency, Charpentier Poncelet et al. on metal dissipation, and many other sources documented in `calibration.py`.
