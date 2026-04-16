"""
World Engine — Calibration Constants

All empirical parameters in one place, anchored to the research documents:
    [CAL1] Calibration Reference: Early Modern Baseline (43 parameters)
    [CAL2] Extended Temporal Parameters (1900/1950/renewable-max/collapse)
    [CAL3] Resources and Bioengineering at 10,000 CE

Each constant includes:
    - Value and unit
    - Source reference
    - Confidence level: HIGH / MEDIUM / LOW
    - Notes on variation

The setting default is "RENEWABLE_MAX" — a scientifically advanced society
running entirely on renewable energy at ~10,000 CE. Override for other eras.
"""

from world_engine.enums import BiomeType, EnergySource, Industry

# =============================================================================
# ENVIRONMENT — NPP, regeneration, regime shifts
# =============================================================================

# Maximum NPP by biome (tonnes dry biomass / hectare / year)
# Source: [CAL1] §1, Lieth & Whittaker 1975, MODIS validation
# Confidence: HIGH
# The renewable-max values include +10–15% from scientific silviculture
BIOME_NPP_MAX = {
    BiomeType.TROPICAL_FOREST: 20.0,    # Range 10–35
    BiomeType.TEMPERATE_FOREST: 12.0,   # Range 6–25
    BiomeType.BOREAL_FOREST: 4.0,       # Range 2–9 (was 6.0)
    BiomeType.GRASSLAND: 6.0,           # Range 2–15
    BiomeType.SAVANNA: 7.0,             # Range 2–20 (was 8.0)
    BiomeType.SHRUBLAND: 5.0,           # Range 2–10 (was 4.0)
    BiomeType.WETLAND: 20.0,            # Range 8–40 (was 15.0)
    BiomeType.DESERT: 0.3,              # Range 0–2.5 (was 0.5)
    BiomeType.TUNDRA: 1.4,              # Range 0.1–4 (was 1.5)
    BiomeType.ALPINE: 1.0,              # Range 0.1–3 (was 2.0)
}

# Soil regeneration: years to 50% recovery by climate zone
# Source: [CAL1] §2, medieval 3-field evidence, tropical shifting cultivation
# Model: recovery fraction per year = ln(2) / half_recovery_years
# Confidence: MEDIUM
REGEN_RATES = {
    # Soil: N. Europe 1.5 yr, Mediterranean 3 yr, tropics 8 yr → use temperate avg
    "soil": 0.014,       # ~50 year half-recovery (was 0.01 = 70y)
    # Forest: B(t) = Bmax × (1 − e^(−kt)), k=0.014 for temperate
    # 50 yr to 50% recovery → ln(2)/50 = 0.014
    "forest": 0.014,     # 50y half-recovery (was 0.05 = 14y, too fast)
    # Water: fast, unchanged
    "water": 0.20,       # ~3.5y half-recovery
    # Marine: fisheries recover in 15–30 years if left alone
    "marine": 0.035,     # ~20y half-recovery (was 0.03 = 23y)
}

# Degradation sensitivity to HANPP overuse (quadratic coefficient)
# Source: [CAL1] §5 — desertification at <30% veg cover; fishery collapse at <20% stock
# Confidence: MEDIUM
DEGRAD_RATES = {
    "soil": 0.04,    # Was 0.03; soil is fragile (1mm/yr formation vs 10–100mm/yr erosion)
    "forest": 0.06,  # Was 0.08; forests more resilient than soil
    "water": 0.05,   # Unchanged
    "marine": 0.08,  # Was 0.06; fisheries collapse sharply
}

# Regime shift threshold — ecosystem resilience below which recovery is
# extremely slow or impossible
# Source: [CAL1] §5 — desertification at <15–30% veg; fishery at <20% stock
# Confidence: MEDIUM
RESILIENCE_CRITICAL = 0.20  # Unchanged; well-supported by literature

# HANPP conversion: NPP appropriated per tonne of food/timber produced
# Source: [CAL1] §4, Haberl et al. 2007
# Confidence: MEDIUM-HIGH
NPP_PER_FOOD_TONNE = 7.0    # Unchanged; ~7 tonnes NPP per tonne food is standard
NPP_PER_TIMBER_TONNE = 2.0  # Unchanged

# Seasonal NPP distribution unchanged — well-calibrated already


# =============================================================================
# ECONOMY — productivity, energy, food, trade
# =============================================================================

# --- Physical energy constants ---

# Human muscle power: 75W × 8h/day × 90 days/season
# Source: Smil 2017, Energy and Civilization
# Confidence: HIGH
HUMAN_POWER_GJ_SEASON = 75 * 8 * 3600 * 90 / 1e9  # = 0.194 GJ

# Draft animal: 500W × 6h/day × 90 days/season
# Source: Smil 2017
# Confidence: HIGH
ANIMAL_POWER_GJ_SEASON = 500 * 6 * 3600 * 90 / 1e9  # = 0.972 GJ

# Biomass energy density (dry wood)
# Source: [CAL1] §10 — 15–20 MJ/kg
# Confidence: HIGH
BIOMASS_GJ_PER_TONNE = 18.0  # Unchanged

# Charcoal energy density (for reference)
CHARCOAL_GJ_PER_TONNE = 30.0  # 29–33 MJ/kg [CAL2] §tech

# --- Agricultural productivity ---

# Food output per agricultural worker per season (tonnes grain-equivalent)
# Source: [CAL1] §8 — early modern Europe feeds 1.5–2.5 people/farmer
#   → gross output ~1.0–1.5 t/worker/year → 0.25–0.375/season
# For renewable-max: scientific agriculture + biomass mechanisation
#   → feeds 12–18 people/farmer [CAL2] §8 → ~3–4.5 t/yr → 0.75–1.1/season
# SETTING DEFAULT: early_modern starting value; technology improves it
# Confidence: MEDIUM-HIGH
AGRI_BASE_OUTPUT = 0.30      # Was 0.34; recalibrated to 1.2 t/yr = feeds 2.4 people
                              # (low end of early modern range, appropriate for starting)

# Forestry: managed coppice yields 3 t dry wood/ha/yr [CAL1] §10
# At 0.3 ha/worker and 90 day season → ~0.9 t/season is reasonable
# Source: [CAL1] §10
# Confidence: MEDIUM
FORESTRY_BASE_OUTPUT = 0.60  # Was 0.70; slightly reduced for realism

# Fisheries: pre-industrial yields ~1–2 t/km² shelf/yr [CAL1] §6
# Per-capita seafood ~10–15 kg/yr; low productivity per worker
# Confidence: LOW-MEDIUM
FISH_BASE_OUTPUT = 0.20      # Was 0.25; pre-industrial fishing is labour-intensive

# Mining: ~0.5 t ore/worker/season is reasonable for pre-industrial
# Confidence: LOW
MINING_BASE_OUTPUT = 0.40    # Was 0.50; reduced slightly

# Generic (manufacturing, services)
GENERIC_BASE_OUTPUT = 0.30   # Was 0.34; consistent with agriculture

# --- Food consumption ---

# Per capita food consumption per season (tonnes grain-equivalent)
# Source: [CAL1] §11 — 200 kg/person/year ÷ 4 = 0.050 t/season
#   Allen's "bare bones basket": 170–180 kg → 0.045/season
#   Medieval England: 170–250 kg → 0.043–0.063
#   FAO minimum: 250 kg → 0.063
# Note: our value includes all food as grain-equivalent
# Confidence: MEDIUM (significant scholarly disagreement)
FOOD_PER_CAPITA_SEASON = 0.050   # Was 0.0625; recalibrated to 200 kg/yr

# Food spoilage rate per season
# Source: [CAL1] §12 — temperate pre-industrial: 10–20% per year
#   = 2.5–5% per season; well-managed granaries 5–10%/yr = 1.3–2.5%/season
# For renewable-max: scientific storage achieves 5–8%/yr [CAL2] §12
# Confidence: MEDIUM
FOOD_SPOILAGE_RATE = 0.03    # Was 0.05; = 12%/yr, mid-range for temperate

# Non-food commodity spoilage per season
# Timber, metals, manufactures deteriorate much slower than food
# Confidence: LOW
GENERAL_SPOILAGE_RATE = 0.02  # Was 0.03; metals/manufactures barely spoil

# Household fuel consumption (tonnes wood/person/season)
# Source: [CAL1] §9 — household needs ~1.5 t wood/household/yr, 5 per household
#   = 0.3 t/person/yr = 0.075/season
# Confidence: MEDIUM-HIGH
FUEL_PER_CAPITA_SEASON = 0.075  # Unchanged

# --- Trade ---

# Gravity model constant and distance exponent
# Source: [CAL1] §13 — pre-industrial β = 2.0–2.5
#   Roman Empire: β ≈ 2.4 (Flückiger et al. 2022)
#   Integrated polities: β ≈ 2.0; fragmented: β ≈ 2.5–3.0
# For renewable-max: better ships but no telegraph → ~2.0
# Confidence: MEDIUM-HIGH
TRADE_GRAVITY_CONSTANT = 0.5    # Unchanged
TRADE_DISTANCE_EXPONENT = 2.0   # Was 1.2; increased to match historical evidence

# Transport cost ratios: road:river:sea = 1:6:50 [CAL1] §13
# Sea trade is dramatically cheaper; overland bulk trade uneconomic >100 miles
# This affects the gravity model via edge-specific friction

# Terms of trade: manufactures/raw materials ~2.5:1 [CAL1] §14
# Already reflected in COMMODITY_VALUE dict in enums.py

# --- Capital depreciation ---

# Source: [CAL1] §15 — economy-wide weighted average 2.5–3.0%/yr
# For renewable-max: 4–6%/yr (more wood/biomass components) [CAL2] §15
# Per-season rate = annual / 4
# Confidence: MEDIUM
CAPITAL_DEPRECIATION_RATE_SEASON = 0.035 / 4.0  # ~3.5%/yr; = 0.00875/season


# =============================================================================
# DEMOGRAPHICS — vital rates, migration, epidemics
# =============================================================================

# Base vital rates (per year)
# Source: [CAL1] §17 — Wrigley & Schofield 1981
#   NW Europe "low-pressure" regime: CBR 30–35, CDR 28–32
#   "High-pressure" (Asia, S.Europe): CBR 38–45, CDR 35–42
# For renewable-max: CBR 15–35 (contraception available), CDR 8–12
# Starting (early_modern default): CBR 35, CDR 30
# Confidence: HIGH for England; MEDIUM for others
BASE_BIRTH_RATE = 0.035      # Was 0.040; NW European low-pressure regime
BASE_DEATH_RATE = 0.030      # Unchanged; appropriate for early modern

# Food effect on vital rates
# Source: [CAL1] §17 — crisis mortality 1.5–5× normal
#   Below ~70% adequacy: sharp mortality increase
# Confidence: MEDIUM
BIRTH_FOOD_ELASTICITY = 0.5   # Unchanged
DEATH_FOOD_ELASTICITY = -1.5  # Was -1.0; steeper mortality at low food
                               # (empirical: famines kill at 3–5× normal rate)

# Food per capita (same as economy, defined once)
# (Use FOOD_PER_CAPITA_SEASON from economy section)

# Migration
# Source: [CAL1] §19 — local moves 5–15%/yr, long-distance 0.1–0.5%/yr
#   Model migration is regional (30–100km), so use 1–3%/yr
# Confidence: MEDIUM
BASE_MIGRATION_RATE = 0.02   # Was 0.01; increased to 2% for regional moves

# Skill transitions
# Source: [CAL1] §23 — ~15% skilled artisans, ~5% elite
#   Transition rate depends on education investment
# Confidence: LOW (few historical estimates)
UNSKILLED_TO_SKILLED_RATE = 0.005   # Unchanged; 0.5%/yr reasonable
SKILLED_TO_ELITE_RATE = 0.001       # Unchanged

# Elite overproduction threshold
# Source: [CAL1] §21 — instability at ~2.5× baseline elite fraction
#   Baseline: 1–2% of population
# Confidence: MEDIUM
ELITE_OVERPRODUCTION_THRESHOLD = 2.5  # × baseline elite fraction

# Epidemics
# Source: [CAL1] §20 — any significant crisis: every 5–7 years
#   Major epidemics during active pandemic: every 10–20 years
#   Mortality: 5–20% per outbreak in plague era
# For starting period: base 5% annual probability ≈ every 20 years
# Confidence: MEDIUM
BASE_EPIDEMIC_PROBABILITY = 0.05     # Was 0.02; increased to ~5%/yr
                                      # = one every ~20 years on average
EPIDEMIC_SEVERITY_RANGE = (0.02, 0.20)  # Was (0.01, 0.15)
                                         # 2–20% mortality matches historical range


# =============================================================================
# POLITY — legitimacy, asabiyyah, lifecycle
# =============================================================================

# Secular cycle timing
# Source: [CAL1] §28 — full cycle ~260 years (range 160–335)
#   Integrative: ~155 yr; disintegrative: ~110 yr
#   Asabiyyah half-life: ~60 years [CAL1] §29
# Confidence: HIGH for cycle existence; MEDIUM for durations

# Asabiyyah age decay: to halve in ~60 years → ln(2)/60 = 0.0116/yr
ASABIYYAH_AGE_DECAY = 0.012      # Was 0.002; now calibrated to ~60yr half-life

# Luxury/prosperity decay
# Source: Ibn Khaldun — 3–5 generation dynasty cycle (~120–200 yr)
#   Prosperity accelerates decline
# Confidence: MEDIUM
ASABIYYAH_LUXURY_DECAY = 0.005   # Was 0.003; stronger luxury effect

# Cultural diversity decay
ASABIYYAH_DIVERSITY_FACTOR = 0.008  # Was 0.01; slightly reduced

# Renewal mechanisms
# Source: [CAL1] §28–29 — war, external threat, homogeneity, governance
ASABIYYAH_WAR_RENEWAL = 0.08    # Was 0.05; war is the primary solidarity driver
ASABIYYAH_THREAT_RENEWAL = 0.03  # Was 0.02
ASABIYYAH_HOMOGENEITY_BONUS = 0.003  # Was 0.002
ASABIYYAH_GOVERNANCE_BONUS = 0.003   # Was 0.002
ASABIYYAH_REVIVAL_PROB = 0.01   # Was 0.005; ~once per 100 years
ASABIYYAH_REVIVAL_BOOST = 0.10  # Was 0.08

# Legitimacy
# Source: [CAL1] §30–31 — tax extraction 5–25% of GDP
#   Institutions: inclusive → +0.15–0.5%/yr GDP growth
# Confidence: MEDIUM-HIGH
BASE_LEGITIMACY_GAIN = 0.02      # Was 0.03; slower baseline
MAX_LEGITIMACY_DRAIN = 0.08      # Was 0.10; slightly lower cap
FOOD_STRESS_THRESHOLD = 0.75     # Was 0.70; higher threshold (more sensitive)

# Institutional drift: very slow
# Source: [CAL1] §31 — Venice's decline took centuries
INSTITUTION_DRIFT_RATE = 0.003   # Was 0.005; slower institutional change

# Rebellion/secession thresholds
REBELLION_LEGITIMACY_THRESHOLD = 0.12  # Was 0.15; slightly lower
REBELLION_FACTION_THRESHOLD = 0.30     # Unchanged
SECESSION_LEGITIMACY_THRESHOLD = 0.20  # Was 0.25; lower
SECESSION_CULTURE_DISTANCE = 1.5       # Unchanged


# =============================================================================
# DIPLOMACY & CONFLICT
# =============================================================================

# War frequency
# Source: [CAL1] §32 — Levy 1983: war-onset ~10–13% per year per major power
#   War threshold: hostility must accumulate over years of tension
# Confidence: MEDIUM-HIGH

# Relations dynamics
RELATION_TRADE_WEIGHT = 0.015    # Was 0.02; trade helps less
RELATION_CULTURE_WEIGHT = 0.01   # Unchanged
RELATION_BORDER_FRICTION = 0.025  # Was 0.02; borders are dangerous
RELATION_COMPETITION = 0.015     # Was 0.01; natural rivalry stronger
GRIEVANCE_DECAY_PER_YEAR = 0.015  # Was 0.02; grievances last longer

# Tension events
BORDER_INCIDENT_BASE_PROB = 0.06  # Was 0.08; slightly lower
TRADE_DISPUTE_PROB = 0.04         # Was 0.05
SUCCESSION_INTERFERENCE_PROB = 0.12  # Was 0.15

# War initiation
WAR_THRESHOLD = -0.45             # Was -0.4; slightly harder to reach
WAR_BASE_PROB = 0.08              # Was 0.05; but threshold harder → net ~10%/yr
                                   # Targets Levy's 10–13%/yr per major power

# Combat
# Source: [CAL1] §35 — linear Lanchester; battles end at 10–20% casualties
#   Morale/rout is the primary ending mechanism
# Source: [CAL1] §34 — disease kills 2–5× battle deaths
# Confidence: LOW (Lanchester is a gross simplification)
ATTRITION_RATE = 0.06             # Was 0.08; lowered for slightly longer wars

# War exhaustion
# Source: [CAL1] §36 — fiscal exhaustion after 3–5 years
#   Exhaustion per year ~20% → per season ~5%
# Confidence: MEDIUM
EXHAUSTION_PER_SEASON = 0.05      # Was 0.06; calibrated to 3–5 yr wars
PEACE_EXHAUSTION_THRESHOLD = 0.65  # Was 0.7; slightly lower

# War duration target: median 2–3 years [CAL1] §33
# At 0.05/season exhaustion → 0.20/yr → reaches 0.65 in ~3.25 years ✓

# Casus belli modifiers
CASUS_TERRITORIAL_CLAIM = 0.08   # Was 0.10
CASUS_REVENGE = 0.04             # Was 0.05


# =============================================================================
# TECHNOLOGY
# =============================================================================

# Innovation rate
# Source: [CAL1] §37 — 8–16 significant innovations per century (1000–1500 CE)
#   Song China: 15–30/century
# For model: innovation probability per region per year, scaled by knowledge
# Confidence: LOW-MEDIUM
BASE_INNOVATION_PROB = 0.03      # Was 0.05; reduced (innovation is rare)
INNOVATION_MIN = 0.005           # Was 0.01; lower floor
INNOVATION_MAX = 0.03            # Was 0.05; lower ceiling

# Diffusion
# Source: [CAL1] §38 — intra-European: 20–100 years
#   Printing press: ~50 years to all Europe (~50 km/yr)
# Model: fraction transferred per year per trade link
# Confidence: MEDIUM
DIFFUSION_RATE = 0.02            # Was 0.03; slightly slower

# Capability maintenance
# Source: [CAL1] §39 — technologies lost within 1–3 generations after collapse
#   <50 practitioners → high extinction risk
#   <10 practitioners → near-certain loss
# Confidence: HIGH for timelines
CAPABILITY_DECAY_RATE = 0.04     # Was 0.05; slightly slower decay

# Technology adoption
# Source: [CAL1] §38 — invention to widespread adoption: 20–40 years
#   = ~3–5% adoption per year
# Confidence: MEDIUM
ADOPTION_RATE = 0.05             # Was 0.1; halved for realism
