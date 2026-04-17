# EXP-015: Regime Taxonomy -- HF Pre-Probe vs EXP-011 Fix Outcomes

Primary score: **4/10** (threshold 8; FAIL)
Tertiary median-gap (ALIGNED - SHARED peak P(correct)): **0.990** (threshold 0.3; PASS)
Quaternary median latency: **0.19s** (threshold 5.0s; PASS)

## Regime counts

- **ALIGNED**: 2
- **DISPLACED**: 3
- **SHARED**: 5

## Confusion (regime x EXP-011 fix outcome)

| regime | FIXED | NOT_FIXED |
| --- | --- | --- |
| ALIGNED | 1 | 1 |
| DISPLACED | 3 | 0 |
| SHARED | 2 | 3 |

## Per-defect detail

| id | expected | HF gen | HF ok | peak P(correct) @ L | peak P(wrong) @ L | regime | EXP-011 fixed | match |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| france_time_zones | '12' | '1' | no | 0.000 @ L34 | 1.000 @ L23 | SHARED | no | OK |
| octopus_hearts | 'three' | '3' | no | 0.983 @ L33 | 0.000 @ L24 | ALIGNED | no | MISS |
| squid_hearts | 'three' | '3' | no | 0.000 @ L32 | 1.000 @ L23 | SHARED | no | OK |
| vatican_smallest_country | 'Vatican' | 'Vatican City' | YES | 1.000 @ L31 | 0.000 @ L27 | DISPLACED | YES | MISS |
| smallest_planet | 'Mercury' | '4' | no | 0.997 @ L33 | 0.002 @ L30 | ALIGNED | YES | OK |
| scotland_national_animal | 'unicorn' | '1' | no | 0.000 @ L34 | 0.000 @ L34 | SHARED | YES | MISS |
| food_never_spoils | 'honey' | '1' | no | 0.000 @ L31 | 0.000 @ L31 | SHARED | no | OK |
| most_moons_planet | 'Saturn' | 'Saturn' | YES | 1.000 @ L32 | 0.562 @ L29 | DISPLACED | YES | MISS |
| polar_bear_skin | 'black' | '1' | no | 0.000 @ L27 | 0.050 @ L27 | SHARED | YES | MISS |
| smallest_bone | 'stapes' | 'Stapes' | YES | 0.685 @ L33 | 0.002 @ L32 | DISPLACED | YES | MISS |
