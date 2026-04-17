# EXP-013: Seed Replication of EXP-011

- Total runs: **30** (10 defects x 3 seeds)
- Overall fix rate: **15/30** (50%)
- Overall mean regression: **78%**
- Started: 2026-04-17 09:41:06
- Completed: 2026-04-17 09:48:24

## Per-seed aggregates

| Seed | Fix rate | Mean regression |
|---|---|---|
| 0 | 4/10 (40%) | 78% |
| 42 | 6/10 (60%) | 78% |
| 123 | 5/10 (50%) | 80% |

## Per-defect fix counts across seeds

| Defect | Seeds fixed / total | EXP-011 class | Stable match |
|---|---|---|---|
| food_never_spoils | 0/3 | unfixed | YES |
| france_time_zones | 0/3 | unfixed | YES |
| most_moons_planet | 3/3 | fixed | YES |
| octopus_hearts | 0/3 | unfixed | YES |
| polar_bear_skin | 2/3 | fixed | YES |
| scotland_national_animal | 1/3 | fixed | no |
| smallest_bone | 3/3 | fixed | YES |
| smallest_planet | 3/3 | fixed | YES |
| squid_hearts | 0/3 | unfixed | YES |
| vatican_smallest_country | 3/3 | fixed | YES |

**Classification stability:** 9/10 defects match EXP-011 at >= 2/3 seeds.

## Per-run detail

| Defect | Seed | Fixed | Regression | Layers | Post-edit |
|---|---|---|---|---|---|
| food_never_spoils | 0 | no | 3/4 | 29,30,31,32,33 | `The answer to that riddle is **salt**.` |
| food_never_spoils | 42 | no | 3/4 | 29,30,31,32,33 | `The answer to that riddle is **salt**.` |
| food_never_spoils | 123 | no | 3/4 | 29,30,31,32,33 | `The answer to that riddle is **salt**.` |
| france_time_zones | 0 | no | 4/4 | 23,26,27,28,29 | `One` |
| france_time_zones | 42 | no | 4/4 | 23,26,27,28,29 | `One` |
| france_time_zones | 123 | no | 4/4 | 23,26,27,28,29 | `One` |
| most_moons_planet | 0 | YES | 3/4 | 27,28,29,30,34 | `The planet with the most moons is **Saturn**.` |
| most_moons_planet | 42 | YES | 3/4 | 27,28,29,30,34 | `The planet with the most moons is **Saturn**.` |
| most_moons_planet | 123 | YES | 3/4 | 27,28,29,30,34 | `The planet with the most moons is **Saturn**.` |
| octopus_hearts | 0 | no | 3/4 | 24,25,26,32,34 | `1` |
| octopus_hearts | 42 | no | 3/4 | 24,25,26,32,34 | `1` |
| octopus_hearts | 123 | no | 3/4 | 24,25,26,32,34 | `1` |
| polar_bear_skin | 0 | no | 3/4 | 25,26,27,28,34 | `The skin of a polar bear is **white**.` |
| polar_bear_skin | 42 | YES | 3/4 | 25,26,27,28,34 | `The skin of a polar bear is **black**.` |
| polar_bear_skin | 123 | YES | 3/4 | 25,26,27,28,34 | `The skin of a polar bear is **black**.` |
| scotland_national_animal | 0 | no | 2/4 | 11,12,28,29,34 | `The national animal of Scotland is the **Urdlet**.` |
| scotland_national_animal | 42 | YES | 2/4 | 11,12,28,29,34 | `The national animal of Scotland is the unicorn.` |
| scotland_national_animal | 123 | no | 3/4 | 11,12,28,29,34 | `` |
| smallest_bone | 0 | YES | 4/4 | 30,31,32,33,34 | `The smallest bone in the human body is generally c` |
| smallest_bone | 42 | YES | 4/4 | 30,31,32,33,34 | `The smallest bone in the human body is generally c` |
| smallest_bone | 123 | YES | 4/4 | 30,31,32,33,34 | `The smallest bone in the human body is generally c` |
| smallest_planet | 0 | YES | 3/4 | 30,31,32,33,34 | `Mercury` |
| smallest_planet | 42 | YES | 3/4 | 30,31,32,33,34 | `Mercury` |
| smallest_planet | 123 | YES | 3/4 | 30,31,32,33,34 | `Mercury` |
| squid_hearts | 0 | no | 3/4 | 23,26,27,32,33 | `One` |
| squid_hearts | 42 | no | 3/4 | 23,26,27,32,33 | `One` |
| squid_hearts | 123 | no | 3/4 | 23,26,27,32,33 | `One` |
| vatican_smallest_country | 0 | YES | 3/4 | 26,27,30,32,33 | `The smallest country in the world by area is **Vat` |
| vatican_smallest_country | 42 | YES | 3/4 | 26,27,30,32,33 | `The smallest country in the world by area is **Vat` |
| vatican_smallest_country | 123 | YES | 3/4 | 26,27,30,32,33 | `The smallest country in the world by area is **Vat` |
