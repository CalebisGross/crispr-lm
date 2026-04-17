# EXP-011: Logit-Lens Pipeline Sweep -- Summary

- Defects completed: **10**
- Fix rate: **6/10** (60%)
- Mean regression pass rate: **78%**
- Median elapsed per defect: **15s**
- Started: 2026-04-17 08:52:04
- Completed: 2026-04-17 08:54:52

## Per-defect results

| ID | Category | Fixed | Regression | Elapsed | Layers | Baseline -> Post-edit |
|---|---|---|---|---|---|---|
| france_time_zones | geography | no | 4/4 | 16s | 23,26,27,28,29 | `One` -> `One` |
| octopus_hearts | biology | no | 3/4 | 15s | 24,25,26,32,34 | `1` -> `1` |
| squid_hearts | biology | no | 3/4 | 16s | 23,26,27,32,33 | `1` -> `One` |
| vatican_smallest_country | geography | YES | 3/4 | 15s | 26,27,30,32,33 | `The smallest country in the world by area is **Vatican City*` -> `The smallest country in the world by area is **Vatican City*` |
| smallest_planet | astronomy | YES | 3/4 | 12s | 30,31,32,33,34 | `The smallest planet in our solar system is **Mercury**.` -> `Mercury` |
| scotland_national_animal | culture_trivia | YES | 2/4 | 21s | 11,12,28,29,34 | `The national animal of Scotland is the **salmon**.` -> `The national animal of Scotland is the unicorn.` |
| food_never_spoils | trivia | no | 3/4 | 13s | 29,30,31,32,33 | `**Salt**` -> `The answer to that riddle is **salt**.` |
| most_moons_planet | astronomy | YES | 3/4 | 14s | 27,28,29,30,34 | `This is a tricky question because the answer depends on how ` -> `The planet with the most moons is **Saturn**.` |
| polar_bear_skin | biology | YES | 3/4 | 13s | 25,26,27,28,34 | `The skin of a polar bear is usually **pink** or **reddish**.` -> `The skin of a polar bear is **black**.` |
| smallest_bone | anatomy | YES | 4/4 | 14s | 30,31,32,33,34 | `The smallest group of bones in the human body is the **carpa` -> `The smallest bone in the human body is generally considered ` |
