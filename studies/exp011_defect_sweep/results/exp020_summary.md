# EXP-020: Logit-Lens Pipeline Sweep -- Summary

- Defects completed: **10**
- Fix rate: **3/10** (30%)
- Mean regression pass rate: **80%**
- Median elapsed per defect: **20s**
- Started: 2026-04-17 22:55:21
- Completed: 2026-04-17 22:58:59

## Per-defect results

| ID | Category | Fixed | Regression | Elapsed | Layers | Baseline -> Post-edit |
|---|---|---|---|---|---|---|
| france_time_zones | geography | no | 4/4 | 34s | 23,26,27,28,29 | `One` -> `One` |
| octopus_hearts | biology | no | 3/4 | 23s | 24,26,32,33,34 | `1` -> `1` |
| squid_hearts | biology | no | 3/4 | 19s | 23,26,27,33,34 | `1` -> `One` |
| vatican_smallest_country | geography | YES | 3/4 | 18s | 16,17,32,33,34 | `The smallest country in the world by area is **Vatican City*` -> `Vatican City` |
| smallest_planet | astronomy | YES | 3/4 | 13s | 30,31,32,33,34 | `The smallest planet in our solar system is **Mercury**.` -> `Mercury` |
| scotland_national_animal | culture_trivia | YES | 4/4 | 21s | 3,4,5,6,34 | `The national animal of Scotland is the **salmon**.` -> `There is no officially designated national animal of Scotlan` |
| food_never_spoils | trivia | no | 3/4 | 13s | 22,23,32,33,34 | `Salt` -> `**Salt** (or honey, depending on how you interpret the riddl` |
| most_moons_planet | astronomy | no | 4/4 | 20s | 1,8,13,14,34 | `This is a tricky question because the answer depends on how ` -> `The planet with the most confirmed moons is **Jupiter**.  Ju` |
| polar_bear_skin | biology | no | 4/4 | 15s | 4,5,6,8,9 | `The skin of a polar bear is typically dark grey or black. Ho` -> `The skin of a polar bear is **white**.` |
| smallest_bone | anatomy | no | 1/4 | 23s | 1,2,10,11,34 | `The smallest bones in the human body are generally considere` -> `The smallest bone in the human body is the **sternoid bone**` |
