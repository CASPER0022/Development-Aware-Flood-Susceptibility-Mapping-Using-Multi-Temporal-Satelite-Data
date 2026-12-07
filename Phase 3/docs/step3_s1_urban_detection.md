# Step 3: Can Sentinel-1 see urban waterlogging? (WP1b)

## Why
Phase 2's radar flood labels had only 0.1 % urban cells: radar misses water between buildings. The literature suggests two signals that might still work in towns:
- **Double bounce:** standing water plus a wall make a strong corner reflector, so built-up pixels get *brighter* [Q7].
- **Coherence drop:** the InSAR coherence of built-up pixels falls when they flood [Q8].

Step 3 tests whether either can serve as a second source of urban flood labels, checked against the Step 2 news records.

## What was tested
**Coherence was not tested.** It needs SLC image pairs (several GB each) and an Earthdata/HyP3 account for processing, which the project does not have. The backscatter signals were tested in full (`scripts/03_s1_urban_detection.py`). All rules below were written in the script header before running.

| Item | Rule |
|---|---|
| Scenes | All **343** Sentinel-1 IW GRD scenes over Kochi, 2015–2026 (Google Earth Engine [P22, P24]). 338 are from one descending orbit (165), which passes at about **06:10 IST**. |
| Places | **90** precise urban places from Step 2 (300 m buffer), plus **300 control spots**: random built-up pixels (ESA WorldCover 2021 [Q9]) within 15 km of MG Road and ≥ 1 km from every reported place. |
| Signal | Per scene and buffer: mean VV and VH of built-up pixels, and mean VV of open pixels. |
| Baseline | Per place and orbit: mean and sd over dry-season scenes (Jan–Mar, no report within 3 days). z = (value − mean) / sd. |
| Reported case | The place has a waterlogging report within **±1 day** of the scene. |
| Hit | Double bounce: z(VV built-up) ≥ 1.645. Specular: z(VV open) ≤ −1.645. |
| Main test | Hit rate at reported places **vs control spots on the same scenes** (rain affects the whole scene, so this removes it). 95 % CI by bootstrap over scenes. |
| "Works" if | The CI of the difference is above 0 **and** the reported rate is ≥ 2× the control rate. |

## Result: radar does not detect the reported waterlogging

**26 scenes** fell within a day of a report, giving **160 place-scenes at 64 places**.

| Signal | Reported places | Controls, same scenes | Difference (95 % CI) |
|---|---|---|---|
| Double bounce, VV | 68 % | 65 % | **+3 pp (−8 to +13)** |
| Double bounce, VH | 45 % | 54 % | −9 pp (−17 to 0) |
| Specular darkening, open pixels | 0 % | 0.05 % | 0 |
| Exploratory: rank of reported places among the same scene's controls (0.5 = no signal) | **0.46 (0.37–0.55)** | | |

**Verdict: DOES NOT WORK as a label source.** On the day of a report, the reported places are no brighter than random built-up spots elsewhere in the city. The plan's rule therefore applies: Step 6 relies on the Step 2 records alone.

![S1 test](../outputs/maps/step3_s1_urban_detection.png)

**Why the second comparison looks positive but is not evidence.** Reported places on flood days are brighter than the *same places on wet days without a report* (68 % vs 45 %, CI +8 to +34 pp). But controls on the flood-day scenes are just as bright (65 %). The whole city brightens on heavy-rain days (built-up VV about **+1.6 dB** above the dry season): wet walls and roofs, wet ground, and rain in the air. The radar sees "a rainy day", not "water in this street".

## Why it fails (for the report)
1. **Timing.** Almost every pass is at 06:10 IST, but Kochi waterlogging mostly follows afternoon or evening downpours and drains within hours. By the next morning the water is often gone. Results by lag (−1, 0, +1 day: 66 %, 72 %, 61 % hits) show no peak.
2. **Revisit.** There is one pass every 12 days (6 days while two satellites flew). Only 39 of 112 report days had any scene within ±1 day.
3. **Resolution and geometry.** Pixels are 10 m, and flooded lanes are 3–8 m wide between tall buildings. Double bounce needs streets roughly parallel to the orbit track, so most streets cannot show it.
4. **Wet-season brightening** across the whole scene hides any local signal. Specular darkening never appears (0 of 160): open pixels near the places get *brighter*, not darker.

This agrees with Phase 2 (0.1 % urban radar labels) and with the literature: double bounce works for long river floods in favourable geometry [Q7], not for short urban waterlogging seen once at dawn.

## What carries forward
- The **news records (Step 2) are the only urban label source** for Steps 5–7.
- Phase 3 does not pursue radar further. Coherence [Q8] remains an untested option if someone gets HyP3 access later; the timing problem (point 1) would still limit it.
- Files:
  - `outputs/metrics/step3_s1_urban_detection.json`
  - `data/processed/s1/reported_cases.csv` (per case z-scores; not in git)

## Reproduce
```
python 03_s1_urban_detection.py   # ~40 min first run (Earth Engine), seconds after (cached)
```
