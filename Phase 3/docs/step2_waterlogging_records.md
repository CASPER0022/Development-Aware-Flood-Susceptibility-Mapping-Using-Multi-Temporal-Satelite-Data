# Step 2: Systematic waterlogging records for Kochi (WP1a)

## Why
Phase 2 could not show the development effect in observed data, because satellite and NDEM maps only record the big river floods. Development matters most for **city waterlogging after short heavy rain**, and the only public record of that is the news. Phase 2 had 15 hand-picked spots. Step 2 builds a **systematic, repeatable** record from public sources only (guide decision D2, 2 Dec 2026).

## How (four scripts, all rules fixed before running)

| Script | What it does |
|---|---|
| `02a_discover_news.py` | Finds candidate articles. (1) **Times of India city sitemaps**: every article TOI published in its city sections, month by month, 2015–2026, filtered to `/city/kochi/` links with a rain or flood word in the headline. This is a complete scan of one outlet, not a search-engine sample. (2) **New Indian Express daily sitemaps** for every day of each month that had a TOI waterlogging headline. (3) **44 seed links** from web search (Onmanorama, The News Minute, Kerala Kaumudi, Deccan Chronicle, …). |
| `02b_gazetteer.py` | Place-name list from **OpenStreetMap**: 1,886 names (place nodes, stations, bus stations, junctions, major roads), 85 press spellings ("Edapally", "Kalur", "Ernakulam South"), and 23 landmarks fixed by hand. Each name has a location accuracy (point 150 m, neighbourhood 500 m, road = half its length). |
| `02c_extract_reports.py` | Downloads each article (cached), reads the publication date and text, and keeps **sentences that say water was standing** ("inundated", "knee-deep", "water entered") at a named place. Planning words (prevent, project, crore, will, …) are flagged. Date = publication date, or the day before / the named weekday when the sentence says so (at most 3 days back). |
| `02d_build_table.py` | **Hand review of every sentence**, then the final table. |

**Hand review.** All **896** extracted sentences were read and labelled in `data/raw/waterlogging/review_labels.csv`:
- `keep` = 1 only if the text says water stood at that place on that day;
- `only_places` keeps just the right places from a sentence;
- `date_override` fixes reports like "on October 21";
- `type` is urban / riverine / coastal;
- `negative_places` records places the text says stayed dry.

Rejected: plans, court orders, warnings, relief camps, traffic without water, chronic complaints ("floods every year"), other districts, and the CUSAT rain gauge being named as a source. **354** sentences were kept.

**Quality rules (plan 2.3).**
- Within 20 km of MG Road.
- One row per place per day, with sources merged.
- **Precise** (≤ 500 m) vs **coarse** (long roads, large localities): coarse rows are kept but flagged.
- Riverine (Periyar, dam releases) and coastal (high tide, sea) rows are kept apart from urban waterlogging.
- A rain event is a run of report days with gaps ≤ 3 days.

## Result

| | Target (plan) | Got |
|---|---|---|
| Articles read (Kochi-related) | – | **2,644** (TOI 1,852, NIE 757, other outlets 35) |
| Dated urban waterlogging place-days, precise | ≥ 150 | **455** (plus 89 coarse) |
| Rain events with ≥ 5 precise points | ≥ 6 | **27** (2016–2026; 50 events in total) |
| Different places | – | **90** |
| Riverine / coastal place-days (kept apart) | – | 46 |
| "Stayed dry" reports (true negatives) | collect if any | **13** place-days |

![waterlogging points](../outputs/maps/step2_waterlogging_points.png)

- **Most-reported places:** KSRTC bus stand (31 days), Ernakulam South station (30), Kaloor (29), Edappally (28), Panampilly Nagar (26), Kalamassery (21), Kadavanthra (17), Palarivattom (13), Vyttila (12).
- **Biggest events:**
  - 2024 pre-monsoon and cloudburst spell, 20–30 May (61 points);
  - Oct–Nov 2019 spell including the 21 Oct by-election day (47);
  - 15–17 Jul 2018 (28);
  - May 2022 (28);
  - 29 Sep 2023 (25).
- 13 % of place-days are confirmed by more than one outlet.

Files:
- `data/raw/waterlogging/kochi_waterlogging_points.csv`: `date, place, lat, lon, geocode_source, location_accuracy_m, precision, type, rain_event, n_sources, outlets, source_url, notes`.
- `kochi_waterlogging_negatives.csv`.
- `outputs/metrics/step2_waterlogging_table.json`.

## Limitations (to carry into Steps 5–7)
1. **Reporting bias.** News covers the city centre, so central places are reported again and again while the suburbs are under-reported (34 places have a single report). A place with no report is **not** a dry place. Step 6 must compare reported places with similar places (matched controls, or a reporting-exposure covariate such as distance to MG Road or road density), not with all land.
2. **"Event" = rain spell.** With the 3-day gap rule, long wet spells chain together (17 Oct – 1 Nov 2019; 20–30 May 2024). For analysis by day, use the `date` column.
3. **Location accuracy.** Precise means a neighbourhood or junction point (≤ 500 m), not the exact flooded street. Use radii of about 300–500 m in Step 6, as in Phase 2 Step 10b.
4. **Dates.** About ±1 day: a report published the next morning is dated to publication unless the text says "yesterday" or names the day.
5. **Mainly two outlets.** TOI and NIE give 90 % of the rows. Malayalam outlets (Mathrubhumi, Manorama) are not included; that is a possible extension.
6. **Negatives are few** (13). They are useful as a check, but not enough to train on.

## Reproduce
```
python 02a_discover_news.py      # ~1 h, network
python 02b_gazetteer.py          # OSM (cached after first run)
python 02c_extract_reports.py    # ~45 min first time, pages cached
python 02d_build_table.py sheet  # lists sentences still without a label (0 now)
python 02d_build_table.py build
```
