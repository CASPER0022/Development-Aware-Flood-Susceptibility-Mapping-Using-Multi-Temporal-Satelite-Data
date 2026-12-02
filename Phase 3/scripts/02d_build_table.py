"""
Phase 3 Step 2d - Hand review + the final waterlogging table.

Two modes
  python 02d_build_table.py sheet   -> data/processed/news/review_sheet.csv:
        one row per extracted sentence (sid, date, places, sentence) still
        without a label. Every sentence is read by hand and labelled in
        data/raw/waterlogging/review_labels.csv:
            sid, keep (1/0), type (urban / riverine / coastal), note
        keep = 1 only if the sentence says water stood at that place on that
        day. Plans, warnings, relief camps, traffic without water, past
        events mentioned in passing ("like in 2018") are 0.
        A sentence may keep only some of its places: list them in
        `only_places` (semicolon-separated); empty = all places.
        `date_override` fixes the day when the text dates it ("on October 21").
        `negative_places` records places the text says stayed dry
        ("Edappally Junction was free of waterlogging") -> negatives table.
  python 02d_build_table.py build   -> the table below.

Quality rules (plan 2.3, fixed before analysis)
  - dated, and a place that can be located; precision class
        precise <= 500 m (station, junction, neighbourhood point)
        coarse  >  500 m (long roads, large localities): kept, flagged,
                excluded from the default analysis set
  - one row per place per day (sources merged, n_sources counted)
  - riverine / coastal flooding kept separately from urban waterlogging
  - study area: within 20 km of MG Road (Kochi urban agglomeration)
  - rain events: observation days separated by more than 3 days start a
    new event; an event id is its first day

Outputs
  data/raw/waterlogging/kochi_waterlogging_points.csv (committed)
  data/raw/waterlogging/kochi_waterlogging_negatives.csv (reported dry; committed)
  outputs/metrics/step2_waterlogging_table.json
  outputs/maps/step2_waterlogging_points.png
"""
import csv
import datetime as dt
import hashlib
import json
import math
import os
import sys
from collections import defaultdict

from p3 import C, MAP_DIR, METRICS_DIR, PROC_DIR, RAW_DIR

NEWS = os.path.join(PROC_DIR, "news")
LABELS = os.path.join(RAW_DIR, "waterlogging", "review_labels.csv")
TABLE = os.path.join(RAW_DIR, "waterlogging", "kochi_waterlogging_points.csv")
MG = (9.9827, 76.2826)
MAX_KM = 20
PRECISE_M = 500
EVENT_GAP_D = 3


def sid(url, sentence):
    return hashlib.md5((url + "|" + sentence).encode("utf-8")).hexdigest()[:10]


def km(la, lo):
    return math.hypot((la - MG[0]) * 110.6, (lo - MG[1]) * 109.6)


def mentions():
    rows = list(csv.DictReader(open(os.path.join(NEWS, "mentions.csv"), encoding="utf-8")))
    for r in rows:
        r["sid"] = sid(r["url"], r["sentence"])
        r["lat"], r["lon"], r["accuracy_m"] = float(r["lat"]), float(r["lon"]), int(float(r["accuracy_m"]))
        r["km_mg"] = km(r["lat"], r["lon"])
    return [r for r in rows if r["km_mg"] <= MAX_KM]


def labels():
    if not os.path.exists(LABELS):
        return {}
    return {r["sid"]: r for r in csv.DictReader(open(LABELS, encoding="utf-8"))}


def sheet():
    lab = labels()
    by = defaultdict(list)
    for r in mentions():
        by[r["sid"]].append(r)
    out = []
    for s, rs in by.items():
        if s in lab:
            continue
        r0 = rs[0]
        out.append({"sid": s, "obs_date": r0["obs_date"], "date_rule": r0["date_rule"], "outlet": r0["outlet"],
                    "places": "; ".join(sorted({r["place"] for r in rs})), "planning_word": r0["planning_word"],
                    "riverine_word": r0["riverine"], "sentence": r0["sentence"], "url": r0["url"]})
    out.sort(key=lambda r: (r["obs_date"], r["sid"]))
    fn = os.path.join(NEWS, "review_sheet.csv")
    with open(fn, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]) if out else ["sid"])
        w.writeheader()
        w.writerows(out)
    print(f"{len(out)} sentences to review ({len(lab)} already labelled) -> {fn}")


def build():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lab = labels()
    ms = mentions()
    unl = {m["sid"] for m in ms if m["sid"] not in lab}
    kept, negs = [], {}
    for m in ms:
        L = lab.get(m["sid"])
        if not L:
            continue
        if L.get("date_override"):
            m["obs_date"], m["date_rule"] = L["date_override"], "hand review"
        neg = {p.strip() for p in (L.get("negative_places") or "").split(";") if p.strip()}
        if m["place"] in neg:
            negs[(m["place"], m["obs_date"])] = {"date": m["obs_date"], "place": m["place"], "lat": round(m["lat"], 5),
                                                 "lon": round(m["lon"], 5), "location_accuracy_m": m["accuracy_m"],
                                                 "source_url": m["url"], "sentence": m["sentence"][:300]}
        if L["keep"] != "1":
            continue
        only = {p.strip() for p in (L.get("only_places") or "").split(";") if p.strip()}
        if only and m["place"] not in only:
            continue
        m["type"] = L.get("type") or ("riverine" if m["riverine"] == "True" else "urban")
        kept.append(m)
    with open(TABLE.replace("points.csv", "negatives.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["date", "place", "lat", "lon", "location_accuracy_m", "source_url", "sentence"])
        w.writeheader()
        w.writerows(sorted(negs.values(), key=lambda r: (r["date"], r["place"])))

    # one row per place per day
    pd_rows = {}
    for m in kept:
        k = (m["place"], m["obs_date"])
        r = pd_rows.setdefault(k, {"date": m["obs_date"], "place": m["place"], "lat": round(m["lat"], 5),
                                   "lon": round(m["lon"], 5), "geocode_source": m["kind"],
                                   "location_accuracy_m": m["accuracy_m"], "type": m["type"], "urls": set(),
                                   "outlets": set(), "date_rules": set()})
        r["urls"].add(m["url"]); r["outlets"].add(m["outlet"]); r["date_rules"].add(m["date_rule"])
        if m["type"] != "urban":
            r["type"] = m["type"]

    # rain events from the observation days
    days = sorted({dt.date.fromisoformat(r["date"]) for r in pd_rows.values()})
    ev_of, cur = {}, None
    for i, d in enumerate(days):
        if i == 0 or (d - days[i - 1]).days > EVENT_GAP_D:
            cur = d.isoformat()
        ev_of[d.isoformat()] = cur

    gz = {r["name"]: r for r in csv.DictReader(open(os.path.join(RAW_DIR, "waterlogging", "kochi_gazetteer.csv"),
                                                    encoding="utf-8"))}
    table = []
    for r in sorted(pd_rows.values(), key=lambda r: (r["date"], r["place"])):
        table.append({"date": r["date"], "place": r["place"], "lat": r["lat"], "lon": r["lon"],
                      "geocode_source": f"{r['geocode_source']}: {gz[r['place']]['source']}",
                      "location_accuracy_m": r["location_accuracy_m"],
                      "precision": "precise" if r["location_accuracy_m"] <= PRECISE_M else "coarse",
                      "type": r["type"], "rain_event": ev_of[r["date"]], "n_sources": len(r["urls"]),
                      "outlets": "; ".join(sorted(r["outlets"])), "source_url": " ; ".join(sorted(r["urls"])),
                      "notes": "date from " + "/".join(sorted(r["date_rules"]))})
    with open(TABLE, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)

    urban = [t for t in table if t["type"] == "urban"]
    precise = [t for t in urban if t["precision"] == "precise"]
    ev_n = defaultdict(int)
    for t in precise:
        ev_n[t["rain_event"]] += 1
    big = {e: n for e, n in ev_n.items() if n >= 5}
    res = {"step": 2, "generated": dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
           "rules": {"max_km_from_mg_road": MAX_KM, "precise_m": PRECISE_M, "event_gap_days": EVENT_GAP_D},
           "sentences_extracted": len({m["sid"] for m in ms}), "sentences_labelled": len(lab),
           "sentences_unlabelled": len(unl), "sentences_kept": len({m["sid"] for m in kept}),
           "rows_place_day": len(table), "rows_urban": len(urban), "rows_urban_precise": len(precise),
           "rows_riverine_or_coastal": len(table) - len(urban), "negative_place_days": len(negs),
           "unique_places_urban_precise": len({t["place"] for t in precise}),
           "rain_events_any": len(set(ev_of.values())), "rain_events_with_5plus_precise_urban": len(big),
           "events_5plus": dict(sorted(big.items())),
           "rows_by_year": {y: sum(t["date"][:4] == y for t in precise) for y in sorted({t["date"][:4] for t in table})},
           "multi_source_share": round(sum(t["n_sources"] > 1 for t in precise) / max(len(precise), 1), 3),
           "target": {"points": 150, "events": 6}}
    C.save_json(res, os.path.join(METRICS_DIR, "step2_waterlogging_table.json"))
    print(json.dumps({k: v for k, v in res.items() if k not in ("generated",)}, indent=1))

    # figure: (a) places sized by number of reported days, (b) points per rain event
    by_place = defaultdict(lambda: {"n": 0, "ev": set()})
    for t in precise:
        b = by_place[(t["place"], t["lat"], t["lon"])]
        b["n"] += 1
        b["ev"].add(t["rain_event"])
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(14, 7.5), gridspec_kw={"width_ratios": [1.05, 1]})
    for t in table:
        if t["type"] != "urban":
            ax.scatter(t["lon"], t["lat"], marker="x", c="#9a3412", s=28, zorder=2)
    coarse = [t for t in urban if t["precision"] == "coarse"]
    ax.scatter([t["lon"] for t in coarse], [t["lat"] for t in coarse], facecolors="none", edgecolors="0.55", s=30,
               zorder=2)
    pl = sorted(by_place.items(), key=lambda kv: -kv[1]["n"])
    sc = ax.scatter([k[2] for k, _ in pl], [k[1] for k, _ in pl], s=[18 + 9 * v["n"] for _, v in pl],
                    c=[len(v["ev"]) for _, v in pl], cmap="viridis", edgecolors="k", linewidths=0.4, zorder=3)
    for (nm, la, lo), v in pl[:10]:
        ax.annotate(nm.replace(" railway station", " stn").replace(" bus stand Ernakulam", ""), (lo, la),
                    xytext=(6, 4), textcoords="offset points", fontsize=7.5, zorder=4)
    cb = fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.02)
    cb.set_label("number of different rain events")
    ax.scatter([], [], s=18 + 9 * 5, c="0.6", edgecolors="k", label="urban place (size = reported days)")
    ax.scatter([], [], facecolors="none", edgecolors="0.55", label="urban, coarse location (> 500 m)")
    ax.scatter([], [], marker="x", c="#9a3412", label="riverine / coastal")
    ax.set_xlim(76.20, 76.43); ax.set_ylim(9.88, 10.17)
    ax.set_aspect(1 / math.cos(math.radians(10)))
    ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
    ax.legend(fontsize=8, loc="lower right", framealpha=0.95)
    ax.set_title(f"(a) {len(by_place)} places, {len(precise)} precise urban place-days", fontsize=11)
    ax.grid(alpha=0.3)
    evn = sorted(ev_n.items())
    cols = ["#2563eb" if n >= 5 else "#cbd5e1" for _, n in evn]
    bx.barh(range(len(evn)), [n for _, n in evn], color=cols)
    bx.set_yticks(range(len(evn)))
    bx.set_yticklabels([e for e, _ in evn], fontsize=6)
    bx.invert_yaxis()
    bx.axvline(5, color="0.3", ls="--", lw=0.8)
    bx.set_xlabel("precise urban place-days in the event")
    bx.set_title(f"(b) {len(evn)} rain events; {len(big)} with >= 5 points (blue)", fontsize=11)
    bx.grid(axis="x", alpha=0.3)
    fig.suptitle(f"Reported waterlogging in Kochi from public news, {min(days).year}-{max(days).year}", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(MAP_DIR, "step2_waterlogging_points.png"), dpi=140)
    print("map ->", os.path.join(MAP_DIR, "step2_waterlogging_points.png"))


if __name__ == "__main__":
    {"sheet": sheet, "build": build}[sys.argv[1] if len(sys.argv) > 1 else "sheet"]()
