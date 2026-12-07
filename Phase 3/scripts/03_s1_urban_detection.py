"""
Phase 3 Step 3 - Can Sentinel-1 see urban waterlogging? (WP1b)

Plan 3.1 asks for two signals: the InSAR coherence drop and the double-bounce
increase. Coherence needs SLC pairs (several GB each) and an Earthdata
account for processing, which this project does not have, so only the
backscatter signals are tested here; coherence is listed as untested.

Rules (fixed before running)
  Scenes   every Sentinel-1 IW GRD scene (VV+VH) covering MG Road, 2015-2026,
           from Google Earth Engine COPERNICUS/S1_GRD (sigma0, dB, terrain
           corrected). Scenes of one relative orbit share their geometry.
  Places   the 90 precise urban places of Step 2 (300 m buffer), plus 300
           CONTROL spots: random ESA WorldCover 2021 built-up pixels within
           15 km of MG Road and at least 1 km from every reported place
           (seed 42).
  Signal   per scene and buffer, the linear-mean backscatter (back to dB) of
           built-up pixels (VV_b, VH_b) and of open pixels (VV_o, VH_o).
  Baseline per place and relative orbit, mean and sd over dry-season scenes
           (January-March, no waterlogging report within 3 days, >= 5 scenes).
           z = (value - mean) / sd.
  Event    a place-scene is a REPORTED case if the place has an urban
           waterlogging report whose date is within 1 day of the scene's
           local (IST) date. Primary lag window: -1..+1 days.
  Hit      double bounce: z(VV_b) >= 1.645; specular: z(VV_o) <= -1.645.
           Under no effect about 5 % of cases hit by chance.
  Tests    (1) same-scene: hit rate at reported places vs control spots on
               the very same scenes (removes rain/moisture affecting the
               whole scene);
           (2) same-place: hit rate at reported places on their event scenes
               vs the same places on June-November scenes with no report
               within 3 days.
           Difference with a 95 % bootstrap CI resampled by scene (2,000 draws).
  Works if the double-bounce difference in test (1) has a CI above 0 AND the
           reported hit rate is at least 2x the control rate. Otherwise radar
           is reported as not a usable urban label source and Step 6 relies on
           the Step 2 records alone.

Output
  data/processed/s1/scenes.csv, s1/values_<year>.csv  (cache)
  outputs/metrics/step3_s1_urban_detection.json
  outputs/maps/step3_s1_urban_detection.png
"""
import csv
import datetime as dt
import json
import math
import os
import sys

import ee
import numpy as np
import pandas as pd

from p3 import MAP_DIR, METRICS_DIR, PROC_DIR, RAW_DIR

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ee.Initialize(project="btp-flood")
S1 = os.path.join(PROC_DIR, "s1")
os.makedirs(S1, exist_ok=True)
MG = (76.2826, 9.9827)
BUF_M = 300
Z = 1.645
IST = dt.timedelta(hours=5, minutes=30)
RNG = np.random.default_rng(42)


def km(lat1, lon1, lat2, lon2):
    p = math.pi / 180
    a = (math.sin((lat2 - lat1) * p / 2) ** 2
         + math.cos(lat1 * p) * math.cos(lat2 * p) * math.sin((lon2 - lon1) * p / 2) ** 2)
    return 12742 * math.asin(math.sqrt(a))


# ---------------------------------------------------------------- inputs
def load_points():
    rows = [r for r in csv.DictReader(open(os.path.join(RAW_DIR, "waterlogging", "kochi_waterlogging_points.csv"),
                                           encoding="utf-8"))
            if r["type"] == "urban" and r["precision"] == "precise"]
    places = {}
    for r in rows:
        places.setdefault(r["place"], (float(r["lat"]), float(r["lon"])))
    reports = {}
    for r in rows:
        reports.setdefault(r["place"], set()).add(dt.date.fromisoformat(r["date"]))
    return places, reports


def control_spots(places, n=300):
    fn = os.path.join(S1, "controls.csv")
    if os.path.exists(fn):
        return {r["place"]: (float(r["lat"]), float(r["lon"])) for r in csv.DictReader(open(fn, encoding="utf-8"))}
    built = ee.ImageCollection("ESA/WorldCover/v200").first().eq(50).selfMask().rename("b")
    region = ee.Geometry.Point(MG).buffer(15000)
    fc = built.sample(region=region, scale=10, numPixels=20000, seed=42, geometries=True)
    pts = [f["geometry"]["coordinates"] for f in fc.getInfo()["features"]]
    RNG.shuffle(pts)
    out = {}
    for lon, lat in pts:
        if all(km(lat, lon, pl, po) >= 1.0 for pl, po in places.values()) and \
                all(km(lat, lon, cl, co) >= 0.6 for cl, co in out.values()):
            out[f"control_{len(out):03d}"] = (lat, lon)
        if len(out) == n:
            break
    with open(fn, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["place", "lat", "lon"])
        for k, (la, lo) in out.items():
            w.writerow([k, round(la, 6), round(lo, 6)])
    return out


# ---------------------------------------------------------------- scenes
def scene_list():
    fn = os.path.join(S1, "scenes.csv")
    if os.path.exists(fn):
        return pd.read_csv(fn)
    col = (ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(ee.Geometry.Point(MG).buffer(15000))
           .filter(ee.Filter.eq("instrumentMode", "IW"))
           .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
           .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH")))
    info = col.reduceColumns(ee.Reducer.toList(5), ["system:index", "system:time_start", "relativeOrbitNumber_start",
                                                    "orbitProperties_pass", "platform_number"]).getInfo()["list"]
    df = pd.DataFrame(info, columns=["id", "t", "orbit", "pass", "platform"])
    df["utc"] = pd.to_datetime(df["t"], unit="ms")
    df["ist_date"] = (df["utc"] + IST).dt.date.astype(str)
    df = df.sort_values("utc").reset_index(drop=True)
    df.to_csv(fn, index=False)
    return df


def scene_values(scenes, feats, year):
    fn = os.path.join(S1, f"values_{year}.csv")
    if os.path.exists(fn):
        return pd.read_csv(fn)
    built = ee.ImageCollection("ESA/WorldCover/v200").first().eq(50)
    fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([lo, la]).buffer(BUF_M), {"place": k})
                               for k, (la, lo) in feats.items()])
    out = []
    ids = scenes[scenes["utc"].astype(str).str[:4] == str(year)]["id"].tolist()
    for i in range(0, len(ids), 8):
        def one(sid):
            im = ee.Image(f"COPERNICUS/S1_GRD/{sid}")
            lin = ee.Image(10).pow(im.select(["VV", "VH"]).divide(10))
            b = lin.updateMask(built).rename(["VV_b", "VH_b"])
            o = lin.updateMask(built.Not()).rename(["VV_o", "VH_o"])
            r = b.addBands(o).reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=10, tileScale=4)
            return r.map(lambda f: f.set("id", sid).setGeometry(None))
        batch = ee.FeatureCollection([one(s) for s in ids[i:i + 8]]).flatten()
        for attempt in range(4):
            try:
                feats_ = batch.getInfo()["features"]
                break
            except Exception as e:  # EE time-outs: retry
                print("      retry", attempt, str(e)[:80])
        else:
            raise RuntimeError("EE failed")
        out += [f["properties"] for f in feats_]
        print(f"    {year}: {min(i + 8, len(ids))}/{len(ids)} scenes")
    df = pd.DataFrame(out)
    for c in ["VV_b", "VH_b", "VV_o", "VH_o"]:
        if c not in df:
            df[c] = np.nan
        df[c] = 10 * np.log10(df[c].astype(float))
    df.to_csv(fn, index=False)
    return df


# ---------------------------------------------------------------- analysis
def boot_diff(df, a_mask, b_mask, col, n=2000):
    """hit-rate difference (a - b), bootstrap by scene."""
    g = df.assign(a=a_mask, b=b_mask, h=df[col])
    per = g.groupby("id").apply(lambda x: pd.Series({"ah": x.loc[x.a, "h"].sum(), "an": x.a.sum(),
                                                     "bh": x.loc[x.b, "h"].sum(), "bn": x.b.sum()}),
                                include_groups=False)
    per = per[(per.an > 0) | (per.bn > 0)]
    arr = per.to_numpy(float)
    est = arr[:, 0].sum() / max(arr[:, 1].sum(), 1) - arr[:, 2].sum() / max(arr[:, 3].sum(), 1)
    bs = []
    for _ in range(n):
        s = arr[RNG.integers(0, len(arr), len(arr))]
        if s[:, 1].sum() and s[:, 3].sum():
            bs.append(s[:, 0].sum() / s[:, 1].sum() - s[:, 2].sum() / s[:, 3].sum())
    return {"rate_reported": round(arr[:, 0].sum() / max(arr[:, 1].sum(), 1), 4), "n_reported": int(arr[:, 1].sum()),
            "rate_control": round(arr[:, 2].sum() / max(arr[:, 3].sum(), 1), 4), "n_control": int(arr[:, 3].sum()),
            "diff": round(est, 4), "ci95": [round(float(np.percentile(bs, 2.5)), 4),
                                             round(float(np.percentile(bs, 97.5)), 4)], "n_scenes": len(arr)}


def main():
    places, reports = load_points()
    controls = control_spots(places)
    feats = {**places, **controls}
    print(f"{len(places)} reported places, {len(controls)} control spots")
    scenes = scene_list()
    print(f"{len(scenes)} S1 scenes over Kochi ({scenes['utc'].min()} .. {scenes['utc'].max()})")
    years = sorted({int(str(u)[:4]) for u in scenes["utc"]})
    vals = pd.concat([scene_values(scenes, feats, y) for y in years], ignore_index=True)
    vals = vals.merge(scenes[["id", "orbit", "pass", "platform", "ist_date"]], on="id")
    vals["date"] = pd.to_datetime(vals["ist_date"]).dt.date
    vals["month"] = pd.to_datetime(vals["ist_date"]).dt.month

    # lag to the nearest report at that place (reported places only)
    def lag(r):
        ds = reports.get(r["place"])
        if not ds:
            return np.nan
        return min(((r["date"] - d).days for d in ds), key=abs)
    vals["lag"] = vals.apply(lag, axis=1)
    all_report_days = sorted({d for s in reports.values() for d in s})
    rep_arr = np.array([d.toordinal() for d in all_report_days])
    vals["near_any_report"] = vals["date"].map(lambda d: int(np.min(np.abs(rep_arr - d.toordinal()))) <= 3)

    # dry-season baseline per place x orbit
    dry = vals[vals.month.isin([1, 2, 3]) & ~vals.near_any_report]
    for c in ["VV_b", "VH_b", "VV_o", "VH_o"]:
        st = dry.groupby(["place", "orbit"])[c].agg(["mean", "std", "count"]).reset_index()
        st = st[st["count"] >= 5]
        vals = vals.merge(st.rename(columns={"mean": c + "_m", "std": c + "_s", "count": c + "_n"}),
                          on=["place", "orbit"], how="left")
        vals["z_" + c] = (vals[c] - vals[c + "_m"]) / vals[c + "_s"]
    vals = vals.dropna(subset=["z_VV_b"])
    vals["hit_db"] = vals["z_VV_b"] >= Z
    vals["hit_db_vh"] = vals["z_VH_b"] >= Z
    vals["hit_spec"] = vals["z_VV_o"] <= -Z
    vals["is_ctrl"] = vals["place"].str.startswith("control_")
    rep = ~vals.is_ctrl & vals["lag"].abs().le(1)
    event_scenes = set(vals.loc[rep, "id"])
    same_scene_ctrl = vals.is_ctrl & vals["id"].isin(event_scenes)
    wet_noreport = (~vals.is_ctrl & vals.month.between(6, 11) & ~vals["lag"].abs().le(3)
                    & vals["place"].isin(set(vals.loc[rep, "place"])))

    res = {"step": 3, "rules": {"buffer_m": BUF_M, "z_hit": Z, "lag_days": 1, "baseline": "Jan-Mar same orbit, >=5"},
           "scenes_total": int(len(scenes)), "scenes_used": int(vals["id"].nunique()),
           "event_scenes": len(event_scenes),
           "reported_place_scenes": int(rep.sum()),
           "reported_places_seen": int(vals.loc[rep, "place"].nunique()),
           "report_days_with_scene": int(vals.loc[rep].groupby(["place", "ist_date"]).ngroups),
           "coherence": "not tested: needs SLC pairs and an Earthdata/HyP3 account"}
    print(json.dumps({k: v for k, v in res.items() if k != "rules"}, indent=1))
    tests = {}
    for name, col in [("double_bounce_VV", "hit_db"), ("double_bounce_VH", "hit_db_vh"), ("specular_VV_open", "hit_spec")]:
        tests[name] = {"same_scene_vs_controls": boot_diff(vals, rep, same_scene_ctrl, col),
                       "same_place_vs_wet_no_report": boot_diff(vals, rep, wet_noreport, col)}
    # mean z, as a continuous check
    tests["mean_z"] = {c: {"reported": round(float(vals.loc[rep, c].mean()), 3),
                           "controls_same_scene": round(float(vals.loc[same_scene_ctrl, c].mean()), 3),
                           "same_place_wet_no_report": round(float(vals.loc[wet_noreport, c].mean()), 3)}
                       for c in ["z_VV_b", "z_VH_b", "z_VV_o"]}
    # by lag
    tests["by_lag"] = {int(l): {"n": int(g.shape[0]), "hit_db": round(float(g["hit_db"].mean()), 3),
                                "hit_spec": round(float(g["hit_spec"].mean()), 3)}
                       for l, g in vals[~vals.is_ctrl & vals["lag"].abs().le(1)].groupby("lag")}
    # exploratory (added after the main test): within each event scene, the percentile of each
    # reported place's dB change (vs its own dry mean) among the same scene's controls; 0.5 = no signal
    per = []
    for sid, g in vals[vals["id"].isin(event_scenes)].groupby("id"):
        d = g["VV_b"] - g["VV_b_m"]
        c = d[g.is_ctrl].dropna().to_numpy()
        r = d[rep.loc[g.index]].dropna().to_numpy()
        if len(c) and len(r):
            per.append(np.mean([(c < x).mean() for x in r]))
    per = np.array(per)
    bs = [per[RNG.integers(0, len(per), len(per))].mean() for _ in range(2000)]
    tests["exploratory_rank_VV_b"] = {"mean_percentile": round(float(per.mean()), 3),
                                      "ci95": [round(float(np.percentile(bs, 2.5)), 3),
                                               round(float(np.percentile(bs, 97.5)), 3)], "n_scenes": len(per)}
    res["tests"] = tests
    t = tests["double_bounce_VV"]["same_scene_vs_controls"]
    works = t["ci95"][0] > 0 and t["rate_reported"] >= 2 * max(t["rate_control"], 1e-9)
    res["verdict"] = ("WORKS: double-bounce rise at reported places is clearly above same-scene controls"
                      if works else "DOES NOT WORK as a label source: no clear double-bounce rise at reported places")
    print(json.dumps(tests, indent=1))
    print(res["verdict"])

    rep_cases = vals.loc[rep, ["place", "ist_date", "lag", "id", "orbit", "pass", "z_VV_b", "z_VH_b", "z_VV_o",
                               "hit_db", "hit_spec"]].sort_values(["ist_date", "place"])
    rep_cases.to_csv(os.path.join(S1, "reported_cases.csv"), index=False)
    with open(os.path.join(METRICS_DIR, "step3_s1_urban_detection.json"), "w") as f:
        json.dump(res, f, indent=1, default=str)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    groups = [("reported place,\nflood-day scene", rep, "#dc2626"),
              ("control spots,\nsame scenes", same_scene_ctrl, "#64748b"),
              ("same places, wet\nscenes, no report", wet_noreport, "#2563eb")]
    for ax, c, ttl in zip(axs, ["z_VV_b", "z_VH_b", "z_VV_o"],
                          ["VV, built-up pixels (double bounce: up)", "VH, built-up pixels",
                           "VV, open pixels (specular water: down)"]):
        bins = np.linspace(-5, 5, 41)
        for lbl, m, col in groups:
            ax.hist(vals.loc[m, c].clip(-5, 5), bins=bins, density=True, histtype="step", lw=1.8, color=col,
                    label=f"{lbl} (n={int(m.sum())})")
        ax.axvline(Z if "o" not in c[-1] else -Z, color="0.3", ls="--", lw=0.8)
        ax.set_title(ttl, fontsize=10)
        ax.set_xlabel("z-score vs same place, same orbit, dry season")
        ax.grid(alpha=0.3)
    axs[0].legend(fontsize=7.5, loc="upper left")
    fig.suptitle(f"Sentinel-1 at reported waterlogging places: {res['reported_place_scenes']} place-scenes on "
                 f"{res['event_scenes']} scenes. {res['verdict'].split(':')[0]}", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(MAP_DIR, "step3_s1_urban_detection.png"), dpi=140)


if __name__ == "__main__":
    main()
