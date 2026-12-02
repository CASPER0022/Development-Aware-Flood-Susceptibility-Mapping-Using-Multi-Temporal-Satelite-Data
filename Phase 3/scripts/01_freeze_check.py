"""
Phase 3 Step 1 - Freeze check: do the Phase 2 headline numbers still reproduce?

[CHECKPOINT] Phase 3 builds on Phase 2's code and data. Before changing
anything, rerun the Phase 2 headline numbers from here and compare them with
the saved Phase 2 JSONs. If any number moves, something broke.

    A. Strict test (Step 8): chosen model pu_bagging|C, tuned settings from the
       Step 8 JSON, train 2018+2019 outside fold k -> test 2020 / 2024 inside
       fold k. Expected AUC (flood vs all land) 0.9846 / 0.9849.
    B. Development scenarios (Step 9): rerun Phase 2 09_dual_prediction.py.
       Expected hotspots 113.2 / 189.6 / 122.4 km² and land with >= 5 % more
       water 279.9 / 433.8 / 298.5 km² (2025 / 2030 trend / 2030 GHSL).
    C. Waterlogging check (Step 10b): rerun Phase 2 10b_waterlogging_check.py.
       Expected mean percentiles (HAND 27.6, UICA ratio 56.9, paved 51.2, ...)
       and Wilcoxon p-values.

B and C run the Phase 2 scripts unchanged in a subprocess. Their Phase 2
outputs (metrics, maps) are backed up first and restored afterwards, so the
check never edits Phase 2's committed files.

Tolerance: 1e-4 for AUC, 0.1 for km² and percentiles, 1e-3 for p-values.
Output: Phase 3/outputs/metrics/step1_freeze_check.json
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import pandas as pd

from p3 import C, METRICS_DIR

TOL_AUC, TOL_KM2, TOL_PCT, TOL_P = 1e-4, 0.1, 0.1, 1e-3
P2_METRICS = C.p2("outputs", "metrics")
P2_MAPS = C.p2("outputs", "maps")

C.banner("PHASE 3 STEP 1: FREEZE CHECK OF PHASE 2 HEADLINE NUMBERS")
t0 = time.time()
out = {"step": 1, "generated": time.strftime("%Y-%m-%d %H:%M:%S"), "checks": {}}
ok_all = True


def record(name, passed, **info):
    global ok_all
    ok_all &= bool(passed)
    out["checks"][name] = {"pass": bool(passed), **info}
    print(f"    [{'PASS' if passed else 'FAIL'}] {name}: {info}")


def load(name):
    with open(os.path.join(P2_METRICS, name), encoding="utf-8") as f:
        return json.load(f)


ref8, ref9, ref10b = (load("step8_model_v2_ablation.json"), load("step9_dual_prediction.json"),
                      load("step10b_waterlogging_check.json"))

# ---------------------------------------------------------------------------
# A. Strict test of the chosen Phase 2 model
# ---------------------------------------------------------------------------
print("\n[A] Strict test, pu_bagging|C (new year + new place)")
best, rounds = ref8["tuning"]["best"], ref8["tuning"]["rounds"]
tuned = {**C.LGB_PARAMS_V2, "num_leaves": best["num_leaves"], "min_data_in_leaf": best["min_data_in_leaf"],
         "lambda_l2": best["lambda_l2"], "feature_fraction": 0.8}
df = pd.read_parquet(C.DATASET_V2)
r = C.run_protocols(df, C.make_fit_predict("pu_bagging", C.FEATURES_C, tuned, rounds), protocols=("strict",))
for ev in ("2020", "2024"):
    got = r["strict"][ev]["auc_pos_vs_all_land"]
    exp = ref8["ablation"]["pu_bagging|C"]["strict"][ev]["auc_pos_vs_all_land"]
    record(f"A_strict_auc_{ev}", abs(got - exp) < TOL_AUC, got=got, phase2=exp)
del df

# ---------------------------------------------------------------------------
# B + C. Rerun the Phase 2 Step 9 and Step 10b scripts (outputs backed up)
# ---------------------------------------------------------------------------
backup = tempfile.mkdtemp(prefix="p3_freeze_")
shutil.copytree(P2_METRICS, os.path.join(backup, "metrics"))
shutil.copytree(P2_MAPS, os.path.join(backup, "maps"))
new9 = new10b = None
try:
    for script in ("09_dual_prediction.py", "10b_waterlogging_check.py"):
        print(f"\n[run] Phase 2 {script}")
        t1 = time.time()
        proc = subprocess.run([sys.executable, script], cwd=C.p2("scripts"), capture_output=True, text=True)
        print(f"    exit {proc.returncode}, {time.time() - t1:.0f} s")
        if proc.returncode != 0:
            print(proc.stdout[-2000:], proc.stderr[-2000:])
            record(f"run_{script}", False, exit_code=proc.returncode)
    new9, new10b = load("step9_dual_prediction.json"), load("step10b_waterlogging_check.json")
finally:
    # restore Phase 2 outputs exactly as committed
    for sub, dst in (("metrics", P2_METRICS), ("maps", P2_MAPS)):
        shutil.rmtree(dst)
        shutil.copytree(os.path.join(backup, sub), dst)
    shutil.rmtree(backup, ignore_errors=True)

print("\n[B] Step 9 development scenarios")
for key, tol in (("hotspot_km2", TOL_KM2), ("aoi_km2_with_5pct_more_water", TOL_KM2),
                 ("frequent_storm_runoff_change_pct", 1e-3), ("monsoon_storm_runoff_change_pct", 1e-3)):
    for sc, exp in ref9["headline"][key].items():
        got = new9["headline"][key][sc]
        record(f"B_{key}_{sc.replace(' ', '_')}", abs(got - exp) <= tol, got=got, phase2=exp)

print("\n[C] Step 10b waterlogging check (15 news spots)")
record("C_n_spots", new10b["n_spots"] == ref10b["n_spots"], got=new10b["n_spots"], phase2=ref10b["n_spots"])
for var, exp in ref10b["summary"].items():
    got = new10b["summary"][var]
    same = (abs(got["mean_percentile"] - exp["mean_percentile"]) <= TOL_PCT
            and abs(got["wilcoxon_p_higher"] - exp["wilcoxon_p_higher"]) <= TOL_P
            and abs(got["wilcoxon_p_lower"] - exp["wilcoxon_p_lower"]) <= TOL_P)
    record(f"C_{var.split(' (')[0].replace(' ', '_')}", same, mean_pct=got["mean_percentile"],
           phase2=exp["mean_percentile"], p_higher=got["wilcoxon_p_higher"], p_lower=got["wilcoxon_p_lower"])

out["all_pass"] = bool(ok_all)
out["runtime_s"] = round(time.time() - t0, 1)
out["phase2_reference"] = {"git_tag": "phase2-final",
                           "strict_auc_2020_2024": [ref8["ablation"]["pu_bagging|C"]["strict"][e]["auc_pos_vs_all_land"]
                                                    for e in ("2020", "2024")],
                           "hotspot_km2": ref9["headline"]["hotspot_km2"]}
C.save_json(out, os.path.join(METRICS_DIR, "step1_freeze_check.json"))
n_pass = sum(v["pass"] for v in out["checks"].values())
print(f"\n{'CHECKPOINT PASS' if ok_all else 'CHECKPOINT FAIL'}: {n_pass}/{len(out['checks'])} checks, "
      f"{out['runtime_s']} s")
