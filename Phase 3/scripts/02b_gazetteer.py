"""
Phase 3 Step 2b - Place-name gazetteer for Kochi / Ernakulam (OpenStreetMap).

News reports name places ("Kaloor", "MG Road", "KSRTC bus stand"). To turn a
sentence into a point we match names against a fixed list of OSM features
inside the study box, instead of free-text geocoding every name:
  - place nodes (suburb, neighbourhood, quarter, locality, village, town, hamlet)
  - railway stations, bus stations, named junctions (junction=yes / place=square)
  - named major roads (trunk / primary / secondary / tertiary): centroid of all
    ways sharing the name, and their extent (used for location accuracy)
Accuracy (fixed before use): point features 150 m; place nodes 500 m
(neighbourhood scale); roads = half their bounding-box diagonal, capped at
3 km (a road name only says "somewhere along this road").
Hand aliases (ALIASES) cover spellings used in the press (Edapally / Edappally,
Kalur / Kaloor, ...) and landmarks OSM names differently.

Output: data/raw/waterlogging/kochi_gazetteer.csv (committed: small, hand-checked)
Source: OpenStreetMap contributors, via Overpass API (ODbL).
"""
import csv
import math
import os
import time
from collections import defaultdict

import requests

from p3 import PROC_DIR, RAW_DIR

BBOX = (9.80, 76.15, 10.25, 76.50)          # S, W, N, E: Kochi + Ernakulam urban area and fringe
OVERPASS = "https://overpass-api.de/api/interpreter"
UA = {"User-Agent": "academic-flood-research/1.0"}
ACC_POINT, ACC_PLACE, ACC_ROAD_CAP = 150, 500, 3000
OUT = os.path.join(RAW_DIR, "waterlogging", "kochi_gazetteer.csv")

# press spelling -> OSM-style canonical name (matched case-insensitively, whole words)
ALIASES = {
    "Edapally": "Edappally", "Edappalli": "Edappally", "Kalur": "Kaloor", "Panampally Nagar": "Panampilly Nagar",
    "Panampily Nagar": "Panampilly Nagar", "Vytilla": "Vyttila", "Vytila": "Vyttila", "Kadavanthara": "Kadavanthra",
    "Tripunithura": "Thrippunithura", "Tripunithura": "Thrippunithura", "Thripunithura": "Thrippunithura",
    "Elamakara": "Elamakkara", "Palarivattam": "Palarivattom", "Ernakulam North": "Ernakulam North railway station",
    "Ernakulam South": "Ernakulam Junction railway station", "South railway station": "Ernakulam Junction railway station",
    "Ernakulam Junction": "Ernakulam Junction railway station", "North railway station": "Ernakulam North railway station",
    "Ernakulam Town": "Ernakulam North railway station", "Ernakulam KSRTC": "KSRTC bus stand Ernakulam",
    "KSRTC bus stand": "KSRTC bus stand Ernakulam", "KSRTC bus station": "KSRTC bus stand Ernakulam",
    "KSRTC stand": "KSRTC bus stand Ernakulam", "Mahatma Gandhi Road": "MG Road", "M G Road": "MG Road",
    "M.G. Road": "MG Road", "M.G Road": "MG Road", "Sahodaran Ayyappan Road": "SA Road", "S A Road": "SA Road",
    "Sahodaran Ayyapan Road": "SA Road", "Infopark": "Infopark Kakkanad", "Info Park": "Infopark Kakkanad",
    "Vyttila Mobility Hub": "Vyttila Mobility Hub", "Vyttila hub": "Vyttila Mobility Hub",
    "Lulu Mall": "Lulu Mall Edappally", "Lulu mall": "Lulu Mall Edappally", "Kochi airport": "Cochin International Airport",
    "Cochin airport": "Cochin International Airport", "Nedumbassery airport": "Cochin International Airport",
    "CIAL": "Cochin International Airport", "CUSAT": "CUSAT Kalamassery", "Cochin University": "CUSAT Kalamassery",
    "Changampuzha Nagar": "Changampuzha Nagar", "Fort Kochi": "Fort Kochi", "Mattancherry": "Mattancherry",
    "West Kochi": "Mattancherry", "Thevara": "Thevara", "Marine Drive": "Marine Drive", "Banerji Road": "Banerji Road",
    "Banerjee Road": "Banerji Road", "Chittoor Road": "Chittoor Road", "Paramara Road": "Paramara Road",
    "Kathrikadavu": "Kathrikadavu", "Kathrikadav": "Kathrikadavu", "Stadium link road": "Stadium Link Road",
    "Stadium Link Road": "Stadium Link Road", "Seaport-Airport Road": "Seaport-Airport Road",
    "Seaport Airport Road": "Seaport-Airport Road", "Kundanoor": "Kundannoor", "Kundannur": "Kundannoor",
    "Maradu": "Maradu", "Marad": "Maradu", "Marottichodu": "Marottichuvadu", "Pachalam": "Pachalam",
    "Ayyappankavu": "Ayyappankavu", "Udaya Colony": "Udaya Colony",
    "Gandhi Nagar": "Gandhi Nagar", "Elamkulam": "Elamkulam", "Poonithura": "Poonithura", "Cheranalloor": "Cheranallur",
    "Cheranallur": "Cheranallur", "Chullickal": "Chullickal", "Palluruthy": "Palluruthy", "Thoppumpady": "Thoppumpady",
    "Vaduthala": "Vaduthala", "Thammanam": "Thammanam", "Vennala": "Vennala", "Chakkaraparambu": "Chakkaraparambu",
    "Pullepady": "Pullepady", "Pulleppady": "Pullepady", "Kathrikkadavu": "Kathrikadavu", "Ayyapankavu": "Ayyappankavu", "Kaloor stadium": "Jawaharlal Nehru Stadium Kochi", "JLN Stadium": "Jawaharlal Nehru Stadium Kochi",
    "Kochi Corporation": None, "Kochi Metro": None,
}

# landmarks OSM may lack under a usable name: (lat, lon, accuracy_m, source)
HAND_POINTS = {
    "Ernakulam Junction railway station": (9.96900, 76.29095, 150, "OSM station: Ernakulam Junction (Phase 2 Step 10b)"),
    "Ernakulam North railway station": (9.98990, 76.28820, 150, "OSM station: Ernakulam Town"),
    "KSRTC bus stand Ernakulam": (9.97755, 76.28898, 150, "OSM bus_station: KSRTC Bus Station Ernakulam (Phase 2 Step 10b)"),
    "Infopark Kakkanad": (10.00936, 76.36158, 400, "OSM: Infopark Kochi (Phase 2 Step 10b)"),
    "Vyttila Mobility Hub": (9.96750, 76.32050, 200, "OSM: Vyttila Mobility Hub"),
    "Lulu Mall Edappally": (10.02700, 76.30800, 150, "OSM: LuLu Mall"),
    "Cochin International Airport": (10.15200, 76.39190, 1500, "OSM aerodrome centroid"),
    "CUSAT Kalamassery": (10.04390, 76.32480, 400, "OSM university: CUSAT"),
    "Jawaharlal Nehru Stadium Kochi": (9.99710, 76.30060, 200, "OSM stadium"),
    "Marottichuvadu": (10.02337, 76.31287, 300, "OSM neighbourhood: Marottichodu (Phase 2 Step 10b)"),
    # Nominatim lookups (bounded to the study box), 2 Dec 2026, for names absent from OSM place nodes
    "Chakkaraparambu": (9.98938, 76.31551, 300, "Nominatim: Chakkaraparambu bus stop, NH bypass"),
    "Changampuzha Nagar": (10.04240, 76.31839, 400, "Nominatim: Changampuzha Nagar post office"),
    "Gandhi Nagar": (9.96895, 76.29855, 400, "Nominatim: Gandhi Nagar, Kadavanthra (co-op hospital)"),
    "Kundannoor": (9.94387, 76.31860, 300, "Nominatim: Kundannoor junction (Phase 2 Step 10b)"),
    "Marine Drive": (9.97848, 76.27577, 500, "Nominatim: Marine Drive walkway"),
    "Panampilly Nagar": (9.96484, 76.29542, 400, "Nominatim: Panampilly Nagar (Phase 2 Step 10b)"),
    "Paramara Road": (9.98963, 76.28551, 300, "Nominatim: Paramara Road, Pulleppady"),
    "Pullepady": (9.98264, 76.28821, 400, "Nominatim place=quarter: Pulleppady"),
    "Seaport-Airport Road": (9.99597, 76.35194, 3000, "Nominatim: Seaport-Airport Road, Kakkanad (long road)"),
    "Thevara": (9.94402, 76.29382, 500, "Nominatim: Thevara market"),
    "Vennala": (9.99830, 76.32517, 600, "Nominatim: Vennala Mahadeva temple"),
    "Kathrikadavu": (9.98380, 76.29593, 200, "Nominatim: Kathrikkadavu junction bus stop"),
    "Ayyappankavu": (9.99589, 76.28044, 300, "Nominatim: Ayyappankavu temple, Pachalam"),
}


def overpass(q, tries=6):
    """Overpass query, cached in data/processed/osm/ so reruns do not hit the server."""
    import hashlib
    import json
    cache = os.path.join(PROC_DIR, "osm", hashlib.md5(q.encode()).hexdigest() + ".json")
    if os.path.exists(cache):
        return json.load(open(cache, encoding="utf-8"))
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    for i in range(tries):
        r = requests.post(OVERPASS, data={"data": q}, headers=UA, timeout=180)
        if r.status_code == 200:
            json.dump(r.json()["elements"], open(cache, "w", encoding="utf-8"))
            return r.json()["elements"]
        time.sleep(10 * (i + 1))
    raise RuntimeError(f"Overpass failed: {r.status_code}")


s, w, n, e = BBOX
bb = f"({s},{w},{n},{e})"
print("[1] place nodes, stations, junctions")
pts = overpass(f"""[out:json][timeout:120];
(node["place"~"^(suburb|neighbourhood|quarter|locality|village|town|hamlet|city)$"]["name"]{bb};
 node["railway"="station"]["name"]{bb}; node["amenity"="bus_station"]["name"]{bb};
 node["junction"="yes"]["name"]{bb}; node["place"="square"]["name"]{bb};);
out body;""")
print(f"    {len(pts)} nodes")
time.sleep(5)
print("[2] named major roads")
ways = overpass(f"""[out:json][timeout:180];
way["highway"~"^(trunk|primary|secondary|tertiary)$"]["name"]{bb};
out geom;""")
print(f"    {len(ways)} ways")

gaz = {}
for el in pts:
    t = el.get("tags", {})
    nm = t["name"].strip()
    kind = t.get("place") or ("station" if t.get("railway") else "bus_station" if t.get("amenity") else "junction")
    acc = ACC_PLACE if t.get("place") and kind != "square" else ACC_POINT
    if nm not in gaz or acc < gaz[nm]["accuracy_m"]:
        gaz[nm] = {"name": nm, "lat": el["lat"], "lon": el["lon"], "kind": kind, "accuracy_m": acc,
                   "source": f"OSM node {el['id']}"}

road = defaultdict(list)
for wy in ways:
    road[wy["tags"]["name"].strip()].extend((p["lat"], p["lon"]) for p in wy.get("geometry", []))
for nm, ll in road.items():
    la = [p[0] for p in ll]; lo = [p[1] for p in ll]
    diag = math.hypot((max(la) - min(la)) * 110600, (max(lo) - min(lo)) * 109600)
    acc = int(min(diag / 2, ACC_ROAD_CAP))
    if nm in gaz:
        continue
    # centroid snapped to the nearest road vertex so the point lies on the road
    cla, clo = sum(la) / len(la), sum(lo) / len(lo)
    j = min(range(len(ll)), key=lambda k: (ll[k][0] - cla) ** 2 + (ll[k][1] - clo) ** 2)
    gaz[nm] = {"name": nm, "lat": ll[j][0], "lon": ll[j][1], "kind": "road", "accuracy_m": max(acc, ACC_POINT),
               "source": f"OSM highway ways ({len(ll)} vertices)"}

for nm, (la, lo, acc, src) in HAND_POINTS.items():
    gaz[nm] = {"name": nm, "lat": la, "lon": lo, "kind": "landmark", "accuracy_m": acc, "source": src}
# "MG Road" / "SA Road" short forms
for short, full in (("MG Road", "Mahatma Gandhi Road"), ("SA Road", "Sahodaran Ayyappan Road")):
    if short not in gaz and full in gaz:
        gaz[short] = {**gaz[full], "name": short}

rows = sorted(gaz.values(), key=lambda r: r["name"].lower())
alias_rows = [{"alias": a, "canonical": c or ""} for a, c in ALIASES.items()]
with open(OUT, "w", newline="", encoding="utf-8") as f:
    wr = csv.DictWriter(f, fieldnames=["name", "lat", "lon", "kind", "accuracy_m", "source"])
    wr.writeheader()
    wr.writerows(rows)
with open(OUT.replace(".csv", "_aliases.csv"), "w", newline="", encoding="utf-8") as f:
    wr = csv.DictWriter(f, fieldnames=["alias", "canonical"])
    wr.writeheader()
    wr.writerows(alias_rows)
missing = sorted({c for c in ALIASES.values() if c and c not in gaz})
print(f"gazetteer: {len(rows)} names ({sum(r['kind'] == 'road' for r in rows)} roads); aliases {len(alias_rows)}")
print(f"alias targets missing from gazetteer: {missing}")
