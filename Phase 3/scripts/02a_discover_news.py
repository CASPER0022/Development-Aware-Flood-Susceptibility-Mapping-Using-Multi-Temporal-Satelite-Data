"""
Phase 3 Step 2a - Find news articles about rain / waterlogging in Kochi, 2015-2026.

Why: Phase 2 had only 15 hand-picked waterlogging spots. Phase 3 needs a
systematic, repeatable collection (plan Step 2.1), from public sources only.

Sources (fixed before running)
  1. Times of India city sitemaps: one XML list per month (in parts) of EVERY
     city article since 2000. We keep URLs under /city/kochi/ whose slug has a
     rain / flood word. This is a complete scan of one outlet, not a keyword
     search, so the article set does not depend on a search engine's ranking.
  2. New Indian Express daily sitemaps for the days around each event found in 1
     (Kochi / Ernakulam / Kerala URLs with a rain / flood word).
  3. Seed URLs found by web search for other outlets (Onmanorama, The News
     Minute, Kerala Kaumudi, Deccan Chronicle, Deccan Herald, Deshabhimani, ...):
     data/raw/waterlogging/seed_urls.csv (hand-made, committed).

Output: data/processed/news/candidates.csv (url, source, slug_date_hint)
Raw sitemap files are not stored; only the filtered URL list.
"""
import csv
import datetime as dt
import os
import re
import time

import requests

from p3 import PROC_DIR, RAW_DIR

UA = {"User-Agent": "Mozilla/5.0 (academic flood research; non-commercial)"}
PAUSE_S = 0.4
YEARS = range(2015, 2027)
SLUG_RE = re.compile(r"(^|[-/])(rains?|rainfall|downpour|deluge|cloudburst|waterlog\w*|water-?logg\w*|"
                     r"inundat\w*|flood\w*|submerg\w*|knee-deep|drains?|drainage|monsoon|showers?)(?=[-/.]|$)")
NIE_PLACE_RE = re.compile(r"kochi|ernakulam|kerala")
OUT = os.path.join(PROC_DIR, "news")
os.makedirs(OUT, exist_ok=True)
sess = requests.Session()
sess.headers.update(UA)


def get(url, tries=3):
    for i in range(tries):
        try:
            r = sess.get(url, timeout=60)
            if r.status_code == 200:
                return r.text
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
        time.sleep(2 * (i + 1))
    return None


def locs(xml):
    return re.findall(r"<loc>\s*(.*?)\s*</loc>", xml or "")


rows = {}

# 1. Times of India: complete monthly scan
print("[1] Times of India city sitemaps")
index = locs(get("https://timesofindia.indiatimes.com/staticsitemap/toi/category/city/sitemap-index.xml"))
months = [u for u in index if re.search(r"/(\d{4})-[A-Za-z]+-\d+\.xml$", u)
          and int(re.search(r"/(\d{4})-", u).group(1)) in YEARS]
print(f"    {len(months)} monthly part files for {YEARS.start}-{YEARS.stop - 1}")
for i, m in enumerate(months):
    urls = locs(get(m))
    keep = [u for u in urls if "/city/kochi/" in u and SLUG_RE.search(u.split("/city/kochi/")[1].split("/articleshow")[0])]
    for u in keep:
        rows.setdefault(u, {"url": u, "source": "toi_sitemap", "hint": m.rsplit("/", 1)[1][:-4]})
    if i % 20 == 0:
        print(f"    {i + 1}/{len(months)} {m.rsplit('/', 1)[1]}: {len(urls)} urls, {len(keep)} kept, total {len(rows)}")
    time.sleep(PAUSE_S)

# 2. New Indian Express daily sitemaps around TOI waterlogging days
print("[2] New Indian Express daily sitemaps (days with a TOI waterlogging headline, +-1 day)")
WL = re.compile(r"waterlog|water-?logg|inundat|submerg|knee-deep|cloudburst|flood")
days = set()
for r in rows.values():
    if WL.search(r["url"]):
        yr, mon = r["hint"].split("-")[:2]
        # TOI ids are not dates; fetch the article date later. Here: scan the whole month's
        # waterlogging days is too many requests, so take the month and test NIE per day lazily.
        days.add((int(yr), mon))
mon_num = {m: i for i, m in enumerate(["January", "February", "March", "April", "May", "June", "July", "August",
                                       "September", "October", "November", "December"], 1)}
nie_n = 0
for yr, mon in sorted(days):
    d0 = dt.date(yr, mon_num[mon], 1)
    d = d0
    while d.month == d0.month:
        xml = get(f"https://www.newindianexpress.com/sitemap/sitemap-daily-{d.isoformat()}.xml")
        for u in locs(xml):
            tail = u.lower().split("newindianexpress.com/")[-1]
            if NIE_PLACE_RE.search(tail) and SLUG_RE.search(tail):
                if u not in rows:
                    nie_n += 1
                rows.setdefault(u, {"url": u, "source": "nie_sitemap", "hint": d.isoformat()})
        d += dt.timedelta(days=1)
        time.sleep(PAUSE_S)
print(f"    {nie_n} NIE urls from {len(days)} months")

# 3. Seeds from web search
seed = os.path.join(RAW_DIR, "waterlogging", "seed_urls.csv")
n0 = len(rows)
for r in csv.DictReader(open(seed, encoding="utf-8")):
    rows.setdefault(r["url"], {"url": r["url"], "source": "web_search_seed", "hint": r.get("event_hint", "")})
print(f"[3] {len(rows) - n0} seed urls added")

with open(os.path.join(OUT, "candidates.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=["url", "source", "hint"])
    w.writeheader()
    w.writerows(rows.values())
print(f"candidates: {len(rows)} -> {OUT}/candidates.csv")
