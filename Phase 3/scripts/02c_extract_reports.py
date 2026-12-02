"""
Phase 3 Step 2c - Download candidate articles and extract dated place mentions.

Rules (fixed before running)
  Article  publication date from JSON-LD datePublished, else meta
           article:published_time, else a /YYYY/MM/DD/ or DDMMYY URL pattern.
           Text from JSON-LD articleBody, else the page's <p> paragraphs.
           Kept only if the text mentions Kochi, Ernakulam or Cochin.
  Sentence an OCCURRENCE sentence has a word that says water was standing
           (waterlogged, inundated, submerged, flooded, under water, knee-deep,
           water entered, ...) and no PLANNING word (prevent, project, plan,
           proposal, crore, tender, will, should, ...): plans and promises are
           not observations.
  Place    whole-word, case-insensitive match against the gazetteer names and
           aliases (02b). Generic names ("Church Road", "Market Road") and
           names shorter than 5 letters are skipped.
  Date     the observation date is the publication date, unless the sentence
           says "yesterday" / "last night" (-1 day) or names a weekday (the
           latest such weekday on or before publication, if at most 3 days
           back). The hand review can override a date (02d).
  Riverine a sentence that names a river, a dam, Periyar, "tide" or "sea" is
           tagged riverine / coastal, kept separate from urban waterlogging.

Output: data/processed/news/mentions.csv, articles.csv
"""
import csv
import datetime as dt
import gzip
import hashlib
import json
import os
import re
import time

import requests
from bs4 import BeautifulSoup

from p3 import PROC_DIR, RAW_DIR

UA = {"User-Agent": "Mozilla/5.0 (academic flood research; non-commercial)"}
PAUSE_S = 0.5
NEWS = os.path.join(PROC_DIR, "news")
HTML = os.path.join(NEWS, "html")
os.makedirs(HTML, exist_ok=True)

OCCUR = re.compile(r"\b(waterlog\w*|water-?logg\w*|water logging|water-logging|inundat\w*|submerg\w*|flooded|flooding|"
                   r"under water|underwater|knee-deep|knee deep|waist-deep|waist deep|ankle-deep|water entered|"
                   r"water gushed|water rose|marooned|water-logged|went under|flash flood\w*)\b", re.I)
PLAN = re.compile(r"\b(prevent\w*|mitigat\w*|project\w*|plan|plans|planned|proposal|proposed|crore|tender\w*|"
                  r"will|would|should|must|to avoid|solution|master plan|budget|sanction\w*|demand\w*|"
                  r"urged|directed|petition|likely|forecast)\b", re.I)
RIVER = re.compile(r"\b(river|periyar|muvattupuzha|dam|shutters?|tide|tidal|sea|sea erosion|backwater|estuary|"
                   r"kayal|lake)\b", re.I)
KOCHI = re.compile(r"\b(kochi|ernakulam|cochin)\b", re.I)
GENERIC = {"church", "temple", "market", "school", "road", "junction", "station", "bus", "stop", "main", "link",
           "new", "old", "bypass", "service", "cross", "colony", "nagar", "street", "lane", "high", "college",
           "hospital", "mosque", "north", "south", "east", "west", "jetty", "bridge", "ferry", "canal", "east-west"}
STOP_NAMES = {"kochi", "ernakulam", "cochin", "kerala", "india", "fort", "island", "city", "town", "kanayannur",
              "district", "corporation", "metro", "national highway", "highway"}
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]


def load_gazetteer():
    gz = {r["name"]: r for r in csv.DictReader(open(os.path.join(RAW_DIR, "waterlogging", "kochi_gazetteer.csv"),
                                                    encoding="utf-8"))}
    pats = {}
    for nm in gz:
        words = re.findall(r"[a-z]+", nm.lower())
        if len(nm) < 5 or nm.lower() in STOP_NAMES or (words and all(w in GENERIC for w in words)):
            continue
        pats[nm.lower()] = nm
    for r in csv.DictReader(open(os.path.join(RAW_DIR, "waterlogging", "kochi_gazetteer_aliases.csv"), encoding="utf-8")):
        if r["canonical"] and r["canonical"] in gz:
            pats[r["alias"].lower()] = r["canonical"]
    # longest first so "Ernakulam Junction railway station" wins over shorter overlaps
    keys = sorted(pats, key=len, reverse=True)
    rx = re.compile(r"(?<![A-Za-z])(" + "|".join(re.escape(k) for k in keys) + r")(?![A-Za-z])", re.I)
    return gz, pats, rx


def fetch(url):
    fn = os.path.join(HTML, hashlib.md5(url.encode()).hexdigest() + ".html.gz")
    if os.path.exists(fn):
        return gzip.open(fn, "rt", encoding="utf-8").read(), False
    for i in range(3):
        try:
            r = requests.get(url, headers=UA, timeout=40)
            if r.status_code == 200:
                # decode as UTF-8 unless the server says otherwise (requests falls back to
                # ISO-8859-1 when the header has no charset, which garbles quotes)
                enc = r.encoding if r.encoding and "charset" in r.headers.get("content-type", "").lower() else "utf-8"
                text = r.content.decode(enc, errors="replace")
                with gzip.open(fn, "wt", encoding="utf-8") as f:
                    f.write(text)
                return text, True
            if r.status_code in (403, 404, 410):
                return None, True
        except requests.RequestException:
            pass
        time.sleep(3 * (i + 1))
    return None, True


def parse(html, url):
    s = BeautifulSoup(html, "lxml")
    pub = body = None
    title = (s.find("meta", property="og:title") or {}).get("content") if s.find("meta", property="og:title") else None
    for sc in s.find_all("script", type="application/ld+json"):
        try:
            d = json.loads(sc.string or "{}")
        except Exception:
            continue
        for x in (d if isinstance(d, list) else d.get("@graph", [d]) if isinstance(d, dict) else []):
            if not isinstance(x, dict):
                continue
            if x.get("datePublished") and not pub:
                pub = x["datePublished"]
            if x.get("articleBody") and not body:
                body = x["articleBody"]
            if x.get("headline") and not title:
                title = x["headline"]
    if not pub:
        m = s.find("meta", property="article:published_time") or s.find("meta", attrs={"itemprop": "datePublished"})
        pub = m.get("content") if m else None
    date = None
    if pub:
        mm = re.match(r"(\d{4})-(\d{2})-(\d{2})", pub)
        if mm:
            date = dt.date(*map(int, mm.groups()))
    if not date:
        mm = re.search(r"/(20\d{2})/(\d{2})/(\d{2})/", url) or None
        if mm:
            date = dt.date(*map(int, mm.groups()))
        else:
            mm = re.search(r"/(\d{2})(\d{2})(\d{2})/", url)       # Deccan Chronicle DDMMYY
            if mm:
                d_, m_, y_ = map(int, mm.groups())
                try:
                    date = dt.date(2000 + y_, m_, d_)
                except ValueError:
                    pass
    if not body or len(body) < 300:
        body = " ".join(p.get_text(" ", strip=True) for p in s.find_all("p"))
    return title or "", date, re.sub(r"\s+", " ", body or "")


def obs_date(sentence, pub):
    t = sentence.lower()
    if re.search(r"\byesterday\b|\blast night\b", t):
        return pub - dt.timedelta(days=1), "yesterday"
    for i, wd in enumerate(WEEKDAYS):
        if re.search(rf"\b{wd}\b", t):
            back = (pub.weekday() - i) % 7
            if back > 3:          # "on Friday" in a Thursday story is a forecast or last week: do not trust
                return pub, f"publication (weekday {wd} > 3 days back)"
            return pub - dt.timedelta(days=back), f"weekday:{wd}"
    return pub, "publication"


NIE_KOCHI = re.compile(r"kochi|ernakulam|cochin")
NIE_WET = re.compile(r"waterlog|water-logg|inundat|submerg|cloudburst|downpour|heavy-rain|rain-lash|lashes|flood-hit-kochi")
NIE_SKIP = re.compile(r"/(videos|business|sport|entertainment|lifestyle|opinions)/")


def keep_candidate(c):
    """NIE daily sitemaps hold every Kerala story of the day. Keep only links that name
    Kochi / Ernakulam, or Kerala stories whose headline is about a heavy-rain / waterlogging day."""
    if c["source"] != "nie_sitemap":
        return True
    u = c["url"].lower()
    if NIE_SKIP.search(u):
        return False
    return bool(NIE_KOCHI.search(u) or ("/states/kerala/" in u and NIE_WET.search(u)))


def main():
    gz, pats, rx = load_gazetteer()
    cands = [c for c in csv.DictReader(open(os.path.join(NEWS, "candidates.csv"), encoding="utf-8")) if keep_candidate(c)]
    print(f"{len(cands)} candidate articles, {len(pats)} place patterns")
    arts, ments = [], []
    for i, c in enumerate(cands):
        html, net = fetch(c["url"])
        if net:
            time.sleep(PAUSE_S)
        if not html:
            arts.append({"url": c["url"], "source": c["source"], "status": "fetch_failed"})
            continue
        title, pub, body = parse(html, c["url"])
        a = {"url": c["url"], "source": c["source"], "title": title[:200], "pub_date": pub, "chars": len(body)}
        if not pub:
            a["status"] = "no_date"
        elif not KOCHI.search(title + " " + body):
            a["status"] = "not_kochi"
        else:
            a["status"] = "ok"
            n0 = len(ments)
            for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z\"'])", body):
                if not OCCUR.search(sent):
                    continue
                planning = bool(PLAN.search(sent))
                seen = set()
                for m in rx.finditer(sent):
                    canon = pats[m.group(1).lower()]
                    if canon in seen:
                        continue
                    seen.add(canon)
                    g = gz[canon]
                    d, rule = obs_date(sent, pub)
                    ments.append({"url": c["url"], "outlet": re.sub(r"^www\.|^english\.", "", c["url"].split("/")[2]),
                                  "pub_date": pub, "obs_date": d, "date_rule": rule, "matched": m.group(1),
                                  "place": canon, "lat": g["lat"], "lon": g["lon"], "kind": g["kind"],
                                  "accuracy_m": g["accuracy_m"], "planning_word": planning,
                                  "riverine": bool(RIVER.search(sent)), "sentence": sent[:600]})
            a["n_mentions"] = len(ments) - n0
        arts.append(a)
        if i % 50 == 0:
            print(f"    {i + 1}/{len(cands)}: {len(ments)} mentions")
    for name, rows in (("articles.csv", arts), ("mentions.csv", ments)):
        keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
        with open(os.path.join(NEWS, name), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    st = {}
    for a in arts:
        st[a["status"]] = st.get(a["status"], 0) + 1
    print(f"articles: {st}; mentions: {len(ments)} "
          f"(non-planning {sum(not m['planning_word'] for m in ments)}, riverine {sum(m['riverine'] for m in ments)})")


if __name__ == "__main__":
    main()
