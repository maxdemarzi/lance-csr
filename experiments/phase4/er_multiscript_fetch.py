"""Multi-script name pairs for the entity-resolution head-to-head: English and native-script Wikidata labels of people.

Run: python er_multiscript_fetch.py      (writes data/er_src/wikidata_names.tsv: lang, English label, native label)

Source: Wikidata Query Service (CC0). Humans (P31 = Q5) by country of citizenship (P27), with a label in English and in the
country's main language. Up to 30,000 people per language (10,000 per country where several countries share a language).
Filtering (in er_prepare.py): 2-4 words, no digits or brackets, native label mostly in the native script.
"""
import csv
import io
import os
import time
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "er_src")

# language -> countries of citizenship (Wikidata ids), limit per country
GROUPS = {
    "ru": (["Q159"], 30000),
    "uk": (["Q212"], 30000),
    "el": (["Q41"], 30000),
    "ar": (["Q79", "Q851", "Q796", "Q858", "Q822"], 10000),
    "fa": (["Q794"], 30000),
    "he": (["Q801"], 30000),
    "hi": (["Q668"], 30000),
    "zh": (["Q148"], 30000),
    "ja": (["Q17"], 30000),
    "ko": (["Q884"], 30000),
    "th": (["Q869"], 30000),
}


def fetch(country, lang, limit):
    q = (f'SELECT ?en ?nat WHERE {{ ?p wdt:P31 wd:Q5; wdt:P27 wd:{country}; rdfs:label ?en, ?nat . '
         f'FILTER(lang(?en)="en" && lang(?nat)="{lang}") }} LIMIT {limit}')
    url = "https://query.wikidata.org/sparql?" + urllib.parse.urlencode({"query": q})
    req = urllib.request.Request(url, headers={"Accept": "text/tab-separated-values", "User-Agent": "er-benchmark-research/0.1"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                text = r.read().decode("utf-8")
            break
        except Exception as e:  # timeouts and 429s: back off and retry
            print(f"  {lang}/{country}: {e}; retrying", flush=True)
            time.sleep(30 * (attempt + 1))
    else:
        return []
    rows = []
    for line in text.splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) != 2:
            continue
        en, nat = (p.rsplit("@", 1)[0].strip('"') for p in parts)
        rows.append((lang, en, nat))
    return rows


def main():
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, "wikidata_names.tsv")
    with io.open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["lang", "en", "native"])
        for lang, (countries, limit) in GROUPS.items():
            n = 0
            for c in countries:
                rows = fetch(c, lang, limit)
                w.writerows(rows)
                n += len(rows)
                time.sleep(5)
            print(f"{lang}: {n} pairs", flush=True)


if __name__ == "__main__":
    main()
