"""Corpus d'expérience : articles Wikipédia (EN) + code Python de la stdlib.

Découpage par DOCUMENT (pas par token) : les articles/fichiers de test ne sont
jamais vus pendant la « compilation » des tables, pour mesurer la généralisation.
Usage : python donnees.py SORTIE_DIR [nb_articles=400]
"""
import glob, json, os, random, sys, time, urllib.parse, urllib.request

API = "https://en.wikipedia.org/w/api.php"
UA = {"User-Agent": "research-script/0.1 (experimental; contact via project)"}


def api(**params):
    params.update(format="json", formatversion=2)
    url = API + "?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=30) as r:
        return json.load(r)


def articles(n):
    titres = set()
    while len(titres) < n * 2:
        d = api(action="query", list="random", rnnamespace=0, rnlimit=100)
        titres.update(p["title"] for p in d["query"]["random"])
    textes = []
    for t in sorted(titres):
        if len(textes) >= n:
            break
        d = api(action="query", prop="extracts", explaintext=1, titles=t)
        txt = d["query"]["pages"][0].get("extract", "")
        if len(txt) > 2500:
            textes.append({"src": "wiki", "titre": t, "texte": txt})
        time.sleep(0.05)
    return textes


def code(n):
    fichiers = sorted(glob.glob("/usr/local/lib/python3.13/*.py"))
    random.Random(0).shuffle(fichiers)
    out = []
    for f in fichiers[:n]:
        txt = open(f, encoding="utf-8", errors="ignore").read()
        if len(txt) > 2500:
            out.append({"src": "code", "titre": os.path.basename(f), "texte": txt[:40000]})
    return out


if __name__ == "__main__":
    dest = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 400
    os.makedirs(dest, exist_ok=True)
    docs = articles(n) + code(120)
    random.Random(1).shuffle(docs)
    k = int(len(docs) * 0.85)
    json.dump(docs[:k], open(f"{dest}/train.json", "w"))
    json.dump(docs[k:], open(f"{dest}/test.json", "w"))
    for nom, part in (("train", docs[:k]), ("test", docs[k:])):
        print(nom, len(part), "docs", sum(len(d["texte"]) for d in part), "caractères")
