"""Analyse des choix d'experts enregistrés par localite.py.

Pour le flux intact, on simule après coup un cache par couche (remis à zéro à chaque séquence) :
  LRU      : on garde les C derniers experts utilisés
  Belady   : cache idéal (on évince l'expert réutilisé le plus tard) = borne haute de toute politique
et on mesure le recouvrement entre deux tokens consécutifs. Pour les flux biaisés, on mesure le
taux de réussite du cache LRU dont ils se servaient.
Taux de réussite = part des experts choisis déjà en cache (= lectures flash évitées).

Usage : python analyse_localite.py DOSSIER [nb_experts=256]
"""
import json, sys
from collections import OrderedDict

import numpy as np

SEQ = 512


def lru(choix, C):
    """choix (N, k) d'une couche ; renvoie le taux de réussite moyen."""
    n_seq = len(choix) // SEQ
    hits = tot = 0
    for s in range(n_seq):
        cache = OrderedDict()
        for row in choix[s * SEQ:(s + 1) * SEQ]:
            for e in row:
                if e in cache:
                    hits += 1
                    cache.move_to_end(e)
                else:
                    cache[e] = None
            while len(cache) > C:
                cache.popitem(last=False)
            tot += len(row)
    return hits / tot


def belady(choix, C):
    n_seq = len(choix) // SEQ
    hits = tot = 0
    for s in range(n_seq):
        bloc = choix[s * SEQ:(s + 1) * SEQ]
        prochain = {}                      # pour chaque (t, e) : prochaine utilisation de e après t
        futur = [None] * SEQ
        for t in range(SEQ - 1, -1, -1):
            futur[t] = {int(e): prochain.get(int(e), 10 ** 9) for e in bloc[t]}
            for e in bloc[t]:
                prochain[int(e)] = t
        cache = {}                         # expert -> prochaine utilisation
        for t in range(SEQ):
            for e in bloc[t]:
                e = int(e)
                if e in cache:
                    hits += 1
                cache[e] = futur[t][e]
            while len(cache) > C:
                del cache[max(cache, key=cache.get)]
            tot += len(bloc[t])
    return hits / tot


def recouvrement(choix):
    n_seq = len(choix) // SEQ
    r = []
    for s in range(n_seq):
        b = choix[s * SEQ:(s + 1) * SEQ]
        r += [len(set(b[t]) & set(b[t - 1])) for t in range(1, SEQ)]
    return float(np.mean(r))


def main():
    d = sys.argv[1]
    E = int(sys.argv[2]) if len(sys.argv) > 2 else 256
    z = np.load(f"{d}/choix.npz")
    intact = z["C0_lam0"]                  # (couches, N, k)
    L, N, k = intact.shape
    tailles = [max(1, round(E * f)) for f in (0.025, 0.05, 0.10, 0.25)]
    res = {"E": E, "k": k, "couches": L, "tokens": N, "tailles": tailles}
    res["recouvrement_consecutif"] = float(np.mean([recouvrement(intact[l]) for l in range(L)]))
    res["recouvrement_hasard"] = k * k / E
    res["lru"] = {C: float(np.mean([lru(intact[l], C) for l in range(L)])) for C in tailles}
    res["belady"] = {C: float(np.mean([belady(intact[l], C) for l in range(L)])) for C in tailles}
    res["lru_par_couche_5pc"] = [lru(intact[l], tailles[1]) for l in range(L)]
    for cle in z.files:
        if cle == "C0_lam0":
            continue
        C = int(cle.split("_")[0][1:])
        res[f"flux_{cle}"] = float(np.mean([lru(z[cle][l], C) for l in range(L)]))
    try:
        res["perplexites"] = json.load(open(f"{d}/perplexites.json"))
    except FileNotFoundError:
        pass
    json.dump(res, open(f"{d}/localite.json", "w"), indent=1)
    print(f"{L} couches, {N} tokens, {E} experts, top-{k}")
    print(f"recouvrement entre tokens consécutifs : {res['recouvrement_consecutif']:.2f} sur {k} "
          f"(hasard : {res['recouvrement_hasard']:.2f})")
    for C in tailles:
        print(f"cache {C:3d} experts/couche ({C / E:5.1%}) : LRU {res['lru'][C]:.1%} | idéal {res['belady'][C]:.1%}")
    for cle in z.files:
        if cle != "C0_lam0":
            print(f"flux biaisé {cle} : réussite du cache {res['flux_' + cle]:.1%}")
    if "perplexites" in res:
        print("perplexités :", res["perplexites"])


if __name__ == "__main__":
    main()
