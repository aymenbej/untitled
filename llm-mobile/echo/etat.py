"""Étape 6 d'ÉCHO : une clé tirée de l'état caché, plus seulement des tokens.

Constat des étapes 4-5 : une clé de 3 tokens ne détermine pas la sortie (la courbe d'échelle des
données est plate), et la table ne « voit » pas la dérive du flux. Ici la clé est calculée à
partir de x, l'entrée réelle du bloc MoE (celle du flux dévié au moment de l'inférence) :

  quantification vectorielle (k-means) de x :
     grossière : 256 centroïdes sur x entier
     produit   : 2 × 256 centroïdes sur chaque moitié de x  -> 65 536 cellules (PQ)

Genres de clés (cascade à 3 niveaux, repli vers le niveau précédent) :
  trig   token -> bigramme -> trigramme                        (référence, étape 4)
  vq     VQ grossière -> PQ -> (PQ, token)
  tokvq  token -> (token, VQ grossière) -> (token, PQ)

Toujours « 1 vrai expert + table de résidus » (k=1), tables 4 bits + 16 colonnes géantes fp16.
Aucun réentraînement : les centroïdes et les tables se compilent à partir des traces.
Sur téléphone, le coût de la clé est une recherche du plus proche centroïde : 3 × 256 produits
scalaires de taille ≤ D, bien moins qu'un expert.

Usage :
  python etat.py MODELE TRACES_DIR couches  [liste=3,8,10,13,18,22]
  python etat.py MODELE TRACES_DIR cumul    [liste=4,5,...,16]   (meilleur genre par couche)
"""
import json, os, sys, time

import numpy as np
import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(__file__))
from analyser import V, Cascade, assigner, cles_ngrammes, kmeans  # noqa: E402
from toutes_couches import TableQ4  # noqa: E402
from hybride import experts_k, perplexite  # noqa: E402
from echelle import residu  # noqa: E402

K = 1
N_EXC = 16
NC = 256


def codebooks(X):
    D = X.shape[1]
    return (kmeans(X, NC), kmeans(X[:, :D // 2], NC), kmeans(X[:, D // 2:], NC))


def codes(Xf, cb):
    """Xf : torch float32 (n, D) ou memmap -> (grossier, produit) int64."""
    if not torch.is_tensor(Xf):
        Xf = torch.from_numpy(np.asarray(Xf, np.float32))
    D = Xf.shape[1]
    g = assigner(Xf, cb[0])
    pq = assigner(Xf[:, :D // 2].contiguous(), cb[1]) * NC + assigner(Xf[:, D // 2:].contiguous(), cb[2])
    return g, pq


def cles(genre, ids, g=None, pq=None):
    tok = ids.reshape(-1).astype(np.int64)
    if genre == "trig":
        return cles_ngrammes(ids)
    if genre == "vq":
        return g, NC + pq, pq * V + tok             # décalage : clés de niveaux distincts
    if genre == "tokvq":
        return tok, tok * NC + g, tok * NC * NC + pq
    raise ValueError(genre)


class Compile:
    """Tables (et centroïdes) d'une couche pour plusieurs genres."""

    def __init__(self, m, d, l, genres):
        X = np.load(f"{d}/train/X{l}.npy", mmap_mode="r")
        ids = np.load(f"{d}/train/ids.npy")
        R, _ = residu(m, d, l, K)
        zero = np.zeros(R.shape[1], np.float32)
        self.cb = codebooks(X) if set(genres) & {"vq", "tokvq"} else None
        g, pq = codes(X, self.cb) if self.cb is not None else (None, None)
        self.tables = {gn: TableQ4(Cascade(cles(gn, ids, g, pq), R, zero, 3), N_EXC) for gn in genres}


class HybrideEtat:
    def __init__(self, moe, genre, table, cb):
        self.moe, self.genre, self.table, self.cb = moe, genre, table, cb

    def __call__(self, ids, x):
        B, T, D = x.shape
        h = x.reshape(-1, D)
        _, w, idx = self.moe.router(h)
        out = experts_k(self.moe, h, idx, w, K).float()
        g, pq = codes(h.float(), self.cb) if self.genre != "trig" else (None, None)
        out += torch.from_numpy(self.table.predire(cles(self.genre, ids, g, pq)))
        return out.to(h.dtype).view(B, T, D)


def main():
    modele, d, phase = sys.argv[1:4]
    defaut = "3,8,10,13,18,22" if phase == "couches" else "4,5,6,7,8,9,10,11,12,13,14,16"
    couches = [int(c) for c in (sys.argv[4] if len(sys.argv) > 4 else defaut).split(",")]
    torch.set_num_threads(os.cpu_count())
    m = AutoModelForCausalLM.from_pretrained(modele, dtype=torch.bfloat16).eval()
    test = np.load(f"{d}/test/ids.npy")
    selection, rapport = test[32:64], test[:32]
    sortie = f"{d}/etat.json"
    res = json.load(open(sortie)) if os.path.exists(sortie) else {"couches": {}}
    genres = ("trig", "vq", "tokvq")

    if phase == "couches":
        for l in couches:
            if str(l) in res["couches"]:
                continue
            t0 = time.time()
            c = Compile(m, d, l, genres)
            moe = m.model.layers[l].block_sparse_moe
            r = {g: perplexite(m, selection, {l: HybrideEtat(moe, g, c.tables[g], c.cb)}) for g in genres}
            r["octets"] = {g: c.tables[g].octets() for g in genres}
            res["couches"][str(l)] = r
            json.dump(res, open(sortie, "w"), indent=1)
            print(f"couche {l:2d} : " + " | ".join(f"{g} {r[g]:.3f}" for g in genres)
                  + f"  ({time.time() - t0:.0f}s)", flush=True)

    if phase == "cumul":
        for genre_force in ("vq", "tokvq"):
            cle = f"cumul_{genre_force}_{len(couches)}"
            if cle in res:
                continue
            subst = {}
            for l in couches:
                c = Compile(m, d, l, (genre_force,))
                subst[l] = HybrideEtat(m.model.layers[l].block_sparse_moe, genre_force, c.tables[genre_force], c.cb)
            p = perplexite(m, rapport, subst)
            res[cle] = {"couches": couches, "ppl_rapport": p}
            json.dump(res, open(sortie, "w"), indent=1)
            print(f"cumul {genre_force} — {len(couches)} couches : perplexité rapport {p:.3f}", flush=True)


if __name__ == "__main__":
    main()
