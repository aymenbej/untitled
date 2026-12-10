"""Test décisif d'ÉCHO : on REMPLACE des blocs d'experts par leur substitut
compilé et on mesure la perplexité du modèle complet sur des documents inédits.

Substituts (compilés sur les traces train de collecter.py) :
  moyenne   le bloc renvoie toujours son vecteur moyen (= bloc supprimé)
  trig      table n-grammes (token -> bigramme -> trigramme, avec repli)
  lin       une matrice d×d appliquée à l'entrée du bloc
  lin+trig  matrice + table trigramme sur le reste

Usage : python evaluer.py MODELE TRACES_DIR [nb_seq_test=40]
"""
import json, os, sys, time

import numpy as np
import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(__file__))
from analyser import Cascade, cles_ngrammes, ridge  # noqa: E402

COUCHES = [0, 3, 7, 11, 17, 23]


class Substitut:
    def __init__(self, d, l, genre):
        ids = np.load(f"{d}/train/ids.npy")
        Y = np.load(f"{d}/train/Y{l}.npy", mmap_mode="r")
        mu = np.asarray(Y, np.float32).mean(0) if genre != "lin+trig" else None
        self.lin, self.cascade = None, None
        cles = cles_ngrammes(ids)
        if genre.startswith("lin"):
            X = np.load(f"{d}/train/X{l}.npy", mmap_mode="r")
            self.lin = ridge(X, Y)
        if genre == "moyenne":
            self.mu = mu
        elif genre == "trig":
            self.cascade = Cascade(cles, Y, mu, 3)
        elif genre == "lin+trig":
            R = np.empty(Y.shape, np.float16)
            for a in range(0, len(Y), 32768):
                R[a:a + 32768] = np.asarray(Y[a:a + 32768], np.float32) - self.lin(X[a:a + 32768])
            self.cascade = Cascade(cles, R, np.zeros(Y.shape[1], np.float32), 3)
            del R
        self.genre = genre

    def __call__(self, ids, X):
        B, T, D = X.shape
        if self.genre == "moyenne":
            p = np.broadcast_to(self.mu, (B * T, D)).copy()
        else:
            p = np.zeros((B * T, D), np.float32)
            if self.lin is not None:
                p += self.lin(X.reshape(-1, D).numpy())
            if self.cascade is not None:
                p += self.cascade.predire(cles_ngrammes(ids))
        return torch.from_numpy(p).view(B, T, D)


def perplexite(m, seqs, substituts):
    crochets, courant = [], {}
    for l, s in substituts.items():
        def h(mod, args, out, s=s):
            return s(courant["ids"], args[0])
        crochets.append(m.model.layers[l].block_sparse_moe.register_forward_hook(h))
    pertes = []
    with torch.no_grad():
        for i in range(0, len(seqs), 4):
            x = torch.from_numpy(seqs[i:i + 4])
            courant["ids"] = seqs[i:i + 4]
            pertes.append(m(x, labels=x).loss.item())
    for c in crochets:
        c.remove()
    return float(np.exp(np.mean(pertes)))


def main():
    modele, d = sys.argv[1:3]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    torch.set_num_threads(os.cpu_count())
    m = AutoModelForCausalLM.from_pretrained(modele, dtype=torch.float32).eval()
    seqs = np.load(f"{d}/test/ids.npy")[:n]
    res = {"base": perplexite(m, seqs, {})}
    print("référence (modèle intact) :", round(res["base"], 3), flush=True)
    for genre in ("moyenne", "trig", "lin", "lin+trig"):
        for l in COUCHES:
            t0 = time.time()
            s = Substitut(d, l, genre)
            res[f"{genre}@{l}"] = perplexite(m, seqs, {l: s})
            print(f"{genre:9s} couche {l:2d} : ppl {res[f'{genre}@{l}']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
            del s
    # Les 6 couches remplacées en même temps, avec chaque substitut.
    for genre in ("trig", "lin", "lin+trig"):
        subs = {l: Substitut(d, l, genre) for l in COUCHES}
        res[f"{genre}@6couches"] = perplexite(m, seqs, subs)
        print(f"{genre:9s} 6 couches : ppl {res[f'{genre}@6couches']:.3f}", flush=True)
        del subs
    json.dump(res, open(f"{d}/perplexites.json", "w"), indent=1)


if __name__ == "__main__":
    main()
