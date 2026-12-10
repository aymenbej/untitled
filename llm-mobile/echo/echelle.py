"""Test d'échelle : la table « 1 expert + table » s'améliore-t-elle avec plus de données ?

Pour quelques couches, on compile la table résiduelle (k=1) avec 12,5 / 25 / 50 / 100 %
des séquences d'entraînement et on mesure la perplexité (jeu de sélection, une seule
couche remplacée). Si la perte baisse régulièrement quand les données doublent, la
compilation massive (milliards de tokens) est la voie pour fermer l'écart.

Usage : python echelle.py MODELE TRACES_DIR [couches=3,10,18] [genre=trig]
"""
import json, os, sys, time

import numpy as np
import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(__file__))
from analyser import Cascade, cles_ngrammes  # noqa: E402
from toutes_couches import TableQ4  # noqa: E402
from hybride import MORCEAU, Hybride, cles_routage, experts_k, perplexite, routage  # noqa: E402

FRACTIONS = (0.125, 0.25, 0.5, 1.0)


def residu(m, d, l, k):
    moe = m.model.layers[l].block_sparse_moe
    X = np.load(f"{d}/train/X{l}.npy", mmap_mode="r")
    Y = np.load(f"{d}/train/Y{l}.npy", mmap_mode="r")
    idx, w = routage(moe, X)
    R = np.empty(Y.shape, np.float16)
    with torch.no_grad():
        for a in range(0, len(X), MORCEAU):
            x = torch.from_numpy(np.asarray(X[a:a + MORCEAU], np.float32)).to(moe.router.weight.dtype)
            part = experts_k(moe, x, torch.from_numpy(idx[a:a + MORCEAU]), torch.from_numpy(w[a:a + MORCEAU]), k)
            R[a:a + MORCEAU] = np.asarray(Y[a:a + MORCEAU], np.float32) - part.float().numpy()
    return R, idx


def main():
    modele, d = sys.argv[1:3]
    couches = [int(c) for c in (sys.argv[3] if len(sys.argv) > 3 else "3,10,18").split(",")]
    genre = sys.argv[4] if len(sys.argv) > 4 else "trig"
    k = 1
    torch.set_num_threads(os.cpu_count())
    m = AutoModelForCausalLM.from_pretrained(modele, dtype=torch.bfloat16).eval()
    selection = np.load(f"{d}/test/ids.npy")[32:64]
    ids = np.load(f"{d}/train/ids.npy")
    n_seq, T = ids.shape
    rng = np.random.default_rng(0)
    ordre = rng.permutation(n_seq)          # sous-ensembles emboîtés, mélange wiki/code
    sortie = f"{d}/echelle.json"
    res = json.load(open(sortie)) if os.path.exists(sortie) else {}
    for l in couches:
        moe = m.model.layers[l].block_sparse_moe
        R, idx = residu(m, d, l, k)
        zero = np.zeros(R.shape[1], np.float32)
        for f in FRACTIONS:
            cle = f"{l}_{genre}_{f}"
            if cle in res:
                continue
            t0 = time.time()
            seqs = np.sort(ordre[:int(round(f * n_seq))])
            lignes = (seqs[:, None] * T + np.arange(T)[None]).reshape(-1)
            sous_ids = ids[seqs]
            cles = cles_ngrammes(sous_ids) if genre == "trig" else cles_routage(sous_ids, idx[lignes], k)
            table = TableQ4(Cascade(cles, R[lignes], zero, 3))
            p = perplexite(m, selection, {l: Hybride(moe, k, genre, table)})
            res[cle] = {"couche": l, "fraction": f, "tokens": int(len(lignes)), "ppl": p}
            json.dump(res, open(sortie, "w"), indent=1)
            print(f"couche {l:2d} {genre} {f * 100:5.1f} % ({len(lignes):,} tokens) : perplexité {p:.3f}"
                  f"  ({time.time() - t0:.0f}s)", flush=True)
            del table
        del R


if __name__ == "__main__":
    main()
