"""Étape 4 d'ÉCHO : table + k vrais experts.

Pour chaque token, le routeur choisit 8 experts (sur 32). On ne calcule que les
k plus forts (k = 1 ou 2), avec leurs poids d'origine, et une table compilée
fournit le reste de la sortie du bloc :

    sortie ≈ Σ_{i ≤ k} w_i · Expert_i(x)  +  table[clé]

Variantes mesurées pour chaque couche (perplexité, jeu de sélection) :
  k{k}_seul       les k experts, poids renormalisés (comme « réduire K » dans Flash-MoE)
  k{k}_trig       les k experts + table n-gramme (token -> bigramme -> trigramme)
  k{k}_rout       les k experts + table indexée par le routage :
                  token -> (token, 2e expert) -> (token, 2e, 3e expert non calculés)
Tables en 4 bits, toutes les clés. Puis courbe cumulée avec la meilleure
variante « k=1 + table » de chaque couche (jeu de rapport).

Reprise : les résultats déjà présents dans hybride.json ne sont pas recalculés.
Usage : python hybride.py MODELE TRACES_DIR [phase=couches|courbe] [k_courbe=1]
"""
import json, os, sys, time

import numpy as np
import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(__file__))
from analyser import Cascade, cles_ngrammes  # noqa: E402
from toutes_couches import TableQ4  # noqa: E402

MORCEAU = 32768
NE = 32
K2_COUCHES = {1, 5, 8, 11, 14, 17, 20, 22, 23}   # k=2 testé sur un échantillon de couches


def routage(moe, X):
    """Indices (n, 8) et poids (n, 8) du routeur, par morceaux."""
    idx, w = [], []
    with torch.no_grad():
        for a in range(0, len(X), MORCEAU):
            x = torch.from_numpy(np.asarray(X[a:a + MORCEAU], np.float32)).to(moe.router.weight.dtype)
            _, ww, ii = moe.router(x)
            idx.append(ii.numpy())
            w.append(ww.float().numpy())
    return np.concatenate(idx), np.concatenate(w)


def experts_k(moe, x, idx, w, k):
    """Σ des k premiers experts (poids d'origine) pour un lot x (torch)."""
    return moe.experts(x, idx[:, :k], w[:, :k].to(x.dtype))


def cles_routage(ids, idx, k):
    """token -> (token, expert k+1) -> (token, experts k+1 et k+2)."""
    tok = ids.reshape(-1).astype(np.int64)
    e1 = idx[:, k].astype(np.int64)
    e2 = idx[:, k + 1].astype(np.int64)
    return tok, tok * NE + e1, (tok * NE + e1) * NE + e2


def compiler(m, d, l, k, genres=("trig", "rout")):
    moe = m.model.layers[l].block_sparse_moe
    ids = np.load(f"{d}/train/ids.npy")
    X = np.load(f"{d}/train/X{l}.npy", mmap_mode="r")
    Y = np.load(f"{d}/train/Y{l}.npy", mmap_mode="r")
    idx, w = routage(moe, X)
    R = np.empty(Y.shape, np.float16)
    with torch.no_grad():
        for a in range(0, len(X), MORCEAU):
            x = torch.from_numpy(np.asarray(X[a:a + MORCEAU], np.float32)).to(moe.router.weight.dtype)
            part = experts_k(moe, x, torch.from_numpy(idx[a:a + MORCEAU]), torch.from_numpy(w[a:a + MORCEAU]), k)
            R[a:a + MORCEAU] = np.asarray(Y[a:a + MORCEAU], np.float32) - part.float().numpy()
    zero = np.zeros(Y.shape[1], np.float32)
    out = {}
    if "trig" in genres:
        out["trig"] = TableQ4(Cascade(cles_ngrammes(ids), R, zero, 3))
    if "rout" in genres:
        out["rout"] = TableQ4(Cascade(cles_routage(ids, idx, k), R, zero, 3))
    del R
    return out


class Hybride:
    def __init__(self, moe, k, genre, table=None):
        self.moe, self.k, self.genre, self.table = moe, k, genre, table

    def __call__(self, ids, x):
        B, T, D = x.shape
        h = x.reshape(-1, D)
        _, w, idx = self.moe.router(h)
        if self.genre == "seul":
            ww = torch.softmax(torch.log(w[:, :self.k].float().clamp(min=1e-9)), -1).to(h.dtype)
            return self.moe.experts(h, idx[:, :self.k], ww).view(B, T, D)
        out = experts_k(self.moe, h, idx, w, self.k).float()
        cles = cles_ngrammes(ids) if self.genre == "trig" else cles_routage(ids, idx.numpy(), self.k)
        out += torch.from_numpy(self.table.predire(cles))
        return out.to(h.dtype).view(B, T, D)


def perplexite(m, seqs, substituts):
    courant, sauvegarde = {}, {}
    for l, s in substituts.items():
        moe = m.model.layers[l].block_sparse_moe
        sauvegarde[l] = moe.forward
        moe.forward = (lambda x, s=s: s(courant["ids"], x))
    pertes = []
    try:
        with torch.no_grad():
            for i in range(0, len(seqs), 4):
                courant["ids"] = seqs[i:i + 4]
                x = torch.from_numpy(seqs[i:i + 4])
                pertes.append(m(x, labels=x).loss.float().item())
    finally:
        for l, f in sauvegarde.items():
            m.model.layers[l].block_sparse_moe.forward = f
    return float(np.exp(np.mean(pertes)))


def main():
    modele, d = sys.argv[1:3]
    phase = sys.argv[3] if len(sys.argv) > 3 else "couches"
    k_courbe = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    torch.set_num_threads(os.cpu_count())
    m = AutoModelForCausalLM.from_pretrained(modele, dtype=torch.bfloat16).eval()
    test = np.load(f"{d}/test/ids.npy")
    selection, rapport = test[32:64], test[:32]
    sortie = f"{d}/hybride.json"
    res = json.load(open(sortie)) if os.path.exists(sortie) else {"couches": {}}
    n_couches = m.config.num_hidden_layers

    if phase == "couches":
        for l in range(n_couches):
            if str(l) in res["couches"]:
                continue
            t0 = time.time()
            moe = m.model.layers[l].block_sparse_moe
            r = {}
            for k in ((1, 2) if l in K2_COUCHES else (1,)):
                r[f"k{k}_seul"] = perplexite(m, selection, {l: Hybride(moe, k, "seul")})
                tables = compiler(m, d, l, k)
                for g in ("trig", "rout"):
                    r[f"k{k}_{g}"] = perplexite(m, selection, {l: Hybride(moe, k, g, tables[g])})
                del tables
            res["couches"][str(l)] = r
            json.dump(res, open(sortie, "w"), indent=1)
            print(f"couche {l:2d} : " + " | ".join(f"{g} {v:.3f}" for g, v in r.items())
                  + f"  ({time.time() - t0:.0f}s)", flush=True)

    if phase == "courbe":
        cle_courbe = f"courbe_k{k_courbe}"
        r = res["couches"]
        meilleur = {int(l): min((f"k{k_courbe}_trig", f"k{k_courbe}_rout"), key=lambda g: v[g])
                    for l, v in r.items() if f"k{k_courbe}_trig" in v}
        ordre = sorted(meilleur, key=lambda l: r[str(l)][meilleur[l]])
        courbe = res.get(cle_courbe, [])
        actifs = {}
        for n, l in enumerate(ordre, 1):
            moe = m.model.layers[l].block_sparse_moe
            g = meilleur[l].split("_")[1]
            actifs[l] = Hybride(moe, k_courbe, g, compiler(m, d, l, k_courbe, (g,))[g])
            if n <= len(courbe):
                continue
            p = perplexite(m, rapport, actifs)
            courbe.append({"nb_couches": n, "couche_ajoutee": l, "substitut": meilleur[l], "ppl": p})
            res[cle_courbe] = courbe
            json.dump(res, open(sortie, "w"), indent=1)
            print(f"{n:2d} couches en k={k_courbe}+table (+ couche {l:2d}, {meilleur[l]}) : perplexité {p:.3f}", flush=True)


if __name__ == "__main__":
    main()
