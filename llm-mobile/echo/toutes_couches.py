"""Étape 3 d'ÉCHO : quelle part du modèle peut-on convertir en tables ?

1. Pour CHAQUE couche (0 à 23), on remplace son bloc d'experts seul par :
     moyenne   (= bloc supprimé, sert de borne)
     trig      table n-gramme (token -> bigramme -> trigramme)
     lin+trig  matrice d×d + table n-gramme sur le reste
   Tables compilées par moyenne (sans calibration), TOUTES les clés gardées,
   valeurs stockées en 4 bits (une échelle par ligne), comme sur le téléphone.
   Perplexité mesurée sur un jeu de SÉLECTION (séquences test 32-63).
2. Courbe : on convertit les couches une à une, de la moins coûteuse à la plus
   coûteuse (avec le meilleur substitut de chacune), et on mesure la perplexité
   sur un jeu de RAPPORT distinct (séquences test 0-31).

Usage : python toutes_couches.py MODELE TRACES_DIR
"""
import json, os, sys, time

import numpy as np
import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(__file__))
from analyser import Cascade, cles_ngrammes, ridge  # noqa: E402

MORCEAU = 32768


class TableQ4:
    """Cascade n-gramme dont les valeurs sont stockées en 4 bits (2 par octet)."""

    def __init__(self, cascade, n_exc=0):
        """n_exc : nombre de colonnes « géantes » (activations massives) gardées en fp16."""
        self.racine = cascade.racine
        self.niveaux = []
        self.exc = []
        for t in cascade.tables:
            v = torch.from_numpy(t.val.astype(np.float32))
            if n_exc:
                cols = np.sort(v.abs().amax(0).topk(n_exc).indices.numpy())
                self.exc.append((cols, v[:, cols].half().numpy()))
                v[:, cols] = 0
            echelle = v.abs().amax(1, keepdim=True).clamp(min=1e-8) / 7
            q = ((v / echelle).round().clamp(-7, 7) + 8).to(torch.uint8)
            paquet = (q[:, 0::2] | (q[:, 1::2] << 4)).numpy()
            self.niveaux.append((t.cles, paquet, echelle.half().numpy()))

    def octets(self):
        return sum(c.nbytes + p.nbytes + e.nbytes for c, p, e in self.niveaux) + sum(v.nbytes for _, v in self.exc)

    def predire(self, cles):
        out = np.broadcast_to(self.racine, (len(cles[0]), len(self.racine))).copy()
        for n, ((c, p, e), k) in enumerate(zip(self.niveaux, cles)):
            i = np.clip(np.searchsorted(c, k), 0, len(c) - 1)
            ok = c[i] == k
            if not ok.any():
                continue
            b = p[i[ok]]
            q = np.empty((len(b), b.shape[1] * 2), np.float32)
            q[:, 0::2] = (b & 15).astype(np.float32) - 8
            q[:, 1::2] = (b >> 4).astype(np.float32) - 8
            q *= e[i[ok]].astype(np.float32)
            if self.exc:
                cols, v = self.exc[n]
                q[:, cols] = v[i[ok]].astype(np.float32)
            out[ok] = q
        return out


class Substitut:
    def __init__(self, genre, mu=None, lin=None, table=None):
        self.genre, self.mu, self.lin, self.table = genre, mu, lin, table

    def __call__(self, ids, X):
        B, T, D = X.shape
        if self.genre == "moyenne":
            p = np.broadcast_to(self.mu, (B * T, D)).copy()
        else:
            p = self.table.predire(cles_ngrammes(ids))
            if self.lin is not None:
                p += self.lin(X.float().reshape(-1, D).numpy())
        return torch.from_numpy(p).view(B, T, D).to(X.dtype)


def compiler(d, l):
    ids = np.load(f"{d}/train/ids.npy")
    X = np.load(f"{d}/train/X{l}.npy", mmap_mode="r")
    Y = np.load(f"{d}/train/Y{l}.npy", mmap_mode="r")
    mu = np.zeros(Y.shape[1], np.float64)
    for a in range(0, len(Y), MORCEAU):
        mu += np.asarray(Y[a:a + MORCEAU], np.float64).sum(0)
    mu = (mu / len(Y)).astype(np.float32)
    cles = cles_ngrammes(ids)
    trig = TableQ4(Cascade(cles, Y, mu, 3))
    lin = ridge(X, Y)
    R = np.empty(Y.shape, np.float16)
    for a in range(0, len(Y), MORCEAU):
        R[a:a + MORCEAU] = np.asarray(Y[a:a + MORCEAU], np.float32) - lin(X[a:a + MORCEAU])
    lintrig = TableQ4(Cascade(cles, R, np.zeros_like(mu), 3))
    del R
    return {"moyenne": Substitut("moyenne", mu=mu),
            "trig": Substitut("trig", table=trig),
            "lin+trig": Substitut("lin+trig", lin=lin, table=lintrig)}


def perplexite(m, seqs, substituts):
    courant = {}
    sauvegarde = {}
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
    torch.set_num_threads(os.cpu_count())
    m = AutoModelForCausalLM.from_pretrained(modele, dtype=torch.bfloat16).eval()
    test = np.load(f"{d}/test/ids.npy")
    selection, rapport = test[32:64], test[:32]
    sortie = f"{d}/toutes_couches.json"
    res = json.load(open(sortie)) if os.path.exists(sortie) else {}
    res.setdefault("base_selection", perplexite(m, selection, {}))
    res.setdefault("base_rapport", perplexite(m, rapport, {}))
    res.setdefault("couches", {})
    print(f"intact : sélection {res['base_selection']:.3f}, rapport {res['base_rapport']:.3f}", flush=True)
    meilleurs = {}
    for l in range(m.config.num_hidden_layers):
        t0 = time.time()
        subs = compiler(d, l)
        cle = str(l)
        if cle not in res["couches"]:
            res["couches"][cle] = {g: perplexite(m, selection, {l: s}) for g, s in subs.items()}
            res["couches"][cle]["octets_table_trig"] = subs["trig"].table.octets()
            json.dump(res, open(sortie, "w"), indent=1)
        r = res["couches"][cle]
        meilleur = min(("trig", "lin+trig"), key=lambda g: r[g])
        meilleurs[l] = (r[meilleur], meilleur, subs[meilleur])
        print(f"couche {l:2d} : supprimée {r['moyenne']:8.3f} | trig {r['trig']:.3f} | "
              f"lin+trig {r['lin+trig']:.3f} -> {meilleur}  ({time.time() - t0:.0f}s)", flush=True)
        del subs

    ordre = sorted(meilleurs, key=lambda l: meilleurs[l][0])
    courbe, actifs = [], {}
    for n, l in enumerate(ordre, 1):
        actifs[l] = meilleurs[l][2]
        p = perplexite(m, rapport, actifs)
        courbe.append({"nb_couches": n, "couche_ajoutee": l, "substitut": meilleurs[l][1], "ppl": p})
        print(f"{n:2d} couches converties (+ couche {l:2d}, {meilleurs[l][1]}) : perplexité {p:.3f}", flush=True)
        res["courbe"] = courbe
        json.dump(res, open(sortie, "w"), indent=1)


if __name__ == "__main__":
    main()
