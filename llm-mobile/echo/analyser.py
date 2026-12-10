"""Hypothèse fondatrice d'ÉCHO : la sortie d'un bloc d'experts est-elle
prévisible par une table indexée par une clé bon marché ?

Pour chaque couche enregistrée, on « compile » sur train des substituts, puis on
mesure sur test (documents jamais vus) la part de variance expliquée R² :

  token        table[token courant]
  bigramme     table[2 derniers tokens]      (repli sur token si clé rare)
  trigramme    table[3 derniers tokens]      (repli sur bigramme puis token)
  vq256/vq2048 table[code k-means de l'entrée du bloc]
  tok×vq64     table[token, code k-means 64] (repli sur token)
  linéaire     une seule matrice d×d (2 % des poids du bloc), sans table
  lin+trig     linéaire, puis table trigramme sur le reste

Usage : python analyser.py TRACES_DIR [couches...]
"""
import json, sys, time

import numpy as np
import torch

V = 49153          # taille du vocabulaire + 1 (sentinelle « début de séquence »)
LISSAGE = 2.0      # poids du parent dans le lissage hiérarchique des moyennes


def cles_ngrammes(ids):
    """ids (n_seq, T) -> clés uni/bi/tri-grammes aplaties (int64)."""
    prev = np.full_like(ids, V - 1)
    prev[:, 1:] = ids[:, :-1]
    prev2 = np.full_like(ids, V - 1)
    prev2[:, 2:] = ids[:, :-2]
    uni = ids.reshape(-1)
    bi = (prev * V + ids).reshape(-1)
    tri = ((prev2 * V + prev) * V + ids).reshape(-1)
    return uni, bi, tri


class Table:
    """Moyenne de Y par clé, lissée vers la prédiction du niveau parent."""

    def __init__(self, cles, Y, parent_pred):
        ordre = np.argsort(cles, kind="stable")
        c = cles[ordre]
        self.cles, debut, self.n = np.unique(c, return_index=True, return_counts=True)
        somme = np.add.reduceat(Y[ordre], debut, axis=0)
        somme_parent = np.add.reduceat(parent_pred[ordre], debut, axis=0)
        n = self.n[:, None].astype(np.float32)
        # moyenne lissée : (somme + k * moyenne_parent) / (n + k)
        self.val = (somme + LISSAGE * somme_parent / n) / (n + LISSAGE)
        self.val = self.val.astype(np.float32)

    def predire(self, cles, parent_pred):
        i = np.searchsorted(self.cles, cles)
        i = np.clip(i, 0, len(self.cles) - 1)
        trouve = self.cles[i] == cles
        out = parent_pred.copy()
        out[trouve] = self.val[i[trouve]]
        return out, trouve.mean()


def kmeans(X, k, iters=10, graine=0):
    g = torch.Generator().manual_seed(graine)
    Xt = torch.from_numpy(X)
    C = Xt[torch.randperm(len(Xt), generator=g)[:k]].clone()
    for _ in range(iters):
        a = assigner(Xt, C)
        somme = torch.zeros_like(C).index_add_(0, a, Xt)
        n = torch.bincount(a, minlength=k).float()[:, None]
        vide = n[:, 0] == 0
        C = torch.where(vide[:, None], C, somme / n.clamp(min=1))
    return C


def assigner(Xt, C, lot=65536):
    out = []
    c2 = (C * C).sum(1)
    for i in range(0, len(Xt), lot):
        x = Xt[i:i + lot]
        out.append((c2[None, :] - 2 * x @ C.T).argmin(1))
    return torch.cat(out)


def ridge(X, Y, lam=1.0):
    Xb = np.hstack([X, np.ones((len(X), 1), np.float32)])
    A = Xb.T @ Xb + lam * np.eye(Xb.shape[1], dtype=np.float32)
    W = np.linalg.solve(A, Xb.T @ Y)
    return lambda Z: np.hstack([Z, np.ones((len(Z), 1), np.float32)]) @ W


def r2(Y, P, moyenne):
    return 1 - ((Y - P) ** 2).sum() / ((Y - moyenne) ** 2).sum()


def table_ngram(cles_tr, cles_te, Ytr, base_tr, base_te):
    """Cascade token -> bigramme -> trigramme ; renvoie les prédictions test."""
    preds, couverture = {}, {}
    p_tr, p_te = base_tr, base_te
    for nom, ktr, kte in zip(("token", "bigramme", "trigramme"), cles_tr, cles_te):
        t = Table(ktr, Ytr, p_tr)
        p_tr, _ = t.predire(ktr, p_tr)
        p_te, cov = t.predire(kte, p_te)
        preds[nom], couverture[nom] = p_te, cov
    return preds, couverture


def analyser_couche(d, l):
    t0 = time.time()
    ids_tr, ids_te = np.load(f"{d}/train/ids.npy"), np.load(f"{d}/test/ids.npy")
    Xtr = np.load(f"{d}/train/X{l}.npy").astype(np.float32)
    Ytr = np.load(f"{d}/train/Y{l}.npy").astype(np.float32)
    Xte = np.load(f"{d}/test/X{l}.npy").astype(np.float32)
    Yte = np.load(f"{d}/test/Y{l}.npy").astype(np.float32)
    mu = Ytr.mean(0)
    k_tr, k_te = cles_ngrammes(ids_tr), cles_ngrammes(ids_te)
    res = {"couche": l}

    base_tr = np.broadcast_to(mu, Ytr.shape).copy()
    base_te = np.broadcast_to(mu, Yte.shape).copy()
    preds, cov = table_ngram(k_tr, k_te, Ytr, base_tr, base_te)
    for nom, p in preds.items():
        res[nom] = r2(Yte, p, mu)
        res[f"couverture_{nom}"] = float(cov[nom])

    Xtr_t, Xte_t = torch.from_numpy(Xtr), torch.from_numpy(Xte)
    for k in (256, 2048):
        C = kmeans(Xtr, k)
        a_tr, a_te = assigner(Xtr_t, C).numpy(), assigner(Xte_t, C).numpy()
        t = Table(a_tr.astype(np.int64), Ytr, base_tr)
        res[f"vq{k}"] = r2(Yte, t.predire(a_te.astype(np.int64), base_te)[0], mu)

    C = kmeans(Xtr, 64)
    a_tr, a_te = assigner(Xtr_t, C).numpy(), assigner(Xte_t, C).numpy()
    t_tok = Table(k_tr[0], Ytr, base_tr)
    p_tr, _ = t_tok.predire(k_tr[0], base_tr)
    p_te, _ = t_tok.predire(k_te[0], base_te)
    t = Table(k_tr[0] * 64 + a_tr, Ytr, p_tr)
    res["tok×vq64"] = r2(Yte, t.predire(k_te[0] * 64 + a_te, p_te)[0], mu)

    lin = ridge(Xtr, Ytr)
    l_tr, l_te = lin(Xtr), lin(Xte)
    res["linéaire"] = r2(Yte, l_te, mu)
    preds, _ = table_ngram(k_tr, k_te, Ytr, l_tr, l_te)
    res["lin+trig"] = r2(Yte, preds["trigramme"], mu)
    res["secondes"] = round(time.time() - t0)
    return res


if __name__ == "__main__":
    d = sys.argv[1]
    couches = [int(c) for c in sys.argv[2:]] or [0, 3, 7, 11, 17, 23]
    torch.set_num_threads(4)
    tous = []
    for l in couches:
        r = analyser_couche(d, l)
        tous.append(r)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()},
                         ensure_ascii=False), flush=True)
    json.dump(tous, open(f"{d}/r2.json", "w"), indent=1, default=float)
