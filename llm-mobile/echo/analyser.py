"""Hypothèse fondatrice d'ÉCHO : la sortie d'un bloc d'experts est-elle
prévisible par une table indexée par une clé bon marché ?

Pour chaque couche enregistrée, on « compile » des substituts sur train, puis on
mesure sur test (documents jamais vus) la part de variance expliquée R² :

  token / bigramme / trigramme  table[n derniers tokens], avec repli sur le
                                n-gramme plus court quand la clé est inconnue
  vq256 / vq2048                table[code k-means de l'entrée du bloc]
  tok×vq64                      table[token, code k-means 64]
  linéaire                      une matrice d×d (2 % des poids du bloc)
  lin+trig                      matrice, puis table trigramme sur le reste

Usage : python analyser.py TRACES_DIR [couches...]
"""
import json, sys, time

import numpy as np
import torch

V = 49153          # vocabulaire + 1 (sentinelle « avant le début de la séquence »)
LISSAGE = 2.0      # poids du parent dans la moyenne lissée d'une clé
MORCEAU = 32768


def cles_ngrammes(ids):
    """ids (n_seq, T) -> clés (uni, bi, tri) aplaties, int64."""
    prev = np.full_like(ids, V - 1)
    prev[:, 1:] = ids[:, :-1]
    prev2 = np.full_like(ids, V - 1)
    prev2[:, 2:] = ids[:, :-2]
    return (ids.reshape(-1), (prev * V + ids).reshape(-1),
            ((prev2 * V + prev) * V + ids).reshape(-1))


def sommes_par_cle(cles, Y):
    """Somme de Y (float16 ou 32, n×d) par clé, sans recopier Y en entier."""
    uniq, inv, n = np.unique(cles, return_inverse=True, return_counts=True)
    S = torch.zeros(len(uniq), Y.shape[1])
    inv_t = torch.from_numpy(inv)
    for a in range(0, len(Y), MORCEAU):
        S.index_add_(0, inv_t[a:a + MORCEAU], torch.from_numpy(np.asarray(Y[a:a + MORCEAU], np.float32)))
    return uniq, inv, n, S


class Table:
    """Valeur par clé = moyenne lissée vers la valeur du parent de la clé."""

    def __init__(self, cles, Y, valeur_parent):
        """valeur_parent(indices_tokens) -> valeur du parent pour ces tokens."""
        self.cles, inv, n, S = sommes_par_cle(cles, Y)
        premier = np.zeros(len(self.cles), np.int64)
        premier[inv[::-1]] = np.arange(len(inv))[::-1]   # un token représentant par clé
        parent = torch.from_numpy(valeur_parent(premier))
        nn_ = torch.from_numpy(n.astype(np.float32))[:, None]
        self.val = ((S + LISSAGE * parent) / (nn_ + LISSAGE)).half().numpy()
        self.n = n

    def chercher(self, cles):
        i = np.clip(np.searchsorted(self.cles, cles), 0, len(self.cles) - 1)
        return i, self.cles[i] == cles


class Cascade:
    """Racine (vecteur constant) -> token -> bigramme -> trigramme."""

    def __init__(self, cles_train, Y, racine, niveaux=3):
        self.racine = racine.astype(np.float32)
        self.tables = []
        for k in cles_train[:niveaux]:
            precedente = list(self.tables)

            def parent(idx, precedente=precedente):
                return self._predire([c[idx] for c in cles_train[:len(precedente)]], precedente)
            self.tables.append(Table(k, Y, parent))

    def _predire(self, cles, tables):
        out = np.broadcast_to(self.racine, (len(cles[0]) if cles else 1, len(self.racine))).copy() \
            if cles else self.racine[None].copy()
        for t, k in zip(tables, cles):
            i, ok = t.chercher(k)
            out[ok] = t.val[i[ok]]
        return out

    def predire(self, cles):
        return self._predire(list(cles[:len(self.tables)]), self.tables)

    def couverture(self, cles):
        return [float(t.chercher(k)[1].mean()) for t, k in zip(self.tables, cles)]


def kmeans(X, k, iters=10, graine=0, echantillon=100_000):
    g = torch.Generator().manual_seed(graine)
    idx = torch.randperm(len(X), generator=g)[:echantillon].numpy()
    Xs = torch.from_numpy(np.asarray(X[np.sort(idx)], np.float32))
    C = Xs[torch.randperm(len(Xs), generator=g)[:k]].clone()
    for _ in range(iters):
        a = torch.from_numpy(assigner(Xs, C))
        somme = torch.zeros_like(C).index_add_(0, a, Xs)
        n = torch.bincount(a, minlength=k).float()[:, None]
        C = torch.where(n == 0, C, somme / n.clamp(min=1))
    return C


def assigner(X, C):
    out, c2 = [], (C * C).sum(1)
    for a in range(0, len(X), MORCEAU):
        x = X[a:a + MORCEAU] if torch.is_tensor(X) else torch.from_numpy(np.asarray(X[a:a + MORCEAU], np.float32))
        out.append((c2[None, :] - 2 * x @ C.T).argmin(1))
    return torch.cat(out).numpy().astype(np.int64)


def ridge(X, Y, lam=1.0):
    d = X.shape[1]
    A = torch.zeros(d + 1, d + 1, dtype=torch.float64)
    B = torch.zeros(d + 1, Y.shape[1], dtype=torch.float64)
    for a in range(0, len(X), MORCEAU):
        x = torch.from_numpy(np.asarray(X[a:a + MORCEAU], np.float32)).double()
        x = torch.cat([x, torch.ones(len(x), 1, dtype=torch.float64)], 1)
        A += x.T @ x
        B += x.T @ torch.from_numpy(np.asarray(Y[a:a + MORCEAU], np.float32)).double()
    W = torch.linalg.solve(A + lam * torch.eye(d + 1, dtype=torch.float64), B).float()

    def f(Z):
        out = np.empty((len(Z), W.shape[1]), np.float32)
        for a in range(0, len(Z), MORCEAU):
            z = torch.from_numpy(np.asarray(Z[a:a + MORCEAU], np.float32))
            out[a:a + MORCEAU] = (z @ W[:-1] + W[-1]).numpy()
        return out
    return f


def r2(Y, P, moyenne):
    Y = np.asarray(Y, np.float32)
    return float(1 - ((Y - P) ** 2).sum() / ((Y - moyenne) ** 2).sum())


def analyser_couche(d, l):
    t0 = time.time()
    ids_tr, ids_te = np.load(f"{d}/train/ids.npy"), np.load(f"{d}/test/ids.npy")
    Xtr, Ytr = np.load(f"{d}/train/X{l}.npy", mmap_mode="r"), np.load(f"{d}/train/Y{l}.npy", mmap_mode="r")
    Xte = np.load(f"{d}/test/X{l}.npy").astype(np.float32)
    Yte = np.load(f"{d}/test/Y{l}.npy").astype(np.float32)
    mu = np.zeros(Ytr.shape[1], np.float64)
    for a in range(0, len(Ytr), MORCEAU):
        mu += np.asarray(Ytr[a:a + MORCEAU], np.float64).sum(0)
    mu = (mu / len(Ytr)).astype(np.float32)
    k_tr, k_te = cles_ngrammes(ids_tr), cles_ngrammes(ids_te)
    res = {"couche": l}

    for niv, nom in ((1, "token"), (2, "bigramme"), (3, "trigramme")):
        c = Cascade(k_tr, Ytr, mu, niv)
        res[nom] = r2(Yte, c.predire(k_te), mu)
    res["couverture_test"] = [round(x, 3) for x in c.couverture(k_te)]

    for k in (256, 2048):
        C = kmeans(Xtr, k)
        a_tr, a_te = assigner(Xtr, C), assigner(Xte, C)
        t = Cascade((a_tr,), Ytr, mu, 1)
        res[f"vq{k}"] = r2(Yte, t.predire((a_te,)), mu)

    C = kmeans(Xtr, 64)
    a_tr, a_te = assigner(Xtr, C), assigner(Xte, C)
    t = Cascade((k_tr[0], k_tr[0] * 64 + a_tr), Ytr, mu, 2)
    res["tok×vq64"] = r2(Yte, t.predire((k_te[0], k_te[0] * 64 + a_te)), mu)

    lin = ridge(Xtr, Ytr)
    l_te = lin(Xte)
    res["linéaire"] = r2(Yte, l_te, mu)
    # Reste après la matrice, puis table trigramme sur ce reste (racine 0).
    Rtr = np.empty(Ytr.shape, np.float16)
    for a in range(0, len(Ytr), MORCEAU):
        Rtr[a:a + MORCEAU] = np.asarray(Ytr[a:a + MORCEAU], np.float32) - lin(Xtr[a:a + MORCEAU])
    c = Cascade(k_tr, Rtr, np.zeros_like(mu), 3)
    res["lin+trig"] = r2(Yte, l_te + c.predire(k_te), mu)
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
    json.dump(tous, open(f"{d}/r2_{'_'.join(map(str, couches))}.json", "w"), indent=1)
