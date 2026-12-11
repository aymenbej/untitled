"""Étape 8 d'ÉCHO : le « recyclage » — cache d'experts lus + table par expert.

Proposé par l'agent « invention », soutenu par la veille (routage favorisant le cache, Qualcomm
2412.00099) et l'agent systèmes (le vrai levier est la localité du routage).

Pour chaque couche convertie, on garde en RAM les C derniers experts lus (LRU, par séquence).
Pour un token, parmi les 8 experts choisis par le routeur :
  - ceux qui sont en cache sont calculés exactement (aucune lecture flash) ;
  - le top-1 est lu depuis la flash s'il n'est pas en cache (1 lecture), puis mis en cache ;
  - les autres experts absents sont remplacés par leur table : T[(clé, expert)] ≈ w_e·E_e(x).
Un défaut de cache ne coûte donc pas de lecture, seulement un peu de qualité.
C=0 : témoin « 1 expert lu + tables par expert » (équivalent de l'étape 5b).

Variante « routage favorisant le cache » : bonus λ sur les logits du routeur des experts en cache
(sélection seulement ; les poids restent la softmax des logits d'origine des experts choisis).

Tables par expert : expert -> (token, expert) [-> (bigramme, expert)], 4 bits + 16 colonnes fp16.

Usage : python recyclage.py MODELE TRACES_DIR
  (env : COUCHES, N_TRAIN_SEQ=320, NIV=2, VARIANTES="0:0,2:0,4:0,8:0,2:1,4:1,2:2,4:2" = C:λ)
"""
import json, os, sys, time
from collections import OrderedDict

import numpy as np
import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(__file__))
from analyser import V, Cascade  # noqa: E402
from toutes_couches import TableQ4  # noqa: E402
from hybride import MORCEAU, perplexite, routage  # noqa: E402

NE, TOPK = 32, 8
COUCHES = [int(c) for c in os.environ.get("COUCHES", "4,5,6,7,8,9,10,11,12,13,14,16").split(",")]
N_TRAIN_SEQ = int(os.environ.get("N_TRAIN_SEQ", 320))
NIV = int(os.environ.get("NIV", 2))
QBITS = int(os.environ.get("QBITS", 4))
PUR = os.environ.get("PUR", "0") == "1"
TAU = float(os.environ.get("TAU", 0))     # mode pur : un expert absent du cache de poids < TAU est sauté (pas lu)   # 1 : aucun expert remplacé ; on lit chaque expert choisi absent du cache          # 4 : TableQ4 ; 16 : valeurs fp16 (diagnostic)


class TableF16:
    """Même interface que TableQ4, valeurs gardées en fp16 (sans quantification 4 bits)."""

    def __init__(self, cascade):
        self.c = cascade

    def octets(self):
        return sum(t.cles.nbytes + t.val.nbytes for t in self.c.tables)

    def predire(self, cles):
        return self.c.predire(cles)
VARIANTES = [tuple(float(a) for a in v.split(":"))
             for v in os.environ.get("VARIANTES", "0:0,2:0,4:0,8:0,2:1,4:1,2:2,4:2").split(",")]


def cles_slots(ids, idx):
    """ids (n_seq, T), idx (n_seq*T, 8) -> clés par (position, slot), aplaties en n*8."""
    tok = ids.reshape(-1).astype(np.int64)
    prev = np.full_like(ids, V - 1)
    prev[:, 1:] = ids[:, :-1]
    prev = prev.reshape(-1).astype(np.int64)
    e = idx.astype(np.int64)
    k1 = e
    k2 = tok[:, None] * NE + e
    k3 = (prev[:, None] * V + tok[:, None]) * NE + e
    return tuple(k.reshape(-1) for k in (k1, k2, k3))


def compiler(m, d, l):
    moe = m.model.layers[l].block_sparse_moe
    ids = np.load(f"{d}/train/ids.npy")[:N_TRAIN_SEQ]
    n = ids.size
    X = np.load(f"{d}/train/X{l}.npy", mmap_mode="r")[:n]
    idx, w = routage(moe, X)
    Ys = np.empty((n, TOPK, X.shape[1]), np.float16)
    with torch.no_grad():
        for a in range(0, n, MORCEAU):
            x = torch.from_numpy(np.asarray(X[a:a + MORCEAU], np.float32)).to(moe.router.weight.dtype)
            ii, ww = torch.from_numpy(idx[a:a + MORCEAU]), torch.from_numpy(w[a:a + MORCEAU]).to(x.dtype)
            for j in range(TOPK):
                Ys[a:a + MORCEAU, j] = moe.experts(x, ii[:, j:j + 1].contiguous(),
                                                   ww[:, j:j + 1].contiguous()).float().numpy()
    Ys = Ys.reshape(n * TOPK, -1)
    casc = Cascade(cles_slots(ids, idx), Ys, np.zeros(Ys.shape[1], np.float32), NIV)
    table = TableQ4(casc, 16) if QBITS == 4 else TableF16(casc)
    del Ys
    return table


class Recyclage:
    def __init__(self, moe, table):
        self.moe, self.table = moe, table
        self.C, self.lam = 0, 0.0
        self.reset()

    def reset(self):
        self.n_tok = self.lectures = self.exacts = 0

    def __call__(self, ids, x):
        B, T, D = x.shape
        h = x.reshape(-1, D)
        logits = torch.nn.functional.linear(h, self.moe.router.weight).float()
        lg = logits.numpy().reshape(B, T, NE)
        idx = np.empty((B, T, TOPK), np.int64)
        exact = np.zeros((B, T, TOPK), bool)
        C, lam = int(self.C), self.lam
        for b in range(B):
            cache = OrderedDict()
            for t in range(T):
                l = lg[b, t]
                if lam and cache:
                    l = l.copy()
                    l[list(cache)] += lam
                ch = np.argpartition(-l, TOPK)[:TOPK]
                ch = ch[np.argsort(-l[ch])]
                idx[b, t] = ch
                inc = np.fromiter((e in cache for e in ch), bool, TOPK)
                if PUR:
                    garde = np.ones(TOPK, bool)
                    if TAU:
                        lw = lg[b, t, ch]
                        ww = np.exp(lw - lw.max())
                        ww /= ww.sum()
                        garde = inc | (ww >= TAU)
                        garde[0] = True
                    self.lectures += int((~inc & garde).sum())
                    inc = garde
                elif not inc[0]:
                    self.lectures += 1
                    inc[0] = True
                exact[b, t] = inc
                for e in ch[inc]:
                    cache[e] = None
                    cache.move_to_end(e)
                while len(cache) > C:
                    cache.popitem(last=False)
        idx_t = torch.from_numpy(idx.reshape(-1, TOPK))
        w = torch.softmax(torch.gather(logits, 1, idx_t), -1)          # poids : logits d'origine
        ex = torch.from_numpy(exact.reshape(-1, TOPK))
        if PUR and TAU:                                                # experts sautés : renormalisation
            w = w * ex
            w = w / w.sum(1, keepdim=True)
        out = self.moe.experts(h, idx_t, (w * ex).to(h.dtype)).float()
        manque = np.nonzero(~exact.reshape(-1))[0]
        if len(manque) and not PUR:
            cles = tuple(k[manque] for k in cles_slots(ids, idx.reshape(-1, TOPK)))
            pred = torch.from_numpy(self.table.predire(cles[:NIV]))
            out.index_add_(0, torch.from_numpy(manque // TOPK), pred)
        self.n_tok += B * T
        self.exacts += int(exact.sum())
        return out.to(h.dtype).view(B, T, D)


def main():
    modele, d = sys.argv[1:3]
    torch.set_num_threads(os.cpu_count())
    m = AutoModelForCausalLM.from_pretrained(modele, dtype=torch.bfloat16).eval()
    rapport = np.load(f"{d}/test/ids.npy")[:32]
    sortie = f"{d}/recyclage.json"
    res = json.load(open(sortie)) if os.path.exists(sortie) else {}
    subst = {}
    for l in COUCHES:
        t0 = time.time()
        subst[l] = Recyclage(m.model.layers[l].block_sparse_moe, None if PUR else compiler(m, d, l))
        if not PUR:
            print(f"couche {l:2d} compilée : {subst[l].table.octets() / 1e6:.0f} Mo  ({time.time() - t0:.0f}s)",
                  flush=True)
    for C, lam in VARIANTES:
        cle = (f"pur_C{int(C)}_lam{lam:g}_tau{TAU:g}_{len(COUCHES)}c" if PUR
               else f"C{int(C)}_lam{lam:g}_niv{NIV}_q{QBITS}_{len(COUCHES)}c")
        if cle in res:
            continue
        for s in subst.values():
            s.C, s.lam = C, lam
            s.reset()
        p = perplexite(m, rapport, subst)
        n = sum(s.n_tok for s in subst.values())
        lect = sum(s.lectures for s in subst.values()) / n
        exa = sum(s.exacts for s in subst.values()) / n
        res[cle] = {"C": C, "lambda": lam, "ppl_rapport": p, "lectures_par_tok_couche": lect,
                    "experts_exacts_par_tok_couche": exa, "couches": COUCHES}
        json.dump(res, open(sortie, "w"), indent=1)
        print(f"C={int(C)} λ={lam:g} τ={TAU:g} : perplexité {p:.3f} | lectures/token/couche {lect:.3f} "
              f"(contre 8) | experts exacts {exa:.2f}", flush=True)


if __name__ == "__main__":
    main()
