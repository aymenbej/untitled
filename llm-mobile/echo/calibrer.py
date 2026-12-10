"""Étape 2 d'ÉCHO : calibrer les tables sur la prédiction finale (distillation).

Les blocs d'experts des couches COUCHES sont remplacés par
    sortie = X·W + b + table[n-gramme le plus long connu]
où W, b et les lignes de table sont ENTRAÎNABLES. Le reste du modèle est figé.
Objectif : KL(original || modifié) sur la distribution du mot suivant, toutes les
couches remplacées ensemble, pour corriger l'accumulation des erreurs.

Initialisation = compilation de l'étape 1 (matrice ridge + moyennes lissées),
en ne gardant que les n-grammes vus au moins MIN_VUS fois.

Usage : python calibrer.py MODELE TRACES_DIR [pas=640] [couches=0,3,7,11,17]
"""
import json, os, sys, time

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(__file__))
from analyser import Cascade, cles_ngrammes, ridge  # noqa: E402

MIN_VUS = 2
LOT = int(os.environ.get("LOT", 2))
N_TEST = 32


class Echo(torch.nn.Module):
    """Substitut entraînable d'un bloc d'experts."""

    def __init__(self, d, l):
        super().__init__()
        ids = np.load(f"{d}/train/ids.npy")
        X = np.load(f"{d}/train/X{l}.npy", mmap_mode="r")
        Y = np.load(f"{d}/train/Y{l}.npy", mmap_mode="r")
        lin = ridge(X, Y)
        R = np.empty(Y.shape, np.float16)
        for a in range(0, len(Y), 32768):
            R[a:a + 32768] = np.asarray(Y[a:a + 32768], np.float32) - lin(X[a:a + 32768])
        self.rms = float(np.sqrt((R[::50].astype(np.float32) ** 2).mean()))
        cas = Cascade(cles_ngrammes(ids), R, np.zeros(Y.shape[1], np.float32), 3)
        del R
        # Matrice : on reconstruit W à partir de la fonction ridge (base canonique).
        D = X.shape[1]
        b = lin(np.zeros((1, D), np.float32))[0]
        W = lin(np.eye(D, dtype=np.float32)) - b
        self.W = torch.nn.Parameter(torch.from_numpy(W))
        self.b = torch.nn.Parameter(torch.from_numpy(b))
        # Tables élaguées, concaténées en une seule matrice ; ligne 0 = « rien trouvé ».
        self.cles, self.decalage, lignes = [], [], [np.zeros((1, D), np.float32)]
        debut = 1
        for t in cas.tables:
            garder = t.n >= MIN_VUS
            self.cles.append(t.cles[garder])
            self.decalage.append(debut)
            lignes.append(t.val[garder].astype(np.float32))
            debut += int(garder.sum())
        self.table = torch.nn.Embedding(debut, D, sparse=True)
        self.table.weight.data.copy_(torch.from_numpy(np.concatenate(lignes)))
        self.nb_lignes = debut

    def indices(self, ids):
        idx = np.zeros(ids.size, np.int64)
        for k, cles, dec in zip(cles_ngrammes(ids), self.cles, self.decalage):
            i = np.clip(np.searchsorted(cles, k), 0, len(cles) - 1)
            ok = cles[i] == k
            idx[ok] = dec + i[ok]
        return torch.from_numpy(idx)

    def forward(self, X, idx):
        B, T, D = X.shape
        out = X.float().reshape(-1, D) @ self.W + self.b + self.table(idx)
        return out.view(B, T, D).to(X.dtype)


def installer(m, echos):
    """Remplace forward des blocs ; etat['actif'] bascule original / ÉCHO."""
    etat = {"actif": False, "idx": None}
    for l, e in echos.items():
        moe = m.model.layers[l].block_sparse_moe
        original = moe.forward

        def nouveau(x, original=original, e=e):
            return e(x, etat["idx"][e]) if etat["actif"] else original(x)
        moe.forward = nouveau
    return etat


def perplexite(m, seqs, etat, echos, actif):
    etat["actif"] = actif
    pertes = []
    with torch.no_grad():
        for i in range(0, len(seqs), 4):
            s = seqs[i:i + 4]
            etat["idx"] = {e: e.indices(s) for e in echos.values()}
            x = torch.from_numpy(s)
            pertes.append(m(x, labels=x).loss.float().item())
    return float(np.exp(np.mean(pertes)))


def main():
    modele, d = sys.argv[1:3]
    pas = int(sys.argv[3]) if len(sys.argv) > 3 else 640
    couches = [int(c) for c in (sys.argv[4] if len(sys.argv) > 4 else "0,3,7,11,17").split(",")]
    torch.set_num_threads(os.cpu_count())
    torch.manual_seed(0)
    m = AutoModelForCausalLM.from_pretrained(modele, dtype=torch.bfloat16).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    echos = {}
    for l in couches:
        t0 = time.time()
        echos[l] = Echo(d, l)
        print(f"couche {l} : {echos[l].nb_lignes} lignes de table, rms reste {echos[l].rms:.3f} ({time.time() - t0:.0f}s)", flush=True)
    etat = installer(m, echos)
    train = np.load(f"{d}/train/ids.npy")
    test = np.load(f"{d}/test/ids.npy")[:N_TEST]

    journal = {"couches": couches, "min_vus": MIN_VUS}
    journal["ppl_original"] = perplexite(m, test, etat, echos, False)
    journal["ppl_echo_avant"] = perplexite(m, test, etat, echos, True)
    print(f"original {journal['ppl_original']:.3f} | ÉCHO avant calibration {journal['ppl_echo_avant']:.3f}", flush=True)

    opt_dense = torch.optim.Adam([p for e in echos.values() for p in (e.W, e.b)], lr=2e-5)
    opt_table = torch.optim.SparseAdam([p for e in echos.values() for p in e.table.parameters()],
                                       lr=0.02 * np.mean([e.rms for e in echos.values()]))
    ordre = np.random.default_rng(0).permutation(len(train))
    t0, pertes, suivi = time.time(), [], []
    for step in range(pas):
        j = ordre[(step * LOT) % len(train):(step * LOT) % len(train) + LOT]
        s = train[j]
        x = torch.from_numpy(s)
        etat["actif"] = False
        with torch.no_grad():
            cible = F.log_softmax(m(x).logits.float(), -1)
        etat["actif"] = True
        etat["idx"] = {e: e.indices(s) for e in echos.values()}
        logits = m(x).logits.float()
        perte = F.kl_div(F.log_softmax(logits, -1), cible, log_target=True, reduction="batchmean") / x.shape[1]
        opt_dense.zero_grad()
        opt_table.zero_grad()
        perte.backward()
        opt_dense.step()
        opt_table.step()
        pertes.append(perte.item())
        if (step + 1) % 20 == 0:
            print(f"pas {step + 1}/{pas}  KL {np.mean(pertes[-20:]):.4f}  {time.time() - t0:.0f}s", flush=True)
        if (step + 1) % 160 == 0 or step + 1 == pas:
            p = perplexite(m, test, etat, echos, True)
            suivi.append((step + 1, p))
            print(f"  -> perplexité test ÉCHO : {p:.3f}", flush=True)
    journal["suivi_test"] = suivi
    journal["ppl_echo_apres"] = suivi[-1][1]
    journal["kl_train"] = pertes
    nom = "_".join(map(str, couches))
    json.dump(journal, open(f"{d}/calibration_{nom}.json", "w"))
    torch.save({l: e.state_dict() for l, e in echos.items()}, f"{d}/echo_{nom}.pt")
    print("terminé", json.dumps({k: v for k, v in journal.items() if k.startswith("ppl")}), flush=True)


if __name__ == "__main__":
    main()
