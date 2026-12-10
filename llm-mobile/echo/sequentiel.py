"""Étape 5 d'ÉCHO : compilation séquentielle « correctrice ».

Constat de l'étape 4 : chaque table est compilée sur les activations du modèle
INTACT, mais une fois plusieurs couches converties, chaque couche reçoit un flux
déjà dévié par les couches converties en amont. Les erreurs s'empilent.

Idée : compiler les couches dans l'ordre de profondeur, en propageant deux flux
résiduels sur tout le corpus d'entraînement :
    h_vrai   : le flux du modèle intact
    h_devie  : le flux du modèle dont les couches déjà converties sont remplacées
Pour une couche convertie l, la cible de la table n'est plus « la sortie du bloc
MoE intact » mais ce qu'il faudrait ajouter au flux dévié pour retomber sur le
flux intact :
    cible = (h_vrai_après_l − h_devie_après_attention_l) / residual_multiplier
    table[clé] ≈ cible − Σ_{i≤k} w_i·Expert_i(x_devie)
La table rattrape donc, en moyenne par contexte, la dérive accumulée en amont
(y compris celle passée par l'attention), au lieu de la laisser s'amplifier.

Mode « naif » (témoin) : même chaîne de calcul, mais la cible ignore la dérive
(= sortie du bloc MoE intact sur l'entrée intacte), comme aux étapes 3-4.

Usage : python sequentiel.py MODELE TRACES_DIR MODE(correctif|naif) COUCHES(ex. 8,9,11)
Le choix trigramme/routage par couche vient de hybride.json (étape 4, k=1).
"""
import json, os, sys, time

import numpy as np
import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(__file__))
from analyser import Cascade, cles_ngrammes  # noqa: E402
from toutes_couches import TableQ4  # noqa: E402
from hybride import Hybride, cles_routage, experts_k, perplexite  # noqa: E402

LOT = 8
N_EXC = int(os.environ.get("N_EXC", 0))   # colonnes géantes gardées en fp16
K = 1


def main():
    modele, d, mode, couches = sys.argv[1:5]
    S = sorted(int(c) for c in couches.split(","))
    torch.set_num_threads(os.cpu_count())
    m = AutoModelForCausalLM.from_pretrained(modele, dtype=torch.bfloat16).eval()
    hyb = json.load(open(f"{d}/hybride.json"))["couches"]
    genre = {l: min(("trig", "rout"), key=lambda g: hyb[str(l)][f"k{K}_{g}"]) for l in S}
    ids = np.load(f"{d}/train/ids.npy")[:int(os.environ.get("N_SEQ", 10**9))]
    n_seq, T = ids.shape
    D = m.config.hidden_size
    rm = m.config.residual_multiplier
    pos = torch.arange(T)[None]

    with torch.no_grad():
        emb = m.model.embed_tokens(torch.from_numpy(ids[:1]))
        pe1 = m.model.rotary_emb(emb, pos)
        pe = lambda b: tuple(p.expand(b, -1, -1) for p in pe1)  # noqa: E731

        # flux d'entrée (après plongement), en bf16 comme le modèle
        h_vrai = torch.empty(n_seq, T, D, dtype=torch.bfloat16)
        for a in range(0, n_seq, LOT):
            h_vrai[a:a + LOT] = m.model.embed_tokens(torch.from_numpy(ids[a:a + LOT])) * m.model.embedding_multiplier
        h_devie = h_vrai
        derive = False                      # le flux dévié n'existe qu'après la 1re couche convertie
        tables, journal = {}, []

        for l, couche in enumerate(m.model.layers):
            t0 = time.time()
            if l not in S:
                for a in range(0, n_seq, LOT):
                    h = h_vrai[a:a + LOT]
                    h_vrai[a:a + LOT] = couche(h, position_embeddings=pe(len(h)), attention_mask=None)
                    if derive:
                        h = h_devie[a:a + LOT]
                        h_devie[a:a + LOT] = couche(h, position_embeddings=pe(len(h)), attention_mask=None)
                continue

            if not derive:
                h_devie = h_vrai.clone()
                derive = True
            moe = couche.block_sparse_moe
            R = np.empty((n_seq * T, D), np.float16)
            mid = torch.empty(n_seq, T, D, dtype=torch.bfloat16)
            part_k = torch.empty(n_seq, T, D, dtype=torch.bfloat16)
            idx_tout = np.empty((n_seq * T, 8), np.int64)
            for a in range(0, n_seq, LOT):
                h = h_devie[a:a + LOT]
                b = len(h)
                att, _ = couche.self_attn(hidden_states=couche.input_layernorm(h),
                                          position_embeddings=pe(b), attention_mask=None)
                md = h + att * rm
                x = couche.post_attention_layernorm(md).reshape(-1, D)
                _, w, idx = moe.router(x)
                pk = experts_k(moe, x, idx, w, K)
                if mode == "correctif":
                    h_vrai[a:a + LOT] = couche(h_vrai[a:a + LOT], position_embeddings=pe(b), attention_mask=None)
                    cible = (h_vrai[a:a + LOT].float() - md.float()).reshape(-1, D) / rm
                else:                                   # naif : sortie du MoE intact sur entrée intacte
                    hv = h_vrai[a:a + LOT]
                    attv, _ = couche.self_attn(hidden_states=couche.input_layernorm(hv),
                                               position_embeddings=pe(b), attention_mask=None)
                    xv = couche.post_attention_layernorm(hv + attv * rm).reshape(-1, D)
                    yv = moe(xv.view(b, T, D))
                    cible = yv.float().reshape(-1, D)
                    _, wv, iv = moe.router(xv)            # résidu relatif au top-k INTACT (comme l'étape 4)
                    cible = cible - experts_k(moe, xv, iv, wv, K).float() + pk.float()
                    h_vrai[a:a + LOT] = hv + attv * rm + yv * rm
                lignes = slice(a * T, (a + b) * T)
                R[lignes] = (cible - pk.float()).numpy()
                mid[a:a + LOT] = md
                part_k[a:a + LOT] = pk.view(b, T, D)
                idx_tout[lignes] = idx.numpy()
            cles = cles_ngrammes(ids) if genre[l] == "trig" else cles_routage(ids, idx_tout, K)
            table = TableQ4(Cascade(cles, R, np.zeros(D, np.float32), 3), N_EXC)
            del R
            pred = torch.from_numpy(table.predire(cles)).view(n_seq, T, D)
            h_devie = mid + ((part_k.float() + pred).to(torch.bfloat16) * rm)
            del mid, part_k, pred
            tables[l] = table
            ecart = float(((h_devie.float() - h_vrai.float()).norm(dim=-1) / h_vrai.float().norm(dim=-1)).mean())
            journal.append({"couche": l, "genre": genre[l], "ecart_relatif_flux_train": ecart})
            print(f"couche {l:2d} compilée ({genre[l]}, {mode}) : écart relatif du flux (train) {ecart:.4f}"
                  f"  ({time.time() - t0:.0f}s)", flush=True)

    del h_vrai, h_devie
    test = np.load(f"{d}/test/ids.npy")
    subst = {l: Hybride(m.model.layers[l].block_sparse_moe, K, genre[l], tables[l]) for l in S}
    p_rapport = perplexite(m, test[:32], subst)
    p_selection = perplexite(m, test[32:64], subst)
    sortie = f"{d}/sequentiel.json"
    res = json.load(open(sortie)) if os.path.exists(sortie) else {}
    res[f"{mode}_{len(S)}_exc{N_EXC}"] = {"couches": S, "genres": genre, "ppl_rapport": p_rapport,
                               "ppl_selection": p_selection, "journal": journal}
    json.dump(res, open(sortie, "w"), indent=1, default=str)
    print(f"{mode} — {len(S)} couches converties : perplexité rapport {p_rapport:.3f} | sélection {p_selection:.3f}",
          flush=True)


if __name__ == "__main__":
    main()
