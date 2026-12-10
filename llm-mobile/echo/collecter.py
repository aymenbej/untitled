"""Enregistre ce que les blocs d'experts reçoivent et renvoient, token par token.

Pour chaque couche suivie on sauve, en float16 :
  X[l] : entrée du bloc MoE (après normalisation)    -> ce dont dépend l'expert
  Y[l] : sortie du bloc MoE (avant résiduel)          -> ce qu'il ajoute au flux
  R[l] : les 8 experts choisis (uint8)
et les identifiants de tokens (avec -1 en début de séquence pour les n-grammes).

Usage : python collecter.py MODELE CORPUS_DIR SORTIE_DIR
"""
import glob, os, random, sys, time

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

COUCHES = [int(c) for c in os.environ.get("COUCHES", "0,3,7,11,17,23").split(",")]
PARTIES = os.environ.get("PARTIES", "train,test").split(",")
SEQ = 512
LOT = 4


def textes_wiki(fichier, nb_car):
    lignes = pq.read_table(fichier).column("text").to_pylist()
    txt, n = [], 0
    for l in lignes:
        txt.append(l)
        n += len(l)
        if n >= nb_car:
            break
    return "".join(txt)


def textes_code(part, nb_car):
    fichiers = sorted(glob.glob("/usr/local/lib/python3.13/*.py"))
    random.Random(0).shuffle(fichiers)
    fichiers = fichiers[: int(len(fichiers) * 0.8)] if part == "train" else fichiers[int(len(fichiers) * 0.8):]
    out, n = [], 0
    for f in fichiers:
        t = open(f, encoding="utf-8", errors="ignore").read()
        out.append(t)
        n += len(t)
        if n >= nb_car:
            break
    return "\n\n".join(out)


def sequences(tok, texte, nb_seq):
    ids = tok(texte)["input_ids"]
    n = min(nb_seq, len(ids) // SEQ)
    return np.array(ids[: n * SEQ], dtype=np.int64).reshape(n, SEQ)


def main():
    modele, corpus, sortie = sys.argv[1:4]
    torch.set_num_threads(os.cpu_count())
    tok = AutoTokenizer.from_pretrained(modele)
    m = AutoModelForCausalLM.from_pretrained(modele, dtype=torch.float32).eval()

    plans = {
        # nom : (texte, nb de séquences de 512 tokens)
        "train": (textes_wiki(f"{corpus}/wikitext-103-raw-v1/train-00000-of-00002.parquet", 1_600_000)
                  + "\n\n" + textes_code("train", 500_000), 640),
        "test": (textes_wiki(f"{corpus}/wikitext-103-raw-v1/validation-00000-of-00001.parquet", 300_000)
                 + "\n\n" + textes_code("test", 150_000), 100),
    }
    for part, (texte, nb) in plans.items():
        if part not in PARTIES:
            continue
        seqs = sequences(tok, texte, nb)
        n_tok = seqs.size
        d = m.config.hidden_size
        os.makedirs(f"{sortie}/{part}", exist_ok=True)
        if not os.path.exists(f"{sortie}/{part}/ids.npy"):
            np.save(f"{sortie}/{part}/ids.npy", seqs)
        assert (np.load(f"{sortie}/{part}/ids.npy") == seqs).all(), "corpus différent"
        X = {l: np.lib.format.open_memmap(f"{sortie}/{part}/X{l}.npy", "w+", np.float16, (n_tok, d)) for l in COUCHES}
        Y = {l: np.lib.format.open_memmap(f"{sortie}/{part}/Y{l}.npy", "w+", np.float16, (n_tok, d)) for l in COUCHES}
        R = {l: np.lib.format.open_memmap(f"{sortie}/{part}/R{l}.npy", "w+", np.uint8, (n_tok, 8)) for l in COUCHES}
        pos = [0]
        crochets = []
        for l in COUCHES:
            moe = m.model.layers[l].block_sparse_moe

            def h_moe(mod, args, out, l=l):
                a, b = pos[0], pos[0] + out.shape[0] * out.shape[1]
                X[l][a:b] = args[0].reshape(-1, d).numpy()
                Y[l][a:b] = out.reshape(-1, d).numpy()

            def h_rout(mod, args, out, l=l):
                a = pos[0]
                idx = out[2].reshape(-1, 8)
                R[l][a:a + idx.shape[0]] = idx.numpy().astype(np.uint8)

            crochets.append(moe.register_forward_hook(h_moe))
            crochets.append(moe.router.register_forward_hook(h_rout))
        t0, perte = time.time(), []
        with torch.no_grad():
            for i in range(0, len(seqs), LOT):
                x = torch.from_numpy(seqs[i:i + LOT])
                out = m(x, labels=x)
                perte.append(out.loss.item())
                pos[0] += x.numel()
                if (i // LOT) % 20 == 0:
                    print(f"{part} {pos[0]}/{n_tok} tokens  {time.time() - t0:.0f}s  perte {np.mean(perte):.3f}", flush=True)
        for c in crochets:
            c.remove()
        for dct in (X, Y, R):
            for a in dct.values():
                a.flush()
        print(f"{part} terminé : {n_tok} tokens, perplexité {np.exp(np.mean(perte)):.2f}", flush=True)


if __name__ == "__main__":
    main()
