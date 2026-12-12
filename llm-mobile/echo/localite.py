"""Étape 9 : la localité du routage d'un VRAI gros MoE (Qwen3.6-35B-A3B : 40 couches, 256 experts, top-8).

Le modèle (72 Go) ne tient pas en RAM : on l'exécute COUCHE PAR COUCHE. On télécharge les
fichiers de poids d'une couche, on fait passer tout le corpus, on enregistre les experts choisis,
on efface, et on passe à la suivante. Plusieurs « flux » sont propagés en parallèle :
  intact             : routage d'origine (sert aussi à simuler n'importe quel cache LRU après coup)
  cache C, bonus λ   : routage favorisant le cache (bonus λ sur les logits des experts en cache)
À la fin : perplexité de chaque flux (contrôle de correction pour « intact »).

Usage : python localite.py REPO DOSSIER [N_SEQ=16]
  env FLUX="0:0,13:0.5,13:1,26:1"  (C:λ ; « 0:0 » = intact)
"""
import gc, glob, json, os, random, subprocess, sys, time
from collections import OrderedDict

import numpy as np
import torch
from safetensors import safe_open

from transformers import AutoConfig, AutoTokenizer
from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as Q

SEQ = 512
LOT = 4
FLUX = [tuple(float(a) for a in f.split(":")) for f in os.environ.get("FLUX", "0:0,13:0.5,13:1,26:1").split(",")]
PREFIXE = "model.language_model."


def telecharger(repo, dossier, fichier):
    chemin = f"{dossier}/{fichier}"
    if not os.path.exists(chemin):
        for essai in range(5):
            r = subprocess.run(["curl", "-sfL", "--retry", "3", "-o", chemin + ".tmp",
                                f"https://huggingface.co/{repo}/resolve/main/{fichier}"])
            if r.returncode == 0:
                os.rename(chemin + ".tmp", chemin)
                break
            time.sleep(5 * (essai + 1))
        else:
            raise RuntimeError(f"téléchargement impossible : {fichier}")
    return chemin


def tenseurs(dossier, carte, noms, repo):
    out = {}
    for f in sorted({carte[n] for n in noms}):
        with safe_open(telecharger(repo, dossier, f), "pt") as s:
            for n in noms:
                if carte[n] == f:
                    out[n] = s.get_tensor(n)
    return out


def corpus(tok, n_seq):
    import pyarrow.parquet as pq
    base = "/tmp/claude-0/s/758934585124/scratchpad/wikitext/wikitext-103-raw-v1"
    lignes = pq.read_table(f"{base}/validation-00000-of-00001.parquet").column("text").to_pylist()
    wiki = "".join(lignes)[:400_000]
    fichiers = sorted(glob.glob("/usr/local/lib/python3.13/*.py"))
    random.Random(1).shuffle(fichiers)
    code = "\n\n".join(open(f, encoding="utf-8", errors="ignore").read() for f in fichiers[:40])[:200_000]
    seqs = []
    for texte, n in ((wiki, n_seq // 2), (code, n_seq - n_seq // 2)):
        ids = tok(texte)["input_ids"]
        seqs.append(np.array(ids[:n * SEQ], np.int64).reshape(n, SEQ))
    return np.concatenate(seqs)


class Routeur:
    """Remplace gate.forward : enregistre les experts choisis ; option cache LRU + bonus λ."""

    def __init__(self, gate, C, lam):
        self.gate, self.C, self.lam = gate, int(C), lam
        self.choix = []

    def __call__(self, h):
        h = h.reshape(-1, self.gate.hidden_dim)
        logits = torch.nn.functional.linear(h, self.gate.weight)
        probs = torch.softmax(logits, dtype=torch.float, dim=-1)
        k = self.gate.top_k
        if self.lam == 0:
            val, idx = torch.topk(probs, k, dim=-1)
        else:
            lg = logits.detach().float().numpy().reshape(-1, SEQ, logits.shape[-1])   # (lot, T, E)
            idx = np.empty((lg.shape[0], SEQ, k), np.int64)
            for b in range(lg.shape[0]):
                cache = OrderedDict()
                for t in range(SEQ):
                    l = lg[b, t]
                    if cache:
                        l = l.copy()
                        l[list(cache)] += self.lam
                    ch = np.argpartition(-l, k)[:k]
                    idx[b, t] = ch[np.argsort(-l[ch])]
                    for e in idx[b, t]:
                        cache[e] = None
                        cache.move_to_end(e)
                    while len(cache) > self.C:
                        cache.popitem(last=False)
            idx = torch.from_numpy(idx.reshape(-1, k))
            val = torch.gather(probs, 1, idx)
        val = val / val.sum(-1, keepdim=True)
        self.choix.append(idx.detach().numpy().astype(np.uint8))
        return logits, val.to(logits.dtype), idx


def main():
    repo, dossier = sys.argv[1:3]
    n_seq = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    os.makedirs(dossier, exist_ok=True)
    torch.set_num_threads(os.cpu_count())
    for f in ("config.json", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json"):
        telecharger(repo, dossier, f)
    cfg = AutoConfig.from_pretrained(dossier).text_config
    cfg._attn_implementation = "sdpa"
    carte = json.load(open(f"{dossier}/model.safetensors.index.json"))["weight_map"]
    tok = AutoTokenizer.from_pretrained(dossier)
    ids = corpus(tok, n_seq)
    np.save(f"{dossier}/ids.npy", ids)
    print(f"corpus : {ids.shape[0]} séquences × {SEQ} tokens", flush=True)

    # combien de couches restent à lire dans chaque fichier (pour effacer dès que possible)
    besoin = {}
    for n, f in carte.items():
        if n.startswith(PREFIXE + "layers."):
            besoin.setdefault(f, set()).add(int(n.split(".")[3]))
    gardes = {carte[PREFIXE + "embed_tokens.weight"], carte[PREFIXE + "norm.weight"], carte["lm_head.weight"]}

    with torch.no_grad():
        emb = tenseurs(dossier, carte, [PREFIXE + "embed_tokens.weight"], repo)[PREFIXE + "embed_tokens.weight"]
        h0 = emb[torch.from_numpy(ids)].to(torch.bfloat16)                 # (n_seq, T, D)
        del emb
        flux = {f: h0.clone() for f in FLUX}
        del h0
        rot = Q.Qwen3_5MoeTextRotaryEmbedding(cfg)
        pos = torch.arange(SEQ).view(1, 1, -1).expand(4, LOT, -1)
        pe = rot(flux[FLUX[0]][:LOT], pos[1:])
        choix = {f: [] for f in FLUX}

        for i in range(cfg.num_hidden_layers):
            t0 = time.time()
            noms = [n for n in carte if n.startswith(f"{PREFIXE}layers.{i}.")]
            poids = {n[len(f"{PREFIXE}layers.{i}."):]: t for n, t in tenseurs(dossier, carte, noms, repo).items()}
            with torch.device("meta"):
                couche = Q.Qwen3_5MoeDecoderLayer(cfg, i)
            couche = couche.to_empty(device="cpu").to(torch.bfloat16)
            couche.load_state_dict(poids, strict=True)
            del poids
            couche.eval()
            for f in FLUX:
                r = Routeur(couche.mlp.gate, *f)
                couche.mlp.gate.forward = r
                h = flux[f]
                for a in range(0, len(h), LOT):
                    h[a:a + LOT] = couche(h[a:a + LOT], position_embeddings=pe, attention_mask=None,
                                          position_ids=pos[0])
                choix[f].append(np.concatenate(r.choix))
            del couche
            gc.collect()
            for fich in list(besoin):
                besoin[fich].discard(i)
                if not besoin[fich] and fich not in gardes and os.path.exists(f"{dossier}/{fich}"):
                    os.remove(f"{dossier}/{fich}")
                    del besoin[fich]
            np.savez_compressed(f"{dossier}/choix.npz", **{f"C{int(c)}_lam{l:g}": np.stack(v)
                                                          for (c, l), v in choix.items()})
            print(f"couche {i:2d} ({cfg.layer_types[i]}) : {time.time() - t0:.0f}s", flush=True)

        w = tenseurs(dossier, carte, [PREFIXE + "norm.weight", "lm_head.weight"], repo)
        norme = Q.Qwen3_5MoeRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        norme.weight.copy_(w[PREFIXE + "norm.weight"])
        tete = w["lm_head.weight"].to(torch.bfloat16)
        res = {}
        cible = torch.from_numpy(ids)
        for f in FLUX:
            pertes = []
            for a in range(0, len(ids), LOT):
                logits = (norme(flux[f][a:a + LOT]) @ tete.T).float()
                pertes.append(torch.nn.functional.cross_entropy(
                    logits[:, :-1].reshape(-1, logits.shape[-1]), cible[a:a + LOT, 1:].reshape(-1)).item())
            res[f"C{int(f[0])}_lam{f[1]:g}"] = float(np.exp(np.mean(pertes)))
            print(f"flux C={int(f[0])} λ={f[1]:g} : perplexité {res[f'C{int(f[0])}_lam{f[1]:g}']:.3f}", flush=True)
        json.dump(res, open(f"{dossier}/perplexites.json", "w"), indent=1)


if __name__ == "__main__":
    main()
