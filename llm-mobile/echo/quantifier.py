"""Quantification des tables ÉCHO calibrées : 16 -> 8 -> 4 bits.

Chaque ligne de table est quantifiée symétriquement avec UNE échelle par ligne
(int8 : 1 octet/valeur, int4 : 0,5 octet/valeur), ce qui donne la taille d'une
lecture flash par token et par couche. On mesure la perplexité sur le test.

Usage : python quantifier.py MODELE TRACES_DIR [couches=0,3,7,11,17]
"""
import json, os, sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(__file__))
from calibrer import N_TEST, Echo, installer, perplexite  # noqa: E402


def quantifier_lignes(T, bits):
    q = 2 ** (bits - 1) - 1
    echelle = T.abs().amax(1, keepdim=True).clamp(min=1e-8) / q
    return (T / echelle).round().clamp(-q, q) * echelle


def main():
    modele, d = sys.argv[1:3]
    couches = [int(c) for c in (sys.argv[3] if len(sys.argv) > 3 else "0,3,7,11,17").split(",")]
    nom = "_".join(map(str, couches))
    torch.set_num_threads(os.cpu_count())
    m = AutoModelForCausalLM.from_pretrained(modele, dtype=torch.bfloat16).eval()
    etats = torch.load(f"{d}/echo_{nom}.pt")
    echos = {}
    for l in couches:
        echos[l] = Echo(d, l)
        echos[l].load_state_dict(etats[l])
    etat = installer(m, echos)
    test = np.load(f"{d}/test/ids.npy")[:N_TEST]
    origine = {l: e.table.weight.data.clone() for l, e in echos.items()}
    res = {}
    for bits in (16, 8, 4, 3):
        for l, e in echos.items():
            e.table.weight.data.copy_(origine[l] if bits == 16 else quantifier_lignes(origine[l], bits))
        res[f"tables_{bits}bits"] = perplexite(m, test, etat, echos, True)
        lignes = sum(e.nb_lignes for e in echos.values())
        D = next(iter(echos.values())).W.shape[0]
        octets = lignes * (D * bits / 8 + (2 if bits < 16 else 0))
        print(f"tables {bits:2d} bits : perplexité {res[f'tables_{bits}bits']:.3f}  "
              f"| lecture par token et par couche {D * bits / 8 / 1024:.2f} Ko "
              f"| taille totale des tables {octets / 1e9:.2f} Go", flush=True)
    json.dump(res, open(f"{d}/quantification_{nom}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
