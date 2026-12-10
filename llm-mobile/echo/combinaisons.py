"""Combinaisons de substituts par couche (le meilleur choix pour chacune).
Usage : python combinaisons.py MODELE TRACES_DIR [nb_seq=32]"""
import json, os, sys
import numpy as np, torch
from transformers import AutoModelForCausalLM
sys.path.insert(0, os.path.dirname(__file__))
from evaluer import Substitut, perplexite  # noqa: E402

COMBOS = {
    "lin+trig sur 0,3,7,11,17 ; 23 intacte": {l: "lin+trig" for l in (0, 3, 7, 11, 17)},
    "lin+trig sur 0,3,7,11,17 ; trig sur 23": {**{l: "lin+trig" for l in (0, 3, 7, 11, 17)}, 23: "trig"},
    "lin+trig sur 0 et 3 seulement": {0: "lin+trig", 3: "lin+trig"},
}
modele, d = sys.argv[1:3]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 32
torch.set_num_threads(os.cpu_count())
m = AutoModelForCausalLM.from_pretrained(modele, dtype=torch.float32).eval()
seqs = np.load(f"{d}/test/ids.npy")[:n]
res = {}
for nom, plan in COMBOS.items():
    subs = {l: Substitut(d, l, g) for l, g in plan.items()}
    res[nom] = perplexite(m, seqs, subs)
    print(f"{nom} : ppl {res[nom]:.3f}", flush=True)
    del subs
json.dump(res, open(f"{d}/combinaisons.json", "w"), indent=1, ensure_ascii=False)
