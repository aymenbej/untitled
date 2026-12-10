#!/usr/bin/env python3
"""Calculateur de faisabilité : gros modèles MoE en local sur téléphone.

Modèle de coût volontairement simple, à recaler avec les mesures réelles
du téléphone (voir termux/02_mesurer_telephone.sh) :

- Les poids « non routés » (attention, embeddings, expert partagé, routeurs)
  servent à chaque token : on veut les garder en RAM.
- Les experts routés vivent sur la flash (UFS) ; seule une petite fraction
  sert à chaque token (top-k sur E experts). Une partie est en cache RAM.
- Le décodage est limité par la mémoire, pas par le calcul : le temps par
  token ≈ octets lus en RAM / débit RAM + octets lus en flash / débit flash.

Toutes les hypothèses sont des paramètres ; rien n'est caché dans le code.
Usage : python3 faisabilite.py [--ram-gb 12] [--flash-gbs 0.8] [--ram-gbs 15]
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

GB = 1e9


@dataclass(frozen=True)
class Modele:
    nom: str
    total_b: float      # paramètres totaux (milliards)
    actifs_b: float     # paramètres actifs par token (milliards)
    experts: int        # experts routés par couche
    top_k: int          # experts routés choisis par token
    couches: int        # couches MoE
    source: str         # fiabilité des chiffres

    def decomposition(self) -> tuple[float, float, float]:
        """(routés totaux, routés actifs, non routés) en milliards.

        Déduit de total = NR + R et actifs = NR + R * k/E.
        """
        r = self.top_k / self.experts
        routes_total = (self.total_b - self.actifs_b) / (1 - r)
        routes_actifs = routes_total * r
        non_routes = self.actifs_b - routes_actifs
        return routes_total, routes_actifs, non_routes

    def taille_expert_octets(self, bpw: float) -> float:
        routes_total, _, _ = self.decomposition()
        return routes_total * 1e9 / (self.couches * self.experts) * bpw / 8


MODELES = [
    Modele("Qwen3.6-35B-A3B", 35, 3, 256, 8, 40,
           "carte modèle Qwen (fiable)"),
    Modele("Qwen3.8-Flash-Next 125B-A6B", 125, 6, 512, 10, 48,
           "NON VÉRIFIÉ (1-2 sources secondaires ; config supposée)"),
    Modele("DeepSeek-V4-Flash 284B-A13B", 284, 13, 256, 6, 43,
           "docs NVIDIA / Raschka (fiable)"),
    Modele("DeepSeek-V4-Pro 1.6T-A49B", 1600, 49, 384, 6, 61,
           "config HF relayée par plusieurs sources"),
    Modele("Qwen3.8-Max 2.4T-A95B", 2400, 95, 512, 10, 94,
           "sources secondaires ; nb de couches supposé"),
]

# Bits par poids effectifs (échelles incluses), formats GGUF / natifs.
QUANTS = {
    "Q8_0": 8.5,
    "Q4_K_M": 4.8,
    "MXFP4 (natif V4)": 4.25,
    "Q3_K_M": 3.9,
    "IQ2_XXS": 2.1,
    "IQ1_M": 1.75,
}


@dataclass(frozen=True)
class Telephone:
    nom: str
    ram_gb: float          # RAM physique
    ram_dispo_gb: float    # RAM réellement utilisable par un processus
    stockage_dispo_gb: float
    ram_gbs: float         # débit RAM effectif (Go/s) en lecture par le CPU
    flash_gbs: float       # débit séquentiel effectif de la flash (Go/s)
    flash_latence_ms: float  # latence par requête (pénalise les petits experts)


def debit_flash(tel: Telephone, taille_lecture: float) -> float:
    """Débit effectif pour des lectures de `taille_lecture` octets."""
    surcout = tel.flash_latence_ms / 1000 * tel.flash_gbs * GB
    return tel.flash_gbs * taille_lecture / (taille_lecture + surcout)


def taux_succes_cache(fraction_cache: float, localite: float) -> float:
    """Taux de succès du cache d'experts.

    localite = 1 : experts utilisés uniformément (pire cas ; c'est ce que
    vise l'équilibrage de charge de DeepSeek), succès = fraction en cache.
    localite < 1 : usage concentré (succès = fraction ** localite).
    """
    f = max(0.0, min(1.0, fraction_cache))
    return min(0.99, f ** localite)


def evaluer(m: Modele, quant: str, tel: Telephone, bpw_nr: float = 4.8,
            kv_gb: float = 0.5) -> dict:
    bpw = QUANTS[quant]
    routes_total, routes_actifs, non_routes = m.decomposition()
    taille_disque = (routes_total * bpw + non_routes * bpw_nr) * 1e9 / 8
    nr_octets = non_routes * 1e9 * bpw_nr / 8
    actifs_routes_octets = routes_actifs * 1e9 * bpw / 8

    budget = tel.ram_dispo_gb * GB - kv_gb * GB
    nr_en_ram = min(nr_octets, max(0.0, budget))
    nr_en_flash = nr_octets - nr_en_ram           # relu à chaque token
    cache = max(0.0, budget - nr_en_ram)
    fraction = cache / (routes_total * 1e9 * bpw / 8)

    bw_flash = debit_flash(tel, m.taille_expert_octets(bpw)) * GB
    res = {}
    for nom, loc in (("pessimiste", 1.0), ("optimiste", 0.5)):
        succes = taux_succes_cache(fraction, loc)
        lu_flash = actifs_routes_octets * (1 - succes) + nr_en_flash
        lu_ram = nr_en_ram + actifs_routes_octets * succes
        t = lu_flash / bw_flash + lu_ram / (tel.ram_gbs * GB)
        res[nom] = (1 / t, succes, lu_flash / GB)
    return {
        "disque_gb": taille_disque / GB,
        "tient_sur_stockage": taille_disque / GB <= tel.stockage_dispo_gb,
        "nr_gb": nr_octets / GB,
        "nr_tient_en_ram": nr_en_flash == 0,
        "fraction_cache": fraction,
        "expert_mb": m.taille_expert_octets(bpw) / 1e6,
        **res,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--ram-gb", type=float, default=12)
    p.add_argument("--ram-dispo-gb", type=float, default=None,
                   help="RAM utilisable (défaut : RAM - 4 Go pour Android)")
    p.add_argument("--stockage-gb", type=float, default=440,
                   help="stockage libre (512 Go annoncés ≈ 470 Go formatés)")
    p.add_argument("--ram-gbs", type=float, default=15,
                   help="débit RAM effectif mesuré (LPDDR4X ≈ 34 Go/s théorique)")
    p.add_argument("--flash-gbs", type=float, default=0.8,
                   help="débit flash séquentiel mesuré (UFS 2.2 ≈ 0,8-1 Go/s)")
    p.add_argument("--latence-ms", type=float, default=0.5)
    a = p.parse_args()

    tel = Telephone(
        nom="Redmi Note 15 Pro+ (international)",
        ram_gb=a.ram_gb,
        ram_dispo_gb=a.ram_dispo_gb if a.ram_dispo_gb else a.ram_gb - 4,
        stockage_dispo_gb=a.stockage_gb,
        ram_gbs=a.ram_gbs,
        flash_gbs=a.flash_gbs,
        flash_latence_ms=a.latence_ms,
    )
    print(f"# {tel.nom} : {tel.ram_gb:g} Go RAM ({tel.ram_dispo_gb:g} utilisables), "
          f"RAM {tel.ram_gbs:g} Go/s, flash {tel.flash_gbs:g} Go/s, "
          f"{tel.stockage_dispo_gb:g} Go libres\n")
    print("| Modèle | Quant | Disque (Go) | Tient ? | Non-routés (Go) | En RAM ? "
          "| Cache (% experts) | tok/s pessimiste | tok/s optimiste | Go lus en flash/token |")
    print("|---|---|---:|:---:|---:|:---:|---:|---:|---:|---:|")
    for m in MODELES:
        for q in ("Q4_K_M", "MXFP4 (natif V4)", "Q3_K_M", "IQ2_XXS", "IQ1_M"):
            if q.startswith("MXFP4") and "DeepSeek" not in m.nom:
                continue
            r = evaluer(m, q, tel)
            pess, opt = r["pessimiste"], r["optimiste"]
            vitesse = (f"{pess[0]:.2f}", f"{opt[0]:.2f}") if r["tient_sur_stockage"] \
                else ("—", "—")
            print(f"| {m.nom} | {q} | {r['disque_gb']:.0f} | "
                  f"{'oui' if r['tient_sur_stockage'] else 'NON'} | {r['nr_gb']:.1f} | "
                  f"{'oui' if r['nr_tient_en_ram'] else 'NON'} | "
                  f"{100 * r['fraction_cache']:.1f} % | {vitesse[0]} | {vitesse[1]} | "
                  f"{pess[2]:.2f} |")
    print("\nSources des architectures :")
    for m in MODELES:
        rt, ra, nr = m.decomposition()
        print(f"- {m.nom} : {m.source} — routés {rt:.0f} Md (dont {ra:.1f} Md actifs), "
              f"non routés {nr:.1f} Md")


if __name__ == "__main__":
    main()
