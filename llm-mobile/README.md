# llm-mobile : gros modèles MoE 100 % en local sur téléphone

Projet indépendant du reste du dépôt.

- `ETUDE_FAISABILITE.md` : étude complète (verdict, chiffres, pistes, feuille de route).
- `faisabilite.py` : calculateur, sans dépendance. Exemple :
  `python3 faisabilite.py --ram-gb 12 --ram-gbs 15 --flash-gbs 0.8`
- `termux/` : scripts à lancer **sur le téléphone** dans Termux, dans l'ordre :
  1. `01_installer.sh` : outils et compilation de llama.cpp
  2. `02_mesurer_telephone.sh` : RAM, débit RAM, débit flash, extensions CPU
  3. `03_qwen35b_reference.sh` : premier modèle de référence (Qwen3.6-35B-A3B)

Pour copier les scripts sur le téléphone, dans Termux :
`git clone <ce dépôt>` puis `cd untitled/llm-mobile/termux`.
