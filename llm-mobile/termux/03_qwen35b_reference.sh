#!/data/data/com.termux/files/usr/bin/bash
# Référence n°1 : Qwen3.6-35B-A3B avec llama.cpp standard (mmap).
# Le modèle (~17-21 Go) dépasse la RAM : Linux garde en cache de pages les
# experts récemment lus et relit le reste depuis la flash. C'est la base de
# comparaison pour tout ce qu'on construira ensuite.
#
# Usage : ./03_qwen35b_reference.sh [QUANT=Q3_K_M]
set -euo pipefail

QUANT="${1:-Q3_K_M}"
REPO="unsloth/Qwen3.6-35B-A3B-GGUF"
BIN="$HOME/llm/llama.cpp/build/bin"
MODELES="$HOME/llm/modeles/qwen3.6-35b-a3b"
# Les 4 cœurs Cortex-A720 (souvent cpu4-7 ; vérifier avec les fréquences
# affichées par 02_mesurer_telephone.sh et ajuster GROS_COEURS).
GROS_COEURS="${GROS_COEURS:-4-7}"

termux-wake-lock 2>/dev/null || true

echo "== Téléchargement (une seule fois, Wi-Fi conseillé) : $REPO, quant $QUANT"
python3 -m pip install -q -U huggingface_hub
mkdir -p "$MODELES"
python3 - "$REPO" "$QUANT" "$MODELES" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, quant, dest = sys.argv[1:]
snapshot_download(repo, allow_patterns=[f"*{quant}*.gguf"], local_dir=dest)
PY

GGUF="$(find "$MODELES" -name "*${QUANT}*.gguf" | sort | head -n 1)"
[ -n "$GGUF" ] || { echo "Aucun fichier $QUANT trouvé dans $REPO"; exit 1; }
echo "Fichier : $GGUF ($(du -h "$GGUF" | cut -f1))"

echo
echo "== Banc d'essai : prompt de 128 tokens, génération de 64 tokens, mmap actif"
taskset -c "$GROS_COEURS" "$BIN/llama-bench" -m "$GGUF" \
    -t 4 -p 128 -n 64 -r 2 -mmp 1 \
    | tee "$HOME/llm/bench_qwen35b_${QUANT}.md"

echo
echo "Colonnes : pp128 = lecture du prompt (tok/s), tg64 = génération (tok/s)."
echo "Comparer tg64 à la prédiction : python3 faisabilite.py --ram-gbs X --flash-gbs Y"
