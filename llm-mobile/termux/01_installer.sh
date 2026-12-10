#!/data/data/com.termux/files/usr/bin/bash
# Installe la chaîne d'outils et compile llama.cpp dans Termux (sans root).
# Termux : installer depuis F-Droid ou GitHub (pas la version Play Store, obsolète).
# Avant de lancer : Paramètres > Applis > Termux > Batterie > « Aucune restriction ».
set -euo pipefail

pkg update -y
pkg install -y git cmake clang make python wget curl libcurl util-linux

DOSSIER="$HOME/llm"
mkdir -p "$DOSSIER"
cd "$DOSSIER"

if [ ! -d llama.cpp ]; then
    git clone --depth 1 https://github.com/ggml-org/llama.cpp
fi
cd llama.cpp
git pull --ff-only || true

# GGML_NATIVE : le compilateur détecte les extensions du Cortex-A720
# (dotprod, i8mm, SVE2…) puisqu'on compile sur le téléphone lui-même.
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=ON
cmake --build build --config Release -j 4 \
    --target llama-cli llama-bench llama-server

echo
echo "OK. Binaires dans $DOSSIER/llama.cpp/build/bin"
ls -la build/bin | grep -E "llama-(cli|bench|server)"
