#!/data/data/com.termux/files/usr/bin/bash
# Mesure les 4 grandeurs qui décident de tout : RAM libre, débit RAM,
# débit flash (lectures directes, sans cache), extensions CPU.
# Résultat : ~/llm/mesures.txt — à recopier dans faisabilite.py
#   python3 faisabilite.py --ram-gbs <RAM> --flash-gbs <FLASH>
set -uo pipefail

ICI="$(cd "$(dirname "$0")" && pwd)"
SORTIE="$HOME/llm/mesures.txt"
mkdir -p "$HOME/llm"
exec > >(tee "$SORTIE") 2>&1

echo "== Appareil"
getprop ro.product.model 2>/dev/null || true
getprop ro.soc.model 2>/dev/null || true
uname -a

echo; echo "== Mémoire"
grep -E "MemTotal|MemAvailable|SwapTotal" /proc/meminfo

echo; echo "== Extensions CPU (dotprod / i8mm / sve / sve2 / bf16)"
for f in asimddp i8mm sve sve2 bf16 sme; do
    if grep -qw "$f" /proc/cpuinfo; then echo "  $f : oui"; else echo "  $f : non"; fi
done
echo "  cœurs et fréquences max :"
for c in /sys/devices/system/cpu/cpu[0-9]*; do
    printf "    %s %s kHz\n" "$(basename "$c")" "$(cat "$c/cpufreq/cpuinfo_max_freq" 2>/dev/null || echo ?)"
done

echo; echo "== Débit RAM (lecture)"
clang -O3 -march=native -pthread "$ICI/membw.c" -o "$HOME/llm/membw"
for t in 1 4 8; do "$HOME/llm/membw" 256 "$t" 8; done

echo; echo "== Débit flash (fichier de 4 Go dans le stockage privé de Termux)"
# Le stockage privé ($HOME) évite la couche FUSE de /sdcard, plus lente.
TEST="$HOME/llm/test_flash.bin"
if [ ! -f "$TEST" ]; then
    echo "Création du fichier de test (écriture 4 Go)…"
    dd if=/dev/urandom of="$TEST" bs=4M count=1024 status=none
    sync
fi
for bs in 128K 1M 4M 16M; do
    printf "  bloc %-4s : " "$bs"
    # iflag=direct = O_DIRECT : contourne le cache de pages, mesure la vraie flash.
    dd if="$TEST" of=/dev/null bs="$bs" iflag=direct 2>&1 | tail -n 1
done
echo "  (UFS 2.2 attendu : ~0,8-1,0 Go/s en gros blocs)"
echo
echo "Pour libérer 4 Go : rm $TEST"
echo "Mesures enregistrées dans $SORTIE"
