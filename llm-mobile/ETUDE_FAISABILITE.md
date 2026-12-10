# Étude de faisabilité : un très gros modèle Qwen ou DeepSeek, 100 % en local sur un Redmi Note 15 Pro+

*10 décembre 2026. Les chiffres marqués « estimé » sortent de `faisabilite.py` et doivent être
recalés par les mesures faites sur le téléphone (`termux/02_mesurer_telephone.sh`).*

## 1. Verdict

| Objectif | Faisable sur ce téléphone ? | Vitesse estimée |
|---|---|---|
| **Le plus gros Qwen** (Qwen3.8-Max, 2,4 T paramètres) | **Non.** Même en ~1,75 bit il pèse ~545 Go, plus que les 512 Go du téléphone. | — |
| **Le plus gros DeepSeek** (V4-Pro, 1,6 T) | **Techniquement oui, en pratique non.** Il ne tient qu'en ~2 bits (qualité très dégradée) et doit lire ~13 Go de flash par token. | ~0,06 tok/s, soit ~17 s par token et plus d'une heure pour une réponse |
| **DeepSeek-V4-Flash** (284 B, 13 B actifs) | **Oui, en démo.** Les experts sont lus en continu depuis la flash. | ~0,2 à 0,6 tok/s : une réponse de 200 tokens prend 6 à 15 min |
| **Qwen3.6-35B-A3B** (35 B, 3 B actifs) | **Oui, utilisable.** C'est le bon compromis. | ~1,5 à 2,5 tok/s en Q3/Q4, 4 à 8 tok/s en 2 bits |

**Le facteur limitant n'est pas le processeur, c'est la mémoire.** La version internationale du
Redmi Note 15 Pro+ a de la **LPDDR4X**, du stockage **UFS 2.2** (~0,8 à 1 Go/s en lecture), **pas de
microSD** et un port **USB 2.0**. Un téléphone haut de gamme (LPDDR5X + UFS 4.0) va 3 à 4 fois plus
vite sur ce type de calcul. Les plus gros modèles du marché sont hors de portée de cet appareil pour
des raisons physiques, quel que soit le logiciel.

**La méthode qui marche réellement** est la même pour tous les modèles visés, qui sont tous des
*Mixture-of-Experts* (MoE) : on garde en RAM la partie toujours utilisée, on laisse les experts sur la
flash, on lit à chaque token seulement ceux que le routeur choisit, et on met en cache les plus
fréquents. Des projets existants le font déjà (voir §5). Ce que nous pouvons apporter est au §6.

## 2. Le téléphone : les chiffres qui comptent

| Élément | Redmi Note 15 Pro+ 5G (international) | Pourquoi ça compte |
|---|---|---|
| SoC | Snapdragon 7s Gen 4 (4 nm) : 1× Cortex-A720 à 2,7 GHz, 3× A720 à 2,4 GHz, 4× A520 à 1,8 GHz | 4 cœurs utiles pour le calcul. L'A720 a dotprod et i8mm (accélèrent la Q4/Q8 dans llama.cpp) mais pas SME2. |
| RAM | 8 ou 12 Go **LPDDR4X** (16 Go en Chine) | Environ 4 Go partent à Android et HyperOS, donc il reste **~8 Go utiles** sur la version 12 Go. |
| Débit RAM | ~34 Go/s théoriques (LPDDR4X 64 bits), **~15 Go/s estimés** en pratique | Plafond de vitesse quand tout tient en RAM. |
| Stockage | 256 ou 512 Go **UFS 2.2**, pas d'extension | ~0,8 à 1 Go/s en lecture : **c'est le goulot** pour les gros modèles. |
| Port | USB-C **2.0** (OTG) | Un SSD externe plafonnerait à ~40 Mo/s, 20 fois plus lent que la flash interne. Piste écartée. |
| NPU | Hexagon, sans chiffre TOPS publié et peu amélioré par rapport à la génération précédente | Inutile pour le décodage, qui est limité par la mémoire. Un éventuel gain sur la lecture du prompt est à étudier plus tard. |
| Batterie | 6500 mAh, 100 W | Plusieurs heures de génération continue, avec un risque de bridage thermique. |

## 3. Les modèles visés

| Modèle | Total | Actifs/token | Experts routés | Fiabilité des chiffres |
|---|---|---|---|---|
| Qwen3.8-Max (2.4T-A95B), août 2026, poids ouverts | 2 400 Md | 95 Md | 512, top-10 + 1 partagé | Sources secondaires concordantes |
| DeepSeek-V4-Pro, avril 2026, MIT | 1 600 Md | 49 Md | 384, top-6 + 1 partagé, 61 couches | Config HF relayée par plusieurs sources |
| DeepSeek-V4-Flash, avril 2026, MIT | 284 Md | 13 Md | 256, top-6 + 1 partagé, 43 couches, experts en FP4 natif | Docs NVIDIA + Raschka |
| Qwen3.8-Flash-Next | 125 Md | ~6 Md | inconnu (512 / top-10 supposé) | **Non vérifié** |
| Qwen3.6-35B-A3B, Apache 2.0 | 35 Md | 3 Md | 256, top-8 + 1 partagé, 40 couches | Carte du modèle |

Le point décisif : **seuls 2 à 4 % des paramètres servent à chaque token**. C'est ce qui rend
envisageable un modèle de 150 Go sur un téléphone de 12 Go.

## 4. La physique du problème

Pour générer un token, il faut lire tous les poids actifs une fois. Le temps par token vaut donc
environ :

```
octets lus en RAM / débit RAM  +  octets lus en flash / débit flash
```

On répartit les poids ainsi :
- **Non routés** (attention, embeddings, expert partagé) : utilisés à chaque token, ils doivent
  rester en RAM.
- **Experts routés** : stockés sur la flash. La RAM restante sert de cache. Un expert présent dans le
  cache coûte un accès RAM, un expert absent coûte une lecture de flash 20 fois plus lente.

Le taux de succès du cache décide de tout. On calcule deux scénarios :
- **pessimiste** : les experts sont utilisés uniformément, et le taux de succès vaut la fraction des
  experts en cache. C'est le comportement que l'équilibrage de charge de DeepSeek cherche à produire,
  ce qui le rend défavorable au cache.
- **optimiste** : l'usage est concentré, et le taux de succès vaut la racine carrée de cette fraction.

### Résultats estimés (12 Go, 8 Go utiles, RAM 15 Go/s, flash 0,8 Go/s, 440 Go libres)

| Modèle | Quant | Disque | Tient ? | Non-routés en RAM ? | Cache | tok/s (pess. → opt.) | Flash lue / token |
|---|---|---:|:---:|:---:|---:|---:|---:|
| Qwen3.6-35B-A3B | Q4_K_M | 21 Go | oui | oui | 32 % | 1,4 → 2,0 | 0,42 Go |
| Qwen3.6-35B-A3B | Q3_K_M | 17 Go | oui | oui | 39 % | 1,8 → 2,5 | 0,31 Go |
| Qwen3.6-35B-A3B | IQ2_XXS | 10 Go | oui | oui | 73 % | 4,4 → 6,0 | 0,07 Go |
| DeepSeek-V4-Flash | FP4 natif | 151 Go | oui | oui | 2,4 % | 0,22 → 0,25 | 3,4 Go |
| DeepSeek-V4-Flash | IQ2_XXS | 77 Go | oui | oui | 4,9 % | 0,41 → 0,49 | 1,6 Go |
| DeepSeek-V4-Pro | Q4_K_M | 960 Go | **NON** | non | — | — | 21,9 Go |
| DeepSeek-V4-Pro | IQ1_M | 359 Go | oui | **NON** (14,6 Go) | 0 % | 0,06 | 12,5 Go |
| Qwen3.8-Max | IQ1_M | 544 Go | **NON** | non | — | — | 32 Go |

La sortie complète de `python3 faisabilite.py` contient aussi Qwen3.8-Flash-Next (~0,5 à 1,5 tok/s).

**Contrôle du modèle de coût.** Avec les paramètres d'un téléphone haut de gamme (flash 3 Go/s,
RAM 40 Go/s), le calculateur prédit 4,6 à 6,4 tok/s pour Qwen3.6-35B, 1,7 à 2,1 pour Qwen3.8-Flash-Next
et 0,7 à 0,9 pour DeepSeek-V4-Flash. Le projet BigMoeOnEdge annonce, sur un Android de 12 Go,
**5-6, 2-4 et 1 tok/s**. Ces chiffres sont déclarés par l'auteur, mais l'ordre de grandeur concorde.

**Lecture du prompt (prefill).** Un lot de 512 tokens active presque tous les experts. Avec le
streaming, chaque lot relit donc tout le modèle depuis la flash : environ 20 s pour Qwen3.6-35B en Q3
et ~100 s pour DeepSeek-V4-Flash en 2 bits, **par lot de 512 tokens de prompt**. Les longs contextes
et le RAG sont coûteux sur ce téléphone.

## 5. Pistes réelles qui existent déjà

| Piste | Ce que c'est | Intérêt pour nous |
|---|---|---|
| **llama.cpp + mmap** | Le modèle est projeté en mémoire, et Linux garde en cache de pages ce qui a servi récemment. Fonctionne dans Termux sans root. | **Notre référence de départ** (script `03`). Cache LRU « gratuit », mais pas conçu pour les experts. |
| **BigMoeOnEdge** ([github.com/Helldez/BigMoeOnEdge](https://github.com/Helldez/BigMoeOnEdge), Apache-2.0, basé sur llama.cpp) | Les experts sont lus depuis la flash en `pread` + `O_DIRECT`. Cache RAM des experts les plus utilisés, prédiction de la couche suivante pour le préchargement, sortie identique au modèle complet. Android, iOS (expérimental), PC. | **La piste la plus avancée, et déjà sur Android.** Il faut la tester sur ce téléphone avant d'écrire quoi que ce soit. Ses chiffres sont déclarés par l'auteur. |
| OpenBMB llama.cpp-omni | « Lookahead Expert Scheduling » : préchargement prédictif des experts. | Idée à reprendre pour masquer la latence de la flash. |
| PowerInfer-2 (2024), « LLM in a Flash » (Apple, 2023), EdgeMoE (2023), offloading MoE de Mixtral (Eliseev & Mazur, 2023), HOBBIT (2024) | Travaux de recherche sur l'inférence depuis la flash : cache d'experts, préchargement, précision variable par expert. | Base théorique. Références de mémoire, à relire avant de s'en servir. |
| Élagage d'experts (type REAP, Cerebras 2025) | Supprimer les experts peu utiles pour un domaine (français, code…). | Réduit la taille sur disque et augmente la part du modèle en cache. |
| Demande d'ajout à Google AI Edge Gallery (issue #1624, 4 déc. 2026) | Demande de streaming d'experts dans LiteRT-LM. | Montre que le sujet est d'actualité. Aucune solution officielle pour l'instant. |

## 6. Ce que notre méthode peut apporter

L'objectif réaliste est de prendre **DeepSeek-V4-Flash** et de le faire passer de ~0,3 à ~1 tok/s
sur ce téléphone, et de rendre **Qwen3.6-35B** confortable (5 tok/s ou plus) sans le dégrader en 2 bits.
Leviers, du plus sûr au plus risqué :

1. **Mesurer avant d'optimiser.** On enregistre les experts choisis par token sur de vraies
   conversations, ce qui donne le vrai taux de succès du cache et la localité réelle. Ce sont les
   inconnues du §4, et un simulateur hors ligne permet ensuite de comparer les politiques de cache
   (LRU, LFU, fréquence par domaine).
2. **Précision mixte selon la fréquence d'usage.** Les experts « chauds » restent en RAM en Q4, les
   experts « froids » sont stockés sur la flash en 2-3 bits. On lit moins d'octets en flash et la
   qualité tient sur ce qui sert le plus (idée proche de EdgeMoE et HOBBIT).
3. **Élagage par domaine.** Si l'usage est surtout le français et le code, on retire 30 à 50 % des
   experts rarement choisis. Le disque baisse et le cache couvre une plus grande part du modèle. La
   perte de qualité est à mesurer sur nos propres tests.
4. **Réduire le top-k à l'exécution** (6 → 4 experts chez DeepSeek) : un tiers de lectures flash en
   moins, au prix d'une perte de qualité à mesurer.
5. **Routage conscient du cache.** Quand deux experts ont des scores très proches, on préfère celui
   qui est déjà en RAM. C'est le levier le plus prometteur et le plus risqué pour la qualité.
6. **Préchargement de la couche suivante** pendant le calcul de la couche courante (BigMoeOnEdge et
   llama.cpp-omni le font déjà), réglé pour l'UFS 2.2 : taille de lecture et profondeur de file.

Même en cumulant tout, la flash à ~0,8 Go/s reste un mur. **Environ 1 tok/s est le plafond réaliste
pour DeepSeek-V4-Flash sur ce téléphone.** DeepSeek-V4-Pro et Qwen3.8-Max restent hors de portée.

## 7. Pièges pratiques sur Android / HyperOS

- **Termux** doit venir de F-Droid ou GitHub (la version Play Store est obsolète). Batterie de
  Termux réglée sur « Aucune restriction », et `termux-wake-lock` pendant les calculs.
- **Tueur de mémoire (LMK)** : au-delà de ~8 Go utilisés, Android tue des processus. Il faut rester
  sous ce budget, cache d'experts compris.
- **Stocker les modèles dans `$HOME` de Termux**, pas sur `/sdcard`, qui passe par une couche FUSE
  plus lente.
- **Téléchargements énormes** : 77 à 151 Go pour DeepSeek-V4-Flash, à faire en Wi-Fi sur le
  téléphone ou à copier depuis un PC (lent en USB 2.0).
- **Bridage thermique** : il faut mesurer la vitesse sur 10 minutes, pas sur 30 secondes.
- **Usure de la flash** : la lecture n'use pas la flash, seule l'écriture l'use. Le streaming ne fait
  que lire.

## 8. Feuille de route

| Phase | Contenu | État |
|---|---|---|
| 0 | Étude de faisabilité, calculateur, scripts de mesure | **Fait** (ce dossier) |
| 1 | Sur le téléphone : `01_installer.sh`, `02_mesurer_telephone.sh`, puis recaler `faisabilite.py` avec les vrais débits | À faire, demande d'avoir le téléphone en main |
| 2 | Référence : Qwen3.6-35B-A3B Q3_K_M avec llama.cpp et mmap (`03_qwen35b_reference.sh`) | À faire |
| 3 | Même modèle avec BigMoeOnEdge, puis comparaison | À faire |
| 4 | DeepSeek-V4-Flash en 2-3 bits avec BigMoeOnEdge : premier « très gros modèle » sur le téléphone | À faire |
| 5 | Traces de routage, puis simulateur de cache, puis leviers 2 à 5 du §6, avec mesure de qualité à chaque étape | Recherche |

## 9. Si « le plus gros modèle possible » reste l'objectif

Le logiciel ne compensera pas l'UFS 2.2. Un téléphone avec **16 à 24 Go de LPDDR5X et de l'UFS 4.0**
(classe Snapdragon 8 Elite) multiplie la vitesse par ~3 à 4 sur ces calculs. DeepSeek-V4-Flash
passerait d'environ 0,2-0,5 à environ 0,8-1,7 tok/s, avec la même méthode. Avec `faisabilite.py`, on
peut simuler n'importe quel appareil avant de l'acheter :

```bash
python3 faisabilite.py --ram-gb 24 --flash-gbs 3.5 --ram-gbs 50 --stockage-gb 950
```

## Sources

- Fiche et FAQ Xiaomi (LPDDR4X, UFS 2.2, pas d'extension) : [mi.com specs](https://www.mi.com/global/product/redmi-note-15-pro-plus-5g/specs/), [FAQ](https://www.mi.com/global/support/faq/details/KA-651624/)
- Test et fiche GSMArena (cœurs, USB 2.0) : [test](https://www.gsmarena.com/redmi_note_pro_plus-review-2913.php), [fiche](https://www.gsmarena.com/xiaomi_redmi_note_15_pro+_5g_(global)-14326.php)
- Snapdragon 7s Gen 4 : [Qualcomm](https://www.qualcomm.com/smartphones/products/7-series/snapdragon-7s-gen-4-mobile-platform), [Notebookcheck](https://www.notebookcheck.net/Qualcomm-Snapdragon-7s-Gen-4-Processor-Benchmarks-and-Specs.1177798.0.html)
- Qwen3.8-Max 2.4T-A95B : [The Open Weights](https://theopenweights.com/news/qwen3-8-2-4t-a95b-ohbw), [pasqualepillitteri.it](https://pasqualepillitteri.it/en/news/9671/qwen3-8-max-95b-active-params-benchmarks)
- Qwen3.6-35B-A3B : [Raschka, galerie d'architectures](https://sebastianraschka.com/llm-architecture-gallery/models/qwen3-6-35b-a3b/), [GGUF Unsloth](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF)
- DeepSeek-V4 : [NYU Shanghai RITS](https://rits.shanghai.nyu.edu/ai/deepseek-releases-v4-open-source-1-6t-moe-with-1m-context/), [NVIDIA NeMo (V4-Flash)](https://docs.nvidia.com/nemo/automodel/v0.4/model-coverage/large-language-models/deep-seek-v-4-flash), [NVIDIA NIM](https://docs.api.nvidia.com/nim/reference/deepseek-ai-deepseek-v4-flash), [Raschka (V4-Pro)](https://sebastianraschka.com/llm-architecture-gallery/models/deepseek-v4-pro/), [carte HF V4-Pro](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro), [GGUF Unsloth V4-Flash](https://huggingface.co/unsloth/DeepSeek-V4-Flash-GGUF)
- Streaming d'experts sur téléphone : [BigMoeOnEdge](https://github.com/Helldez/BigMoeOnEdge), [Google AI Edge Gallery #1624](https://github.com/google-ai-edge/gallery/issues/1624)

*Limite de cette étude : les pages Hugging Face et la plupart des sites n'étaient pas accessibles
depuis l'environnement de travail. Les architectures viennent de résultats de recherche
recoupés, pas des `config.json` lus directement. Les vitesses de BigMoeOnEdge sont celles annoncées
par son auteur.*
