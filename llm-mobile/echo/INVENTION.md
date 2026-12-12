# ÉCHO : stocker les réponses des experts, pas les experts

*Carnet d'invention, démarré le 10 décembre 2026. On avance pas à pas : chaque étape examine ce qui
existe, en tire la faille, puis la teste sur un vrai modèle avant de passer à la suite.*

## Étape 0 : ce qui existe, et la faille de chacun

| Ce qui existe | Ce que ça fait | La faille qu'on exploite |
|---|---|---|
| Quantification (GGUF, 1-4 bits) | Compresse chaque poids séparément | Le coût par token reste proportionnel aux poids actifs. Plancher vers 2 bits, sous lequel la qualité casse (Flash-MoE : en 2 bits, le JSON et les appels d'outils ne marchent plus). |
| Distillation vers un petit modèle | Copie le comportement d'un géant dans un petit | La mémoire des faits est proportionnelle aux paramètres : un petit modèle oublie. |
| **Streaming d'experts depuis la flash** (Flash-MoE : 397B « sur iPhone » ; BigMoeOnEdge ; PowerInfer-2) | Ne lit que les experts choisis pour chaque token | **On transporte la machine pour obtenir un résultat minuscule.** Un bloc d'experts ajoute au flux interne un seul vecteur (4 096 nombres ≈ 4-8 Ko), mais il faut lire 25 à 200 Mo de poids pour le calculer. Ratio : ~10 000. |
| Deviner les experts à l'avance (préchargement) | Lire les experts avant d'en avoir besoin | **Ça ne marche pas** : Flash-MoE mesure 25 % de bonnes prédictions temporelles, 31 % pour un petit réseau prédicteur, et −38 % de vitesse avec un routage anticipé. Le choix des experts dépend de l'état interne, connu au dernier moment. |
| Moins d'experts par token (K réduit) | Moins de lectures | Le modèle casse : charabia à K=2 et « !!!! » à K=4 sur le 397B entraîné avec K=10 (Flash-MoE, iPhone). |
| Cache des experts « chauds » | Garder en RAM les experts fréquents | L'équilibrage de charge, voulu à l'entraînement, rend l'usage des experts uniforme : le cache rate souvent. |
| Mémoires par table (MoLE 2025, Engram de DeepSeek 2026) | Remplacer une partie du réseau par des lectures de table à adresse connue d'avance | **La bonne primitive pour la flash** (petites lectures, adresse connue tôt). Mais il faut entraîner un modèle neuf conçu ainsi. Personne ne convertit un géant existant, et ces tables sont pensées pour la RAM d'un serveur, pas pour la flash d'un téléphone. |

**Constat d'ensemble.** Toutes ces méthodes viennent du monde des GPU, où la capacité mémoire est
rare et le calcul abondant. Un téléphone est dans la situation inverse : **la capacité est presque
gratuite** (512 Go de flash) et **la bande passante est rare** (~0,8 Go/s en UFS 2.2). On doit donc
échanger du calcul et de la bande passante contre de la capacité, autrement dit **précalculer**.

## L'idée : ÉCHO

**Compiler chaque bloc d'experts d'un modèle géant en une table « clé → vecteur de sortie ».**

1. **Compilation, une seule fois, sur un PC.** On fait tourner le géant (DeepSeek, Qwen) sur un grand
   corpus. Pour chaque bloc d'experts, on note la clé de chaque token et le vecteur que le bloc a
   réellement ajouté, puis on range dans la table la moyenne par clé. Pas d'entraînement : c'est une
   moyenne, qu'on pourra affiner plus tard.
2. **Exécution sur le téléphone.** Le « noyau » (attention, expert partagé, embeddings) reste en
   RAM. Chaque bloc d'experts devient **une lecture de quelques Ko sur la flash** au lieu de dizaines
   de Mo.
3. **Des clés connues tôt.** La clé la plus simple est faite des derniers tokens (n-gramme). Elle est
   connue dès que le token est choisi, avant tout calcul. On peut donc lire en **une seule lecture
   contiguë** les vecteurs de toutes les couches pour ce token, sans rien deviner.
4. **Repli** quand une clé n'a jamais été vue : trigramme, puis bigramme, puis token seul, comme un
   modèle de langue n-gramme classique.
5. **Correction résidente** : une petite matrice par couche, en RAM, corrige ce que la table ne capte
   pas à partir de l'état interne réel.

**Ordre de grandeur pour DeepSeek-V4-Flash** (43 couches, vecteurs de 4 096 valeurs) : un token lit
43 × 4 Ko ≈ 176 Ko sur la flash, contre ~1,6 à 3,4 Go aujourd'hui, soit **~10 000 fois moins**. La
flash cesse d'être le goulot et le noyau en RAM fixe la vitesse.

**Ce qui est nouveau, à notre connaissance** (recherche d'antériorité encore à faire) :
(a) on **convertit un géant déjà entraîné** au lieu d'en entraîner un neuf ;
(b) la disposition des tables est **pensée pour la flash** : une lecture contiguë par token ;
(c) on **troque assumément de la capacité contre de la bande passante**, un échange absurde sur GPU
et naturel sur téléphone.

**Le risque principal**, qu'on teste en premier : la sortie d'un bloc d'experts dépend de tout le
contexte, pas seulement des derniers tokens. Si une table par n-gramme n'en capte qu'une petite
partie, l'idée ne vaut que pour certaines couches.

## Étape 1 : l'hypothèse fondatrice tient-elle sur un vrai modèle ?

**Montage.** Modèle : Granite 3.1 1B-A400M d'IBM, un vrai MoE ouvert (24 couches, 32 experts par
couche, 8 actifs par token, vecteurs de 1 024 valeurs). Compilation : 327 680 tokens (WikiText-103
et code Python de la bibliothèque standard). Test : 51 200 tokens de **documents jamais vus**
(validation WikiText et autres fichiers Python). On suit 6 couches : 0, 3, 7, 11, 17 et 23.

Scripts : `collecter.py` (traces), `analyser.py` (R²), `evaluer.py` et `combinaisons.py`
(perplexité). Résultats bruts : dossier `resultats/`.

### 1a. Part de la sortie du bloc expliquée par la clé (R² sur le test)

| Couche | token | bigramme | trigramme | k-means 2048 | matrice | matrice + trigramme |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | **0,92** | 0,94 | 0,94 | 0,66 | 0,90 | **0,97** |
| 3 | 0,20 | 0,39 | 0,42 | 0,27 | 0,36 | 0,58 |
| 7 | 0,04 | 0,29 | 0,32 | 0,67 | 0,65 | 0,69 |
| 11 | 0,09 | 0,13 | 0,14 | 0,17 | 0,26 | 0,30 |
| 17 | 0,26 | 0,32 | 0,33 | 0,25 | 0,28 | 0,44 |
| 23 | 0,00 | 0,35 | 0,40 | **0,99** | 0,95 | 0,96 |

Seuls 34 % des trigrammes du test ont été vus pendant la compilation, et 68 % des bigrammes. Une
compilation réelle sur des milliards de tokens couvrirait bien plus.

### 1b. Le vrai juge : perplexité du modèle avec le bloc remplacé (intact : 7,50)

| Couche remplacée | bloc supprimé | table trigramme | matrice | matrice + table |
|---:|---:|---:|---:|---:|
| 0 | 938,7 | 9,58 | 12,68 | **7,75** |
| 3 | 8,19 | 7,85 | 7,94 | **7,78** |
| 7 | 7,93 | **7,80** | 7,86 | 7,83 |
| 11 | 7,73 | 7,70 | 7,68 | **7,66** |
| 17 | 8,44 | 7,97 | 8,13 | **7,93** |
| 23 | 10,70 | **10,25** | 15,31 | 14,28 |

| Plusieurs couches remplacées en même temps | Perplexité |
|---|---:|
| 0 et 3 (matrice + table) | **8,05** (+7 %) |
| 0, 3, 7, 11, 17 (matrice + table), 23 intacte | 9,63 (+28 %) |
| les 6, matrice + table | 17,43 |
| les 6, table trigramme | 24,33 |
| les 6, matrice seule | 40,29 |

### Ce que l'étape 1 nous apprend

1. **L'hypothèse tient pour les premières couches.** Le bloc d'experts de la couche 0 est vital
   (perplexité 939 sans lui), et une table indexée par les derniers tokens plus une petite matrice le
   remplacent presque parfaitement (7,75 contre 7,50). Ces couches sont « lexicales » : elles
   réagissent surtout aux mots eux-mêmes. Engram de DeepSeek place lui aussi sa mémoire en début de
   réseau.
2. **Au milieu du réseau, la table capte environ la moitié du travail**, ce qui est utile mais
   insuffisant. Ces couches dépendent du contexte long, que trois tokens ne résument pas.
3. **Les erreurs s'additionnent.** Remplacer cinq couches coûte +28 %. Des tables « moyennes »
   compilées couche par couche ne tiennent pas quand on les empile : chaque table reçoit des entrées
   déjà un peu déformées par les précédentes.
4. **La part de variance expliquée trompe.** En couche 23, k-means explique 99 % de la variance
   mais n'aide pas la prédiction, et la matrice (95 %) la dégrade. Ce qui compte pour le mot suivant
   se cache dans de petites directions. Il faut juger chaque substitut sur la prédiction finale,
   jamais sur la ressemblance.

### Conséquence pour la méthode

Une moyenne par clé est un bon **point de départ**, pas un aboutissement. L'étape 2 doit **ajuster
les tables directement sur la prédiction finale du modèle** (distillation : les tables apprennent à
faire produire au modèle les mêmes probabilités que l'original), toutes couches ensemble, pour
corriger l'accumulation des erreurs. Les tables sont des paramètres « creux » : chaque token ne
touche que quelques lignes, donc cet ajustement reste bon marché par rapport à l'entraînement d'un
modèle.

## Antériorité : ce qui est proche

- **MoLE** (2025) : experts transformés en tables indexées par le token, mais il faut l'avoir
  prévu dès l'entraînement.
- **Engram** (DeepSeek, janvier 2026) : mémoire n-gramme entraînée avec le modèle.
- **Memory Grafting** (Microsoft, mai 2026) : remplit une table n-gramme avec les états cachés d'un
  modèle donneur, pour **pré-entraîner** un nouveau modèle.
- **STEM** et les « per-layer n-gram embeddings » (décembre 2026) : même famille d'idées.

ÉCHO se distingue en **convertissant le géant lui-même**, sans pré-entraînement : chaque bloc
d'experts est remplacé par la table de ses propres réponses, ajustée ensuite. Le stockage est pensé
pour la flash d'un téléphone. L'espace devient cependant encombré : il faudra lire ces articles en
entier avant toute revendication.

## Étape 2 : calibrer les tables sur la prédiction finale, puis les quantifier

**Montage.** On remplace ensemble les blocs d'experts des couches 0, 3, 7, 11 et 17 par
`matrice + table n-gramme`. La matrice, son biais et les lignes de table deviennent entraînables, et
tout le reste du modèle est figé. Objectif : que le modèle modifié donne les mêmes probabilités de
mot suivant que l'original (divergence KL). Script : `calibrer.py`.

Contrainte de cet environnement (15 Go de RAM) : on n'a gardé que les n-grammes vus au moins 2 fois,
soit 80 645 lignes par couche. Ça handicape le départ : 11,42 au lieu de 9,63 avec toutes les clés
(étape 1).

**Réglages essayés** (journaux dans `resultats/`) :
- v1 : pas élevés, une séquence par mise à jour. Le test descend vite (11,42 → **9,31** à 160 pas),
  puis remonte (9,67 à 320 pas) : c'est instable.
- v2 et v3 : pas plus petits et gradients accumulés. Trop lents, et la validation était biaisée :
  elle ne contenait que du code, parce que le corpus est rangé « wiki puis code ».
- v4 : réglages de v1, validation tirée au hasard, meilleur état conservé. Validation 10,37 → 9,97,
  puis plateau et dérapage final à 11,13.

**Résultat retenu (v4, meilleur état, documents de test jamais vus) :**

| | Perplexité |
|---|---:|
| Modèle original | 7,51 |
| ÉCHO sur 5 couches, tables compilées (moyennes) | 11,42 |
| ÉCHO sur 5 couches, **après calibration** | **10,21** |

La calibration réduit l'écart d'environ 31 % (jusqu'à 54 % dans la v1, à un point non choisi),
mais l'entraînement reste instable.

### Quantification des tables calibrées (une échelle par ligne)

| Précision | Perplexité | Lecture par token et par couche | Taille des 5 tables |
|---|---:|---:|---:|
| 16 bits | 10,21 | 2 Ko | 0,83 Go |
| 8 bits | 10,23 | 1 Ko | 0,41 Go |
| 4 bits | 10,28 | 0,5 Ko | 0,21 Go |
| 3 bits | 10,37 | 0,38 Ko | 0,16 Go |

**Les tables supportent très bien la quantification** : en 4 bits, la perplexité ne bouge que de
0,7 %. Une erreur d'arrondi sur une ligne de table reste locale, alors que sur un poids d'expert
elle se propage dans des multiplications en chaîne.

**Ordre de grandeur des lectures.** Sur ce modèle, un bloc d'experts lit par token 8 experts × 1,5 M
de poids, soit ~6 Mo en 4 bits. ÉCHO lit 0,5 Ko sur la flash, plus une matrice de 1 Mo **toujours en
RAM**. C'est **~12 000 fois moins** de lecture flash par couche remplacée.

### Bilan après deux étapes

- ✅ **Couches de début** : remplaçables presque sans perte (couche 0 : 7,75 contre 7,50).
- ✅ **Quantification** : quasi gratuite sur les tables, jusqu'à 4 bits.
- ✅ **Lectures flash** : divisées par ~10 000 sur chaque couche remplacée.
- ⚠️ **Plusieurs couches à la fois** : +36 % de perplexité après calibration pour 5 couches sur 24.
  C'est encore trop pour un usage réel.
- ⚠️ **Calibration** : utile mais instable. Il faudra de vrais réglages (planning de pas, plus de
  données, toutes les clés).

### Pistes pour l'étape 3

1. **Ne plus élaguer et compiler sur beaucoup plus de texte.** Avec seulement 327 000 tokens, 66 %
   des trigrammes du test sont inconnus. Une compilation sur des milliards de tokens, faite sur PC,
   est le levier le plus simple.
2. **ÉCHO hybride.** Tables pour les couches « lexicales » (début de réseau), vrais experts lus en
   flash pour les autres. Le gain est alors proportionnel au nombre de couches converties. Il faut
   mesurer cette proportion sur toutes les couches, pas seulement 6.
3. **Clé enrichie pour les couches du milieu.** Ajouter au n-gramme un petit code de contexte
   calculé tôt dans le réseau, connu à l'avance et donc lisible sans attente.
4. **Passer à un modèle plus grand** (Qwen3.6-35B-A3B, puis DeepSeek-V4-Flash) une fois la recette
   stabilisée. La compilation se fait sur PC ; seules les tables vont sur le téléphone.

## Étape 3 : quelle part du modèle peut-on convertir ?

**Montage.** Les 24 couches sont mesurées une par une. Les tables sont compilées par moyenne, sans
calibration, avec **toutes les clés** et des valeurs en **4 bits**. Le meilleur substitut est choisi
sur un jeu de sélection (séquences test 32 à 63, intact : 9,00) et la courbe cumulée est mesurée
sur un jeu de rapport distinct (séquences 0 à 31, intact : 7,51). Script : `toutes_couches.py`,
résultats : `resultats/toutes_couches.json`.

### 3a. Coût de chaque couche convertie seule (meilleur substitut)

| Couches | Coût en perplexité | Lecture |
|---|---|---|
| 0, 3, 4, 8, 9, 10, 11, 12, 13, 14 | **+1,3 à +2,4 %** | faciles |
| 6, 7, 15, 16 | +2,9 à +4,2 % | assez faciles |
| 1, 2, 17, 18, 19 | +5 à +8 % | moyennes |
| 20, 21, 22 | +10 à +15 % | difficiles |
| **5** | **×12** (bloc supprimé : perplexité 204 635) | intouchable |
| **23** | +87 % (pire que supprimer le bloc) | intouchable |

La couche 5 est un cas à part. Sans son bloc d'experts, le modèle s'effondre complètement, sans
doute parce qu'elle fabrique les « activations massives » dont le réseau se sert comme repères
internes. Une table ne la remplace pas. La couche 23 aussi résiste : sa sortie tient dans quelques
grandes dimensions que le 4 bits abîme.

Chaque table de couche pèse 179 Mo en 4 bits, avec toutes les clés vues sur 327 000 tokens.

### 3b. Courbe cumulée : on convertit les couches de la plus facile à la plus difficile

| Couches converties | Perplexité (intact 7,51) | Écart |
|---:|---:|---:|
| 1 | 7,77 | +3 % |
| 2 | 7,91 | +5 % |
| 3 | 8,20 | +9 % |
| 4 | 8,65 | +15 % |
| 5 | 9,09 | +21 % |
| 6 | 9,64 | +28 % |
| 8 | 10,95 | +46 % |
| 10 | 13,10 | +74 % |
| 12 | 15,21 | ×2 |
| 15 | 22,38 | ×3 |
| 18 | 32,13 | ×4,3 |

Mesure arrêtée à 18 couches par un redémarrage de la machine. Les 6 restantes sont les plus
difficiles.

### Ce que l'étape 3 nous apprend

1. **Prises une à une, la plupart des couches se remplacent bien** : 14 couches sur 24 coûtent
   moins de 4,5 %.
2. **Les erreurs s'additionnent bien plus vite que leur somme.** Les 6 premières couches coûtent
   ~10 % si on additionne leurs coûts individuels, mais **+28 %** quand on les convertit ensemble.
   Chaque table pousse un peu l'état interne hors de ce qu'ont vu les tables suivantes, et l'écart
   s'amplifie. C'est **le** verrou de la méthode, et c'est ce que la calibration conjointe
   (étape 2) cherche à corriger.
3. **Deux couches sont intouchables** (5 et 23). Toute version finale gardera de vrais experts
   pour elles.
4. **Bilan chiffré honnête de la recette actuelle** (moyennes compilées sur 327 000 tokens, sans
   calibration) : à moins de 5 % de perte, on convertit **2 couches sur 24**. Les lectures flash des
   experts baissent alors d'environ 8 %. On est loin d'un « modèle énorme qui tourne facilement ».

### Pistes pour l'étape 4

1. **Table + 1 vrai expert.** Garder le seul expert le plus fort (sur les 8 choisis) et laisser la
   table fournir le reste. On lit 8 fois moins d'experts, et l'expert conservé ancre la sortie sur
   l'état réel, ce qui devrait freiner la dérive cumulée du point 2. C'est le prochain test à faire :
   un compromis entre ÉCHO pur et les experts complets.
2. **Calibration conjointe sur de nombreuses couches**, avec un vrai réglage : planning des pas,
   plus de données, toutes les clés. L'étape 2 a montré qu'elle réduit l'écart de 31 % sur 5
   couches.
3. **Compilation massive.** Aujourd'hui 66 % des trigrammes du test sont inconnus. Sur PC, avec des
   milliards de tokens, la couverture et la qualité des moyennes montent fortement.

## Étape 4 : table + k vrais experts (`hybride.py`)

On ne calcule que les k experts les plus forts sur les 8 choisis par le routeur, avec leurs poids
d'origine, et une table 4 bits fournit le reste de la sortie du bloc :
`sortie ≈ Σ_{i≤k} w_i·Expert_i(x) + table[clé]`. Deux clés sont comparées : le trigramme, et une
clé de **routage** (token → token + 2e expert → token + 2e et 3e experts non calculés).
Témoin « k seul » : les k experts, poids renormalisés, sans table. C'est ce que fait la réduction
de K dans Flash-MoE, qui y donne du charabia.

### 4a. Chaque couche seule (jeu de sélection, intact : 9,00)

| Couche | 1 expert seul | 1 expert + table | 2 experts seuls | 2 experts + table |
|---|---|---|---|---|
| 0 | 201,6 | 9,83 (+9,2 %) | | |
| 1 | 89,8 | 9,81 (+9,0 %) | 19,7 | 9,74 (+8,2 %) |
| 2 | 15,2 | 9,49 (+5,5 %) | | |
| 3 | 11,2 | 9,27 (+3,0 %) | | |
| 4 | 11,6 | 9,15 (+1,7 %) | | |
| 5 | 9,84 | 9,16 (+1,7 %) | 9,24 | 9,06 (+0,7 %) |
| 6 | 10,4 | 9,14 (+1,6 %) | | |
| 7 | 11,9 | 9,19 (+2,2 %) | | |
| 8 | 11,1 | 9,06 (+0,7 %) | 9,66 | 9,04 (+0,4 %) |
| 9 | 11,5 | 9,12 (+1,4 %) | | |
| 10 | 10,9 | 9,15 (+1,7 %) | | |
| 11 | 11,0 | 9,13 (+1,4 %) | 9,65 | 9,10 (+1,1 %) |
| 12 | 11,1 | 9,18 (+2,0 %) | | |
| 13 | 11,2 | 9,14 (+1,6 %) | | |
| 14 | 11,4 | 9,18 (+2,0 %) | 9,84 | 9,15 (+1,6 %) |
| 15 | 12,4 | 9,26 (+2,9 %) | | |
| 16 | 12,3 | 9,17 (+1,9 %) | | |
| 17 | 13,1 | 9,22 (+2,5 %) | 10,0 | 9,11 (+1,2 %) |
| 18 | 14,1 | 9,27 (+3,0 %) | | |
| 19 | 13,4 | 9,31 (+3,4 %) | | |
| 20 | 13,8 | 9,38 (+4,2 %) | 10,3 | 9,19 (+2,1 %) |
| 21 | 14,5 | 9,41 (+4,6 %) | | |
| 22 | 16,6 | 9,44 (+4,9 %) | 10,9 | 9,21 (+2,4 %) |
| 23 | 23,9 | 11,71 (+30 %) | 13,4 | 10,51 (+17 %) |

Les deux clés font jeu égal : le trigramme gagne sur les couches basses, le routage sur
plusieurs couches du milieu. Écart typique : moins de 0,5 %.

### 4b. Courbe cumulée, 1 expert + table (jeu de rapport, intact : 7,51)

| Couches converties | Étape 4 (1 expert + table) | Étape 3 (table seule) |
|---|---|---|
| 1 | 7,62 (+1,5 %) | 7,77 |
| 2 | 7,80 (+3,8 %) | 7,91 |
| 3 | 7,93 (+5,6 %) | 8,20 |
| 4 | 8,11 (+8,0 %) | 8,65 |
| 6 | 8,68 (+16 %) | 9,64 |
| 8 | 9,22 (+23 %) | 10,95 |
| 10 | 10,08 (+34 %) | 13,10 |
| 12 | 11,28 (+50 %) | 15,21 |

Mesure arrêtée à 12 couches : la pente était établie, et le temps de calcul est passé à l'étape 5.

### Ce que l'étape 4 nous apprend

1. **La table rend la réduction de K possible.** Garder 1 expert sur 8 sans table coûte +10 à
   +2 100 % par couche. Avec la table, cela coûte +0,7 à +5 % sur 21 couches sur 24. C'est
   exactement le point où Flash-MoE échouait.
2. **La couche 5, intouchable à l'étape 3 (table seule : 111), passe à +1,7 %.** L'expert réel
   porte les activations géantes que la table ne savait pas produire.
3. **La dérive cumulée est freinée, pas vaincue.** À nombre de couches égal, la perte est environ
   divisée par deux par rapport à l'étape 3, mais elle accélère toujours. À moins de 5 % de perte,
   on convertit 2 à 3 couches. À +50 %, on en convertit 12 (et les lectures d'experts baissent
   alors d'environ 44 %).

## Étape 5 : deux tentatives contre la dérive cumulée (`sequentiel.py`)

### 5a. Compilation séquentielle « correctrice » : échec

Idée : compiler les couches dans l'ordre de profondeur en propageant deux flux sur tout le
corpus (intact, et dévié par les couches déjà converties). La cible de chaque table devient « ce
qu'il faut ajouter au flux dévié pour retomber sur le flux intact ». La table rattrape donc la
dérive accumulée en amont.

Chaîne de calcul vérifiée : le calcul couche par couche reproduit exactement le modèle (écart
0,0). Une couche seule redonne les valeurs de l'étape 4 (couche 8 : 9,072 contre 9,060 ; couche 5 :
9,165 contre 9,156). Le témoin naïf sur 12 couches donne 11,37, contre 11,28 pour la courbe de
l'étape 4.

| 12 couches converties (4 à 14, plus 16) | Écart du flux (train) | Perplexité (rapport) |
|---|---|---|
| Naïf, tables 4 bits | 0,56 | 11,37 |
| Correctif, tables 4 bits | 0,22 | **125** |
| Naïf, 4 bits + 16 colonnes géantes en fp16 | – | **11,06** |
| Correctif, 4 bits + 16 colonnes géantes en fp16 | 0,20 | 14,5 |

Le correctif divise par trois l'écart du flux **sur l'entraînement**, mais il dégrade le texte
inconnu. La dérive dépend de toute la phrase, pas seulement des 3 derniers tokens. La table
l'apprend donc par cœur sur l'entraînement et applique sur le test des corrections fausses. C'est
du surapprentissage. **Piste écartée** sous cette forme.

### 5b. Découverte : les activations massives cassent la quantification 4 bits

Le 125 venait d'abord d'un défaut de stockage. Une ligne de table 4 bits a une seule échelle,
réglée sur sa plus grande valeur. Or ce modèle, comme la plupart des LLM, a quelques dimensions
« géantes », créées à la couche 5, des centaines de fois plus grandes que les autres. Dès
qu'une cible contient ces dimensions, toutes les autres tombent à zéro en 4 bits. Sur un exemple
synthétique, l'erreur relative passe de 97 % à 10 % en gardant les 4 colonnes géantes en fp16.

Correctif (`TableQ4(cascade, n_exc=16)`) : garder en fp16 les 16 colonnes de plus grande amplitude
(sur 1 024), soit environ 1,5 % de mémoire en plus. Gain sur la méthode de base (12 couches) :
**11,37 → 11,06**. C'est petit mais gratuit, et c'est le réglage à garder.

### 5c. Test d'échelle des données (`echelle.py`) : la compilation massive n'y changera presque rien

Table « 1 expert + trigramme » compilée avec une fraction croissante des 327 680 tokens
d'entraînement (sous-ensembles emboîtés, jeu de sélection, intact : 9,00) :

| Couche | 41 k tokens | 82 k | 164 k | 328 k |
|---|---|---|---|---|
| 3 | 9,39 (+4,3 %) | 9,36 | 9,36 | 9,27 (+3,0 %) |
| 10 | 9,16 (+1,8 %) | 9,15 | 9,15 | 9,16 (+1,8 %) |
| 18 | 9,30 (+3,3 %) | 9,29 | 9,30 | 9,28 (+3,1 %) |

Multiplier les données par 8 ne gagne que 0 à 1,3 point de pourcentage. La courbe est presque
plate. L'erreur restante ne vient donc pas d'un manque d'exemples. Elle vient de ce que la clé
(3 tokens et le routage) **ne détermine pas** la sortie : le même trigramme appelle des sorties
différentes selon le reste de la phrase. Compiler des milliards de tokens ne fermera pas cet
écart. C'est un mur structurel de toute approche « table indexée par une clé courte ».

## Bilan honnête après cinq étapes

**Ce qui marche, et c'est nouveau par rapport à Flash-MoE :**
- *1 expert sur 8 + une table de résidus 4 bits* remplace un bloc MoE pour +0,7 à +5 % de
  perplexité sur 21 couches sur 24, là où la simple réduction de K s'effondre (+10 à +2 100 %).
  Coût : 0,5 Ko de lecture flash par token et par couche pour la table, au lieu de 7 experts
  (~6 Mo à 4 bits pour un modèle de la taille de DeepSeek).
- Garder en fp16 les quelques colonnes « géantes » est indispensable dès que les tables portent
  le flux résiduel.

**Ce qui bloque :**
- Les erreurs des couches converties **s'amplifient** en traversant le réseau : 12 couches sur
  24 coûtent +47 % (11,06 contre 7,51), alors que chaque couche seule coûte ~2 %.
- Les deux remèdes testés échouent : la correction de dérive sur-apprend (14,5), et plus de
  données ne sert presque à rien (courbe plate).

**Ce que cela veut dire pour le « modèle énorme sur téléphone » :**
Sous sa forme actuelle, ÉCHO est un **compresseur partiel** : il permet de lire environ 40 % de
moins d'experts au prix d'une perte de qualité nette (+20 à +50 %). Il ne permet pas de faire
tenir un modèle de 300 à 1 600 milliards de paramètres sur un téléphone à qualité intacte.

**La seule piste restante qui attaque la cause** (la clé ne contient pas assez de contexte) :
une clé tirée de l'état caché lui-même, par exemple un hachage ou une quantification vectorielle
de x, plutôt que des tokens. C'est le principe de la mémoire produit-clé (PKM) ou d'Engram.
Mais il faut alors **ré-entraîner** le modèle avec ces mémoires, ce qui sort de la « compilation
sans entraînement » d'ÉCHO, et du calcul faisable ici sur CPU.

## Étape 6 : une clé tirée de l'état caché (`etat.py`)

Pour attaquer le mur structurel de l'étape 5c, on change la clé, sans rien réentraîner. On
quantifie vectoriellement x, l'entrée réelle du bloc MoE : k-means grossier à 256 centroïdes,
puis quantification produit à 2 × 256 centroïdes, soit 65 536 cellules. Cet état contient tout le
contexte de la phrase **et** la dérive due aux couches converties en amont. Sur téléphone, la clé
coûte une recherche de plus proche centroïde (~770 produits scalaires), bien moins qu'un expert.
Toujours 1 expert + table 4 bits + 16 colonnes géantes en fp16.

| Couche (sélection, intact 9,00) | trigramme | état (VQ → PQ → PQ+token) | token → token+VQ → token+PQ |
|---|---|---|---|
| 3 | **9,256** | 9,312 | 9,333 |
| 8 | 9,061 | **9,056** | 9,069 |
| 10 | 9,139 | **9,110** | 9,113 |
| 13 | **9,140** | 9,144 | 9,143 |
| 18 | **9,256** | 9,327 | 9,331 |
| 22 | 9,456 | **9,419** | 9,429 |

| 12 couches converties (rapport, intact 7,51) | Perplexité |
|---|---|
| trigramme / routage (étape 5b) | 11,06 |
| état | 11,07 |
| token + état | 11,07 |

**Résultat : aucune différence.** Même une clé qui « voit » l'état réel, dérive comprise, ne freine
pas l'accumulation. Cela réfute l'explication « la table ne voit pas la dérive ». La perte vient de
l'erreur de moyenne elle-même : chaque table remplace une réponse exacte par la moyenne de sa
cellule, et ce petit écart, d'environ 2 % par couche, s'amplifie en traversant les couches
suivantes, quelle que soit la façon d'indexer la table.

Conséquence : avec une table de moyennes, on ne peut gagner qu'en réduisant l'erreur de chaque
couche (garder plus de vrais experts, k=2), ou en entraînant les couches suivantes à tolérer
l'approximation (calibration conjointe, étape 2, ou réentraînement léger).

## Étape 7 : 2 experts + table, courbe cumulée (`hybride.py … courbe 2`)

Sur les 9 couches où k=2 a été mesuré, ordonnées de la plus facile à la plus difficile (rapport,
intact 7,51) :

| Couches | Ajoutée | 2 experts + table | 1 expert + table (étape 4, même nombre de couches) |
|---|---|---|---|
| 1 | 8 | 7,60 (+1,1 %) | 7,62 |
| 2 | 5 | 7,64 (+1,6 %) | 7,80 |
| 3 | 11 | 7,72 (+2,8 %) | 7,93 |
| 4 | 17 | 7,85 (+4,5 %) | 8,11 |
| 5 | 14 | 7,96 (+5,9 %) | 8,37 |
| 6 | 20 | 8,13 (+8,1 %) | 8,68 |
| 7 | 22 | 8,39 (+11,7 %) | 9,04 |
| 8 | 1 | 9,35 (+24 %) | – |
| 9 | 23 | 11,39 (+52 %) | – |

À **lectures d'experts égales**, k=2 vaut mieux que k=1. Avec 7 couches en k=2, on économise
7 × 6/8 ≈ 5,25 couches d'experts (~22 % des lectures) pour +11,7 %. Avec k=1, la même économie
(6 couches × 7/8) coûte +16 %. Les couches 1 et 23 sont à garder intactes.

## Bilan final

| Configuration | Lectures d'experts économisées | Perte de perplexité |
|---|---|---|
| 3 couches, 2 experts + table | ~9 % | +3 % |
| 5 couches, 2 experts + table | ~16 % | +6 % |
| 7 couches, 2 experts + table | ~22 % | +12 % |
| 12 couches, 1 expert + table (+ colonnes fp16) | ~44 % | +47 % |

ÉCHO tient sa promesse **locale** : une table de 0,5 Ko par token remplace 6 ou 7 experts sur 8
dans une couche, pour ~1-2 % de perte, là où la simple réduction de K s'effondre. Il ne tient pas
sa promesse **globale**. Les erreurs de moyenne s'amplifient de couche en couche, et ni une
meilleure clé (état caché), ni plus de données, ni une correction de dérive à la compilation ne
l'empêchent. Sans réentraînement, ÉCHO est un compresseur d'appoint d'environ 10 à 20 % des
lectures pour quelques pour cent de qualité. Il ne permet pas de faire tourner sur un téléphone un
modèle de 300 milliards de paramètres ou plus.

La suite logique, hors de portée d'un CPU : **réentraîner légèrement** (quelques milliers de pas,
par distillation) le modèle *avec* ses tables en place. Les couches en aval apprennent alors à
tolérer l'approximation, ce que la calibration de l'étape 2 avait commencé à montrer (−31 % d'écart
sur 5 couches).

## Étape 8 : l'équipe d'agents, et la piste du cache d'experts (`recyclage.py`)

Trois agents de recherche ont travaillé en parallèle : veille scientifique, budget matériel du
téléphone et invention. Leurs conclusions convergent.
- **Matériel.** Pour DeepSeek-V4-Flash, la partie dense (~3,7 Go relus en RAM à chaque token)
  plafonne le téléphone vers ~2 tok/s même avec une flash infinie. Le cache ne tient que 2 à 5 %
  des experts. Le plafond honnête sans réentraînement est de 0,5 à 0,9 tok/s.
- **Levier principal.** C'est la **localité du routage** : réutiliser les experts déjà en RAM.
- **Littérature.** Le routage « favorisant le cache » (Qualcomm, 2412.00099) annonce plus de 50 % de
  défauts de cache en moins pour 0,1 à 3 % de perplexité.

### 8a. Recyclage avec tables par expert (12 couches) : échec

Les experts choisis qui sont en cache (LRU de C experts par couche) sont calculés exactement. Le
top-1 est lu s'il manque, et les autres experts absents sont remplacés par une table
(token, expert). Le témoin C=0 donne **59,7**, contre 11,06 avec la table de résidu sur trigramme.
Ce n'est pas la quantification : en fp16, on obtient 59,1. Des tables par expert indexées par un
seul token sont trop pauvres. Avec C=8 : 28,4 pour 0,36 lecture par token et par couche. Avec C=4
et λ=2 : 28,1 pour 0,026 lecture. Les lectures s'effondrent, mais la qualité reste mauvaise.
Indice précieux tout de même : un fort biais vers le cache **améliore** la qualité, car il
remplace moins d'experts par des tables. Déformer le routage coûte moins cher qu'approximer.

### 8b. Routage favorisant le cache, sans aucune table, sur les 24 couches : succès

Les 8 experts choisis sont toujours calculés exactement. On ajoute un bonus λ aux logits du routeur
pour les experts présents dans le cache de la couche. Les poids restent la softmax des logits
d'origine. Les lectures comptées sont les experts choisis absents du cache. Variante τ : un expert
absent de poids < τ est sauté, et les poids sont renormalisés. Jeu de rapport, intact : 7,512.

| Cache par couche | λ | τ | Perplexité | Lectures/token/couche (sur 8) |
|---|---|---|---|---|
| 4 (12,5 %) | 0 | 0 | 7,512 (+0 %) | 6,38 (−20 %) |
| 4 | 0,5 | 0 | 7,574 (+0,8 %) | 5,67 (−29 %) |
| 4 | 1 | 0 | 7,628 (+1,5 %) | 5,01 (−37 %) |
| 4 | 2 | 0 | 8,209 (+9,3 %) | 4,18 (−48 %) |
| 8 (25 %) | 0 | 0 | 7,512 (+0 %) | 4,13 (−48 %) |
| 8 | 0 | 0,05 | 7,583 (+0,9 %) | 3,84 (−52 %) |
| 8 | 0,5 | 0,05 | 7,629 (+1,6 %) | **3,07 (−62 %)** |
| 8 | 1 | 0 | 8,015 (+6,7 %) | 2,32 (−71 %) |
| 8 | 0 | 0,10 | 9,681 (+29 %) | 2,31 (−71 %) |
| 2 (6 %) | 1 | 0 | 7,513 (+0 %) | 6,40 (−20 %) |

**Ce que l'étape 8 nous apprend**
1. **À lectures égales, c'est la meilleure méthode testée, et de loin.** −62 % de lectures pour
   +1,6 % sur les 24 couches. ÉCHO, lui, donnait −44 % de lectures pour +47 %.
2. **Orienter le routeur vaut bien mieux que sauter des experts** : à ~2,3 lectures, +6,7 % avec le
   biais contre +29 % avec le saut. C'est aussi pour ça que réduire K casse dans Flash-MoE.
3. **Rien à compiler, rien à entraîner.** La méthode vit entièrement dans le moteur d'inférence :
   quelques lignes autour du routeur.
4. **Limite à ne pas cacher.** Granite a 32 experts par couche, donc C=8 représente 25 % des experts
   en RAM. Sur DeepSeek-V4-Flash (256 experts, top-6), un téléphone de 12 Go n'en garde que 2 à 5 %,
   ce qui correspond à C≈1-2 ici, et le gain mesuré tombe alors à ~20 %. La localité du routage de
   chaque grand modèle est l'inconnue décisive. Elle se mesure sur PC avec ses traces de routage :
   courbe taux de réussite / taille de cache / λ.

## Synthèse après huit étapes

Pour un gros MoE sur téléphone, la combinaison la plus solide issue de ce travail est la suivante :
- **routage favorisant le cache** (étape 8b), sur toutes les couches ;
- **ÉCHO « 1-2 experts + table »**, seulement sur quelques couches choisies (étapes 4 et 7) ;
- **colonnes géantes en fp16** pour toute table ou quantification agressive (étape 5b).

Elle réduit fortement les lectures, sans réentraînement. Le gain réel sur un modèle de 284 à 1 600
milliards de paramètres dépend de la localité de son routage, qui reste à mesurer. Selon le budget
matériel, ~1 tok/s sur le Redmi est atteignable. 2 tok/s demanderait en plus de réentraîner le
routeur à réutiliser les experts.

## Étape 9 : la localité du routage d'un VRAI gros MoE (`localite.py`, `analyse_localite.py`)

Modèle : **Qwen3.6-35B-A3B** (40 couches, 256 experts par couche, top-8, 72 Go). Il ne tient pas en
RAM : on l'exécute **couche par couche**. On télécharge les poids d'une couche, on fait passer
tout le corpus (8 192 tokens, moitié WikiText, moitié code Python), on note les experts choisis, on
efface, puis on passe à la couche suivante. La boucle a été vérifiée sur un modèle miniature
aléatoire de même architecture : écart 0,0 avec le calcul normal. Le routeur modifié reproduit
exactement le routeur d'origine. Perplexité intacte : **3,27**, valeur normale pour ce modèle.
Cache LRU par couche, remis à zéro à chaque séquence de 512 tokens. Cette hypothèse est prudente :
une conversation réelle est plus longue.

### Localité naturelle (routage intact)

- Deux tokens consécutifs partagent **3,2 experts sur 8**, contre 0,25 au hasard.
- La localité est faible dans les 3 premières couches (taux de réussite LRU de 10 à 26 %), puis
  forte de la couche 6 à la couche 39 (40 à 63 %).

| Cache par couche (sur 256) | LRU | Cache idéal (Belady) |
|---|---|---|
| 6 (2,3 %) | 25,7 % | 49,1 % |
| 13 (5 %) | 48,4 % | 65,3 % |
| 26 (10 %) | 62,2 % | 77,3 % |
| 64 (25 %) | 80,4 % | 89,5 % |

### Routage favorisant le cache, sur les 40 couches

| Configuration | Experts trouvés en cache | Lectures flash restantes | Perplexité |
|---|---|---|---|
| intact | – | 100 % | 3,271 |
| cache 13, λ=0 (LRU seul) | 48,4 % | 52 % | 3,271 (+0 %) |
| **cache 13, λ=0,5** | **67,0 %** | **33 % (÷3)** | **3,273 (+0,06 %)** |
| cache 13, λ=1 | 79,1 % | 21 % (÷4,8) | 3,389 (+3,6 %) |
| cache 26, λ=1 | 89,1 % | 11 % (÷9) | 3,403 (+4,1 %) |

**Le résultat principal de tout ce travail** : sur un vrai MoE à 256 experts, garder 5 % des experts
de chaque couche en RAM et ajouter un bonus de 0,5 au routeur pour ces experts **divise par 3 les
lectures d'experts pour une perte de qualité non mesurable** (+0,06 %). Il n'y a rien à entraîner
ni à compiler. Avec un bonus de 1, on divise par 5 à 9 pour environ +4 %.

Le routage de ce grand modèle est bien plus « collant » que celui de Granite 1B : 3,2 experts
partagés sur 8 entre tokens voisins, contre ~4 sur 8 avec 32 experts. Rapporté au nombre
d'experts, c'est environ 13 fois le hasard, contre environ 2 fois pour Granite. Les grands MoE à experts fins sont donc les **meilleurs**
candidats pour cette méthode, pas les pires, contrairement à ce que craignait le budget de
l'étape 8.

### Ce que cela donne sur le Redmi Note 15 Pro+ (12 Go, UFS 2.2 ~0,8 Go/s), estimation

| Modèle | Cache (5 % des experts) | Lectures flash/token : avant → après (λ=0,5) | Plafond tok/s |
|---|---|---|---|
| Qwen3.6-35B-A3B, 4 bits | ~0,8 Go | 0,60 → 0,20 Go | ~3-4 |
| DeepSeek-V4-Flash, ~2,25 bpw | ~4 Go | 1,83 → ~0,6 Go* | ~1-1,3 (mur de la partie dense : ~2,3) |

\* *Si son routage a la même localité que Qwen3.6. Ce n'est pas encore mesuré : DeepSeek utilise un
routage top-6 équilibré sans perte auxiliaire. C'est la prochaine mesure, avec le même script
(160 Go à télécharger, environ 1 h 30).*
