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
