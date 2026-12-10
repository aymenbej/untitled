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

Voir les résultats ci-dessous (section remplie après l'expérience).
