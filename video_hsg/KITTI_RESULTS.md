# Benchmark KITTI tracking — comparaison des 4 stratégies d'association

Évaluation officielle **TrackEval 1.3.0** (HOTA / CLEAR / Identity) sur les **21 séquences
d'entraînement KITTI**, classes `car` et `pedestrian`, détections publiques **Regionlets**.

Reproductible : `python scripts/eval_kitti_tracking.py --workers 6`
Résultats bruts : `data/kitti_tracking/trackeval/kitti_eval_report.json`

## Protocole (à lire avant les chiffres)

- **Détections** : Regionlets publiques (`training/det_02`), classes Car / Van / Pedestrian.
  La confiance brute est une **marge SVM négative** → mappée en `confiance = sigmoid(marge)`.
  Seuils adaptés : `high = init = 0.10`, `low = 0.03` (les seuils HSGG 0.35/0.50 ne s'appliquent
  pas aux marges SVM ; sans adaptation ~95 % des détections seraient supprimées).
- **Contexte sémantique absent** : KITTI ne fournit que boîtes + classe. On évalue donc le
  **cœur d'association géométrie + label**, pas la méthode hiérarchique HSGG complète
  (attributs / hiérarchie / relations vides).
- **Pas de GT d'apparence** : Kalman + ReID utilise le contexte sémantique existant (vide ici),
  pas un modèle d'embeddings d'apparence entraîné.
- HOTA / DetA / AssA = moyenne sur les 19 seuils IoU (0.05…0.95). IDF1 / MOTA au seuil 0.5.

## Résultats (COMBINED_SEQ, 21 séquences)

| Stratégie | Classe | HOTA | DetA | AssA | IDF1 | MOTA |
|---|---|---|---|---|---|---|
| **Kalman + ReID** | car | **0.257** | 0.121 | **0.551** | **0.202** | **-4.33** |
| Greedy | car | 0.252 | 0.118 | 0.542 | 0.200 | -4.47 |
| Hungarian | car | 0.241 | 0.118 | 0.496 | 0.189 | -4.47 |
| MCF global | car | 0.169 | 0.112 | 0.255 | 0.114 | -4.95 |
| **Kalman + ReID** | pedestrian | **0.068** | 0.020 | **0.230** | **0.023** | **-31.49** |
| Greedy | pedestrian | 0.065 | 0.020 | 0.212 | 0.023 | -31.71 |
| Hungarian | pedestrian | 0.057 | 0.020 | 0.165 | 0.020 | -31.71 |
| MCF global | pedestrian | 0.042 | 0.020 | 0.090 | 0.012 | -32.41 |

### Temps de calcul & mémoire (cumul sur 21 séquences, par stratégie)

| Stratégie | Temps cumulé (s) | Pic mémoire (Mo) |
|---|---|---|
| Hungarian | 181.5 | 577 |
| Greedy | 189.9 | 580 |
| Kalman + ReID | 486.3 | 574 |
| MCF global | 1160.3 | 1628 |

Mur parallèle (6 workers) : **622 s**. Le MCF global domine (seq0019 : 389 s, 1.6 Go).

## Interprétation

1. **Les scores absolus sont bas, et c'est attendu.** DetA ≈ 0.12 (car) montre que la
   **qualité des détections** est le facteur limitant : les Regionlets publiques sont très
   bruitées (beaucoup de faux positifs) et on en garde ~78 %. MOTA très négatif = FP ≫ GT.
   Ce n'est pas un bug du tracker : c'est le protocole « given detections » sans filtrage
   agressif ni ré-identification d'apparence. La classe **pedestrian** est peu informative
   (IDF1 ≈ 0.02) car ses détections sont écrasantes de FP (seq0000 : 13588 dets vs 22 GT).
   **Car est la classe fiable** pour comparer.

2. **Classement relatif (le signal utile)** : `Kalman+ReID > Greedy ≈ Hungarian > MCF global`.
   La prédiction de mouvement (Kalman) maintient le mieux l'identité (AssA 0.55, IDF1 0.20).

3. **Le MCF global est le MOINS bon sur KITTI — résultat opposé à NAVQA.** Son objectif
   « couvrir toutes les détections éligibles + maximiser la somme des similarités de liens »
   sur toute la séquence crée de longues chaînes qui **fusionnent des objets différents**
   (plus de switches d'identité) quand les détections sont denses et bruitées. Sur NAVQA
   (échantillonnage `every10`, clairsemé) il comblait utilement les gaps ; sur KITTI dense il
   sur-lie. AssA chute à 0.25 (vs 0.50–0.55).

4. **Coût / passage à l'échelle** : le MCF global est **6.4× plus lent** que Hungarian
   (1160 s vs 182 s) et **2.8× plus gourmand** (1.6 Go vs 0.58 Go). Le LP global (HiGHS)
   passe mal à l'échelle sur les longues séquences denses ; les méthodes par frame
   (Hungarian / Greedy / Kalman) passent à l'échelle quasi linéairement.

## Pistes d'amélioration

- **Remonter le seuil de confiance** (ex. `--high 0.2`) pour filtrer le bruit Regionlets :
   remonte DetA / MOTA, au prix d'un rappel plus faible. À tester pour des absolus plus standards.
- **Ajouter une ré-identification d'apparence** (embeddings) pour départager les objets
   visuellement proches — c'est ce qui manque au cœur géométrie+label.
- **MCF global** : ajouter un coût de naissance/mort de piste (pénalité de gap) pour éviter
   le sur-lien, ou résoudre par fenêtre glissante plutôt que sur toute la séquence.