# analysis.md — Observations et constats utiles

> Notes prises au fil du travail : résultats intéressants, pièges, idées pour le rapport et la soutenance.
> Chaque entrée indique la date, la tâche concernée et où trouver la preuve (notebook, fichier, figure).
> Différence avec les autres fichiers : `tasks.md` = quoi faire, `REMARQUES.md` = règles à respecter, `analysis.md` = ce qu'on a appris.

---

## 1. Données

### 1.1 Déséquilibre des classes (30/11, M1 — `01_eda.ipynb` section 2)
- 339 pannes sur 10 000 lignes (3,39 %). Après le split : 237 (train) / 51 (val) / 51 (test).
- Un modèle qui prédit toujours « pas de panne » a ~96,6 % d'accuracy → argument clé pour le rapport : l'accuracy est inutile ici.
- Avec seulement 51 pannes dans le test, **une panne détectée en plus ou en moins = ~2 points de rappel**. Les écarts de quelques points entre modèles sont donc à interpréter avec prudence (à dire en soutenance).

### 1.2 Incohérences cible / modes de panne (30/11, M1 — `01_eda.ipynb` section 7)
- **Cas A** : 9 pannes sans aucun mode actif (7 train, 2 val, **0 test**). Valeurs dans des plages courantes → probablement indétectables.
- **Cas B** : 18 lignes avec `RNF = 1` mais `Machine failure = 0` (12 / 4 / 2). RNF est aléatoire (indépendant des variables).
- RNF : 19 lignes au total, dont **une seule** avec `Machine failure = 1`. RNF est donc quasiment inutilisable comme « mode de panne » pour l'analyse d'erreurs.
- Décision : données gardées telles quelles (voir journal de `tasks.md`).
- **Pour le rapport (limites)** : bruit d'étiquetage dans un dataset synthétique ; plafond de rappel atteignable sur train/val < 100 %.

### 1.3 Variables physiques (30/11, M1 — `src/data.py`)
Moyennes sur le train :

| | power (W) | temp_diff (K) | strain |
|---|---|---|---|
| Pas de panne | 6 248 | 10,0 | 4 204 |
| Panne | 7 270 | 9,4 | 7 114 |
| OSF | 8 231 | 9,9 | **12 056** |
| HDF | 7 447 | **8,2** | 5 672 |
| PWF | 7 224 | 9,8 | 4 921 |

- `strain` sépare très bien OSF (≈ 3× la normale) : cohérent avec la définition du dataset (OSF si usure × couple dépasse un seuil qui dépend du Type).
- `temp_diff` plus faible pour HDF : cohérent avec la définition (HDF si écart < 8,6 K et vitesse < 1 380 rpm).
- PWF : la moyenne de `power` ne se distingue pas car PWF arrive quand la puissance est **trop faible (< 3 500 W) ou trop forte (> 9 000 W)** → les deux extrêmes se compensent dans la moyenne. Un arbre peut apprendre ces deux seuils ; un modèle linéaire (régression logistique) ne le peut pas. **Hypothèse à tester dans l'ablation.**
- Ces variables sont des formules fixes ligne par ligne → aucun risque de fuite, pas besoin du Pipeline.

### 1.4 Corrélations (M1 — `01_eda.ipynb` section 5)
- Vitesse et couple très anti-corrélés (~ −0,88) ; températures air / process très corrélées (~0,88).
- Corrélations linéaires avec la cible faibles (max ~0,19) : les pannes viennent de **seuils et de combinaisons**, ce qui favorise a priori les arbres et les ensembles.

---

## 2. Environnement et reproductibilité

- (30/11) Le `.venv` du dépôt a été créé avec `--without-pip` et sans `ensurepip` : impossible d'y installer des paquets. **On utilise l'environnement conda `ml`.**
- (30/11) `imbalanced-learn` 0.14.2, `shap` 0.54.1 et `streamlit` 1.67.0 installés dans `ml` (ils manquaient).
- (30/11) **`SVC(probability=True)` est obsolète depuis scikit-learn 1.9** (FutureWarning, suppression prévue en 1.11). Remplacé par `CalibratedClassifierCV(SVC(...), method="sigmoid", ensemble=False)`, qui fait la même chose (Platt). À savoir expliquer si le professeur demande pourquoi on n'a pas `probability=True`.
- (30/11) Relance complète des 6 notebooks : ≈ 4 min, **résultats identiques** (seules différences : 15ᵉ décimale de l'inertie K-Means).
- Versions fixées dans `requirements.txt` (Python 3.14 dans l'env `ml`).
- Exécution d'un notebook en ligne de commande : `jupyter nbconvert --to notebook --execute --inplace notebooks/XX.ipynb` (depuis l'env `ml`).

---

## 3. Modélisation

### 3.1 Baselines (30/11, M2 — `02_classical_models.ipynb`, `results/baseline_val.csv`)
Résultats sur la **validation** (51 pannes), seuil 0,5 :

| Modèle | Rappel | Précision | F1 | PR-AUC | ROC-AUC | Pannes détectées | Fausses alarmes |
|---|---|---|---|---|---|---|---|
| Dummy | 0,00 | 0,00 | 0,00 | 0,034 | 0,50 | 0 | 0 |
| LogReg (C=1, sans poids) | 0,14 | 0,64 | 0,23 | 0,390 | 0,864 | 7 | 4 |
| LogReg (C=1, `balanced`) — test hors notebook | 0,75 | 0,14 | 0,24 | 0,387 | 0,876 | 38 | 231 |

- Le Dummy a 96,6 % d'accuracy avec un rappel de 0 : exemple parfait pour la soutenance.
- PR-AUC du Dummy = taux de pannes (0,034) : c'est le « niveau du hasard » de la PR-AUC (pour la ROC-AUC, c'est 0,5).
- **Constat important** : `class_weight="balanced"` ne change presque pas la PR-AUC (0,390 → 0,387) mais fait passer le rappel de 14 % à 75 % au seuil 0,5. `class_weight` agit surtout comme un **déplacement du seuil** : il ne rend pas le modèle meilleur pour classer les machines par risque.
  → Conséquence : avec un réglage par PR-AUC, GridSearchCV peut choisir `class_weight=None`, puis le rappel au seuil 0,5 est mauvais. **Le réglage du seuil (M5) est indispensable** pour comparer les rappels de façon juste. À discuter pour l'étude « class_weight vs SMOTE ».
- Écart CV (PR-AUC 0,48) / validation (0,39) : variance élevée due au petit nombre de pannes (≈ 47 pannes par pli de CV, 51 en validation).

### 3.2 Modèles classiques (M2 — `02_classical_models.ipynb`)
- PR-AUC validation : SVM 0,75 > Arbre 0,70 > KNN 0,49 > LogReg 0,39.
- Plusieurs meilleurs réglages tombaient **au bord de la grille** (SVM C = 100, KNN k = 21, XGBoost profondeur 7) → grilles élargies. XGBoost choisit encore la profondeur maximale (9), mais le gain est marginal.
- **L'arbre retrouve seul les règles du dataset** : `rotational_speed <= 1380.5` (= seuil HDF), `tool_wear > 204.5` (fenêtre TWF 200–240), couple > 63,85 Nm. Excellent support pour la soutenance (`results/tree_rules.png`).
- KNN : k = 31 → parmi 31 voisins il y a presque toujours une majorité de machines saines → probabilités < 0,5 → 4 pannes détectées sur 51 au seuil 0,5. Avec le seuil réglé (0,12) : 29.

### 3.3 Ensembles (M3 — `03_ensembles.ipynb`)
- XGBoost : meilleure PR-AUC de validation (0,79), ~15× plus rapide à entraîner que RF (0,2 s contre 3,3 s).
- RF et XGBoost choisissent **sans poids** (`class_weight=None`, `scale_pos_weight=1`) : même phénomène que pour la LogReg.
- **SHAP** : température de l'air élevée → risque ↑, température du process élevée → risque ↓. Le modèle apprend seul l'**écart** de température (règle HDF) → argument direct pour `temp_diff`.
- Importance par permutation : couple ≈ vitesse ≈ température de l'air > usure > température du process ≫ type.

### 3.4 Comparaison finale sur le test (M3 — `04_comparison.ipynb`)
- PR-AUC test : XGBoost 0,83 > RF 0,80 > SVM 0,77 > Arbre 0,75 > KNN 0,55 > LogReg 0,43.
- Pannes détectées (seuil réglé sur la validation) : XGBoost 38, RF 35, SVM 30, Arbre 29, KNN 29, LogReg 25.
- **Bootstrap (1 000 tirages)** : IC95 de la PR-AUC ≈ ± 0,1. XGBoost > SVM dans 91 % des tirages, > Arbre dans 95 %. **L'avantage des ensembles est probable mais pas significatif à 95 %.** C'est une nuance importante à dire honnêtement en soutenance.
- **Le seuil réglé sur la validation n'est pas toujours meilleur sur le test** : XGBoost au seuil 0,5 → F1 0,78 (33 pannes, 1 fausse alarme) ; au seuil 0,24 → F1 0,75. Avec 51 pannes de validation, le seuil optimal est lui-même bruité.
- **Par mode** : TWF raté par tous (≤ 3/8) ; OSF et HDF : avantage des ensembles ; PWF : même la LogReg en détecte 12/13 (valeurs extrêmes faciles à repérer).
- Pourquoi TWF est indétectable : dans la génération du dataset, l'outil est remplacé ou tombe en panne à un instant **aléatoire** entre 200 et 240 min d'usure. À usure égale, certaines machines tombent en panne et d'autres non.

### 3.5 Déséquilibre et seuil (M5 — `06_improvements.ipynb`)
- `class_weight` / SMOTE : rappel ↑ au seuil 0,5, fausses alarmes ↑↑, **PR-AUC jamais améliorée** (RF : 0,78 → 0,71 → 0,66). SMOTE triple le temps d'entraînement du RF (+6 526 pannes synthétiques).
- Seuils XGBoost sur le test : 0,5 → 33 pannes / 1 fausse alarme ; 0,24 → 38 / 13 ; 0,06 → 43 / 49. Le rappel visé à 90 % en validation donne 84 % sur le test.

### 3.6 Ablation — résultat principal (M5 — `06_improvements.ipynb`)
| Modèle | PR-AUC 6 → 9 var. | Pannes détectées | Fausses alarmes |
|---|---|---|---|
| LogReg | 0,43 → 0,48 | 25 → 24 | 29 → 27 |
| Arbre | 0,75 → **0,92** | 29 → 40 | 5 → **0** |
| KNN | 0,55 → 0,65 | 29 → 33 | 49 → 26 |
| SVM | 0,77 → 0,82 | 30 → 31 | 7 → 7 |
| RF | 0,80 → **0,92** | 35 → **43** | 8 → **0** |
| XGBoost | 0,83 → 0,87 | 38 → 43 | 13 → 5 |

- Écart meilleur ensemble − meilleur classique : **0,061 → 0,005**. Réponse à la 2ᵉ partie de la question de recherche : **oui, les variables physiques réduisent presque complètement l'écart**.
- Par mode (9 variables) : PWF 13/13 et OSF 15/15 pour les modèles à arbres ; HDF 17/18 pour les ensembles ; TWF toujours 1/8.
- L'arbre à 9 variables n'utilise plus du tout les températures brutes (importance 0), remplacées par `temp_diff` ; il utilise un peu `type`, car le seuil OSF dépend du type (11 000 / 12 000 / 13 000 selon L / M / H).
- L'hypothèse de la section 1.3 est confirmée : la LogReg gagne peu (+0,05), car la règle PWF est « puissance < 3 500 **ou** > 9 000 W », non linéaire même avec `power`.
- **Limite à dire** : le dataset est synthétique et généré par ces mêmes règles ; sur des données réelles le gain serait sans doute moindre.

### 3.7 Robustesse au bruit (M5)
- À 10 % de bruit : Arbre 0,75 → 0,60 (le plus fragile), SVM 0,77 → 0,73 (le plus stable), XGBoost 0,83 → 0,73 (toujours le meilleur).

---

## 4. Non supervisé : K-Means (M4 — `05_kmeans.ipynb`)

- K = 3 : silhouette max (0,261), DB 1,25, **stabilité ARI 0,995** ; dès K = 4, la stabilité chute à ≈ 0,55.
- Silhouette faible pour tous les K (≤ 0,26) : les données synthétiques n'ont pas de groupes naturels.
- Profils : 0 = ambiance froide (2,1 % de pannes), 1 = **ambiance chaude (5,4 %)**, 2 = haute vitesse / faible couple (2,2 %).
- **Les 73 pannes HDF du train sont toutes dans le cluster « ambiance chaude »**. Le cluster 2 n'a aucune panne HDF ni OSF.
- L'usure ne différencie pas les clusters (uniforme dans toutes les conditions).
- ARI / NMI vs modes : ≈ 0 / 0,02 (toutes les machines) ; 0,14 / 0,21 (pannes seulement). K-Means décrit le contexte de risque mais ne détecte pas les pannes.
- Les pannes sont situées aux **bords** des clusters (figure ACP), pas dans un cluster à part.

---

## 5. Démo (M5 — `app/streamlit_app.py`)

- Testée avec `streamlit.testing.v1.AppTest` : paramètres par défaut → 0,1 % de risque, profil « ambiance froide » ; couple 70 Nm + usure 220 min + 1 250 rpm → **97,5 %**, alerte affichée.
- Modèle : XGBoost à 6 variables, seuil 0,24. Les noms des profils sont écrits en dur dans l'app (`CLUSTER_NAMES`) : si on relance le notebook 05 avec d'autres paramètres, il faudra vérifier les numéros des clusters.
- Idée : passer à un modèle à 9 variables (meilleur d'après l'ablation). L'app calcule déjà `power`, `temp_diff` et `strain`.


---

## 6. Idées pour le rapport et la soutenance

- Montrer le tableau « moyennes des variables physiques par mode de panne » (section 1.3) pour justifier l'ablation : chaque variable construite correspond à un mode de panne.
- Insister sur le fait que le test ne contient aucune panne « sans cause » (cas A).
- Message clé en une phrase : **« La qualité des variables compte plus que la complexité du modèle. »** (ablation : un arbre avec les bonnes variables ≈ Random Forest).
- Montrer l'arbre et ses règles (`tree_rules.png`) à côté des règles de génération du dataset.
- Graphique SHAP : montrer l'effet opposé des deux températures → introduction naturelle de `temp_diff`.
- Toujours accompagner les scores de l'incertitude (bootstrap) : 51 pannes de test, c'est peu.
- Démo en direct : prévoir 2 scénarios (machine normale, machine en surcharge) et une vidéo de secours.
- Questions probables du professeur : pourquoi la PR-AUC plutôt que l'accuracy ? pourquoi le seuil n'est pas 0,5 ? pourquoi le test n'a servi à rien d'autre ? pourquoi pas SMOTE ? pourquoi `CalibratedClassifierCV` ?
