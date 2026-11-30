# Détection de pannes rares en maintenance prédictive : méthodes d'ensemble, modèles classiques et variables physiques

_Projet IDS4 Machine Learning — Sujet 1 — Groupe de 5 (M1 à M5)_
_Brouillon généré à partir des notebooks : chaque membre relit, complète et reformule sa section (voir les marqueurs **[À COMPLÉTER]**)._

---

## Abstract

La maintenance prédictive cherche à anticiper les pannes d'équipements industriels à partir de leurs mesures de fonctionnement. Sur le jeu de données AI4I 2020 (10 000 machines, 3,4 % de pannes), nous comparons cinq modèles supervisés (arbre de décision, KNN, SVM, Random Forest, XGBoost) avec un protocole commun : split stratifié figé, réglage des hyperparamètres par validation croisée selon la PR-AUC, seuil de décision réglé sur la validation et évaluation unique sur le test. Avec les six variables brutes, les méthodes d'ensemble sont les meilleures (XGBoost : PR-AUC 0,83, 38 pannes détectées sur 51) devant le meilleur modèle classique (SVM : 0,77). Une étude d'ablation montre que trois variables physiques construites (puissance, écart de température, usure × couple) améliorent tous les modèles et réduisent l'écart ensembles / classiques de 0,061 à 0,005 de PR-AUC : un simple arbre atteint alors 0,92 sans aucune fausse alarme. Les pannes d'usure d'outil restent indétectables. Un clustering K-Means (K = 3) fait apparaître un profil « ambiance chaude » dont le taux de panne est 2,5 fois plus élevé que celui des autres profils.

---

## 1. Introduction et problématique

Une panne imprévue d'une machine industrielle entraîne un arrêt de production et des coûts de réparation importants. La maintenance prédictive utilise les mesures des capteurs (températures, vitesse, couple, usure) pour estimer le risque de panne et intervenir avant qu'elle ne survienne.

Le problème est difficile pour deux raisons :
1. **les pannes sont rares** (3,4 % des observations) : un modèle qui ne prédit jamais de panne obtient 96,6 % d'accuracy, ce qui rend cette métrique inutile ;
2. **les pannes dépendent de combinaisons de variables** (par exemple une puissance trop faible ou trop forte, ou un faible écart de température à basse vitesse), que tous les modèles ne savent pas représenter.

**Question de recherche.** Les méthodes d'ensemble (Random Forest, XGBoost) détectent-elles mieux les pannes rares que les modèles classiques (arbre, KNN, SVM) ? Des variables physiques construites (puissance, écart de température, usure × couple) réduisent-elles cet écart ?

**Contributions.**
- Une comparaison de 5 modèles (plus 2 baselines) avec un protocole strictement identique et sans fuite de données.
- Une **étude d'ablation** avec et sans variables physiques, analysée par mode de panne.
- Une étude du traitement du déséquilibre (`class_weight`, SMOTE) et du réglage du seuil de décision.
- Une analyse non supervisée (K-Means) des profils de fonctionnement.
- Une démonstration interactive (Streamlit).

---

## 2. Travaux connexes

**[À COMPLÉTER — M4]** : synthèse de 6 à 10 articles (maintenance prédictive, AI4I 2020, classes déséquilibrées), avec un tableau : auteurs, dataset, modèles, métriques, scores.

Points d'appui déjà utilisés dans le projet :
- **Le jeu de données AI4I 2020** a été proposé par Matzka (2020) pour étudier l'explicabilité des modèles de maintenance prédictive. Les pannes y sont générées par des règles explicites (puissance, dissipation thermique, surcharge, usure d'outil, panne aléatoire).
- **Random Forest** (Breiman, 2001) et **XGBoost** (Chen et Guestrin, 2016) sont des références pour les données tabulaires.
- **SMOTE** (Chawla et al., 2002) est la méthode de suréchantillonnage la plus utilisée pour les classes déséquilibrées.
- Pour des classes déséquilibrées, la **courbe précision-rappel** est plus informative que la courbe ROC (Saito et Rehmsmeier, 2015).
- **SHAP** (Lundberg et Lee, 2017) permet d'expliquer les prédictions des modèles à base d'arbres.

---

## 3. Données

### 3.1 Provenance et licence
AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository, licence CC BY 4.0. Données **synthétiques** reflétant une maintenance industrielle réelle.

### 3.2 Variables
| Variable | Description | Rôle |
|---|---|---|
| `Type` | qualité du produit L / M / H (60 / 30 / 10 %) | entrée (encodée 0 / 1 / 2) |
| `Air temperature [K]` | température de l'air | entrée |
| `Process temperature [K]` | température du process | entrée |
| `Rotational speed [rpm]` | vitesse de rotation | entrée |
| `Torque [Nm]` | couple | entrée |
| `Tool wear [min]` | usure de l'outil | entrée |
| `Machine failure` | panne (0 / 1) | **cible** |
| `TWF`, `HDF`, `PWF`, `OSF`, `RNF` | modes de panne | **analyse uniquement** (révèlent la cible) |
| `UDI`, `Product ID` | identifiants | supprimés |

### 3.3 Analyse exploratoire (notebook 01)
- 339 pannes sur 10 000 (3,39 %).
- Les pannes ont un couple plus élevé, une usure plus forte et une vitesse soit faible, soit extrême.
- Vitesse et couple sont fortement anti-corrélés (−0,88) ; les corrélations linéaires avec la cible sont faibles (≤ 0,19) : les pannes dépendent de **seuils**.
- **Incohérences** : 9 pannes sans aucun mode actif (7 dans le train, 2 dans la validation, 0 dans le test) et 18 lignes `RNF = 1` sans panne. Ces lignes représentent moins de 0,3 % des données et ont été conservées : la cible est `Machine failure` telle qu'elle est fournie.

**[À COMPLÉTER — M1]** : insérer `results/eda_class_balance.png`, `results/eda_boxplots.png`, `results/eda_correlations.png`.

### 3.4 Limites des données
Données synthétiques ; pannes générées par des règles connues (ce qui explique l'efficacité des variables physiques) ; seulement 51 pannes dans le test, d'où une forte incertitude sur les métriques ; pannes TWF et RNF en partie aléatoires.

---

## 4. Méthodologie

### 4.1 Prétraitement et protocole anti-fuite
- Split **stratifié 70 / 15 / 15** (`random_state = 42`), figé dans `data/processed/` et commun à tous les modèles : 7 000 / 1 500 / 1 500 lignes, 237 / 51 / 51 pannes.
- Les modes de panne ne sont **jamais** des variables d'entrée.
- La normalisation (`StandardScaler`, pour la régression logistique, le KNN, le SVM et K-Means) et SMOTE sont placés **dans un Pipeline**, ajustés uniquement sur les données d'entraînement de chaque pli.

### 4.2 Variables physiques (ablation)
- `power = torque × rotational_speed × 2π / 60` (W) ;
- `temp_diff = process_temperature − air_temperature` (K) ;
- `strain = tool_wear × torque`.

Ce sont des formules fixes calculées ligne par ligne : rien n'est appris sur les données, il n'y a donc pas de fuite. Chacune correspond à un mode de panne du dataset (PWF, HDF, OSF).

### 4.3 Modèles
| Modèle | Normalisation | Hyperparamètres réglés |
|---|---|---|
| Dummy (classe majoritaire) | — | — |
| Régression logistique | oui | `C`, `class_weight` |
| Arbre de décision | non | `max_depth`, `min_samples_leaf`, `class_weight` |
| KNN | oui | `n_neighbors`, `weights`, `metric` |
| SVM | oui | noyau (RBF / linéaire), `C`, `gamma`, `class_weight` |
| Random Forest | non | `n_estimators`, `max_depth`, `min_samples_leaf`, `class_weight` |
| XGBoost | non | `learning_rate`, `max_depth`, `n_estimators`, `scale_pos_weight` |

Le SVM final est calibré avec `CalibratedClassifierCV` (méthode de Platt) pour produire des probabilités. **[À COMPLÉTER — M2/M3]** : grilles exactes (voir `src/models.py`).

### 4.4 Réglage et évaluation
- Hyperparamètres : `GridSearchCV` + `StratifiedKFold(5)` sur le train, score = **PR-AUC** (indépendante du seuil).
- Seuil de décision : valeur entre 0,01 et 0,99 qui maximise le F1 **sur la validation**.
- Évaluation finale **unique** sur le test avec une fonction commune (`src/evaluate.py`) : rappel (prioritaire), précision, F1, PR-AUC, ROC-AUC, matrice de confusion, temps d'entraînement et de prédiction.
- Incertitude : intervalles de confiance à 95 % de la PR-AUC par bootstrap (1 000 tirages du test).

### 4.5 Non supervisé
K-Means sur les 5 mesures normalisées (sans la cible), K de 2 à 10 ; critères : inertie, silhouette, Davies-Bouldin, stabilité (ARI moyen entre 10 initialisations) ; interprétation : profils moyens, taux de panne par cluster, ARI / NMI par rapport aux modes de panne.

---

## 5. Résultats

### 5.1 Baselines et modèles classiques (validation)
| Modèle | PR-AUC | Pannes détectées (seuil 0,5) |
|---|---|---|
| Dummy | 0,034 | 0 / 51 (accuracy 96,6 %) |
| Régression logistique | 0,39 | 7 / 51 |
| KNN | 0,49 | 4 / 51 |
| Arbre | 0,70 | 37 / 51 |
| SVM (RBF) | 0,75 | 28 / 51 |
| Random Forest | 0,78 | 30 / 51 |
| XGBoost | 0,79 | 33 / 51 |

L'arbre retrouve seul des seuils proches des règles de génération des pannes (vitesse ≤ 1 380 rpm, usure > 204 min, couple > 64 Nm). **[Figure : `results/tree_rules.png`]**

### 5.2 Comparaison finale (test, seuil réglé sur la validation)
| Modèle | Famille | PR-AUC [IC95] | Rappel | Précision | F1 | Pannes détectées | Fausses alarmes |
|---|---|---|---|---|---|---|---|
| Régression logistique | baseline | 0,43 [0,29 ; 0,57] | 0,49 | 0,46 | 0,48 | 25 | 29 |
| Arbre | classique | 0,75 [0,63 ; 0,86] | 0,57 | 0,85 | 0,68 | 29 | 5 |
| KNN | classique | 0,55 [0,41 ; 0,67] | 0,57 | 0,37 | 0,45 | 29 | 49 |
| SVM | classique | 0,77 [0,64 ; 0,86] | 0,59 | 0,81 | 0,68 | 30 | 7 |
| Random Forest | ensemble | 0,80 [0,69 ; 0,89] | 0,69 | 0,81 | 0,74 | 35 | 8 |
| XGBoost | ensemble | **0,83** [0,71 ; 0,91] | **0,75** | 0,75 | **0,75** | **38** | 13 |

**[Figures : `results/comparison_pr_roc_curves.png`, `results/comparison_confusion_matrices.png`]**

Bootstrap : XGBoost a une PR-AUC supérieure à celle du SVM dans 91 % des tirages, et à celle de l'arbre dans 95 % des tirages.

### 5.3 Analyse des pannes non détectées (test, 6 variables)
| Mode | LogReg | Arbre | KNN | SVM | RF | XGBoost |
|---|---|---|---|---|---|---|
| TWF (usure) | 1/8 | 1/8 | 0/8 | 3/8 | 1/8 | 1/8 |
| HDF (thermique) | 7/18 | 12/18 | 11/18 | 8/18 | 14/18 | 13/18 |
| PWF (puissance) | 12/13 | 9/13 | 7/13 | 9/13 | 9/13 | 12/13 |
| OSF (surcharge) | 8/15 | 10/15 | 13/15 | 13/15 | 14/15 | 15/15 |

### 5.4 Traitement du déséquilibre et seuil (validation / test)
- `class_weight` et SMOTE augmentent le rappel au seuil 0,5 (XGBoost : 33 → 37 → 40 pannes en validation) mais multiplient les fausses alarmes (6 → 27 → 41) et **n'améliorent jamais la PR-AUC** (Random Forest : 0,78 → 0,71 → 0,66).
- Seuil de XGBoost (test) : 0,5 → 33 pannes / 1 fausse alarme ; 0,24 (F1 max) → 38 / 13 ; 0,06 (rappel ≥ 90 % en validation) → 43 / 49.

**[Figures : `results/improvements_imbalance.png`, `results/improvements_threshold_curve.png`]**

### 5.5 Étude d'ablation (test)
| Modèle | PR-AUC 6 var. | PR-AUC 9 var. | Gain | Pannes détectées | Fausses alarmes |
|---|---|---|---|---|---|
| Régression logistique | 0,43 | 0,48 | +0,05 | 25 → 24 | 29 → 27 |
| Arbre | 0,75 | **0,92** | **+0,16** | 29 → 40 | 5 → **0** |
| KNN | 0,55 | 0,65 | +0,10 | 29 → 33 | 49 → 26 |
| SVM | 0,77 | 0,82 | +0,05 | 30 → 31 | 7 → 7 |
| Random Forest | 0,80 | **0,92** | +0,12 | 35 → **43** | 8 → **0** |
| XGBoost | 0,83 | 0,87 | +0,05 | 38 → **43** | 13 → 5 |

Écart entre le meilleur ensemble et le meilleur classique : **0,061 → 0,005**.
Avec 9 variables, les modèles à base d'arbres détectent 13/13 pannes PWF et 15/15 OSF ; les ensembles détectent 17/18 HDF ; TWF reste à 1/8.

**[Figure : `results/ablation_physical_features.png`]**

### 5.6 Robustesse au bruit (test, PR-AUC)
| Bruit | 0 % | 1 % | 5 % | 10 % |
|---|---|---|---|---|
| Arbre | 0,75 | 0,74 | 0,66 | 0,60 |
| SVM | 0,77 | 0,77 | 0,75 | 0,73 |
| Random Forest | 0,80 | 0,80 | 0,77 | 0,71 |
| XGBoost | 0,83 | 0,82 | 0,77 | 0,73 |

### 5.7 K-Means
- K = 3 : silhouette maximale (0,26, faible dans l'absolu), Davies-Bouldin 1,25, stabilité ARI 0,995 (contre ≈ 0,55 pour K ≥ 4).
- Profils : **ambiance froide** (2 808 machines, 2,1 % de pannes), **ambiance chaude** (2 712 machines, **5,4 %**, toutes les pannes HDF), **haute vitesse / faible couple** (1 480 machines, 2,2 %, aucune panne HDF ni OSF).
- ARI / NMI par rapport aux modes : ≈ 0 / 0,02 sur toutes les machines ; 0,14 / 0,21 sur les seules pannes.

**[Figures : `results/kmeans_choose_k.png`, `results/kmeans_pca.png`, `results/kmeans_failure_rate.png`]**

---

## 6. Discussion

**Réponse à la question de recherche.** Avec les variables brutes, les méthodes d'ensemble détectent davantage de pannes (35 à 38 sur 51, contre 29 à 30 pour le meilleur modèle classique). Leur avantage se concentre sur les pannes HDF et OSF, qui dépendent de **combinaisons** de variables (écart de deux températures, produit usure × couple) qu'un ensemble d'arbres approxime mieux qu'un arbre seul. Lorsque ces combinaisons sont fournies explicitement, cet avantage disparaît presque (écart de 0,005 de PR-AUC) : **la qualité des variables compte plus que la complexité du modèle**. Avec les variables physiques, l'arbre de décision devient un excellent compromis : PR-AUC de 0,92, aucune fausse alarme, et des règles lisibles par un opérateur.

**Déséquilibre.** Sur ces données, `class_weight` et SMOTE agissent surtout comme un déplacement du seuil : ils échangent des fausses alarmes contre des pannes détectées sans améliorer le classement des machines par risque. Régler directement le seuil est plus simple et plus transparent. Le choix du seuil relève du **coût métier** (coût d'une panne non détectée par rapport à celui d'une inspection inutile).

**Limites.**
- 51 pannes de test : intervalles de confiance larges (≈ ± 0,1 de PR-AUC). Les écarts de quelques points ne sont pas significatifs.
- Données synthétiques générées par des règles : les variables physiques correspondent exactement à ces règles. Sur des données réelles, le gain serait probablement plus faible.
- Les pannes TWF (instant aléatoire entre 200 et 240 min d'usure) sont intrinsèquement imprévisibles avec ces variables.
- Le seuil réglé sur 51 pannes de validation se transpose imparfaitement au test.
- K-Means : silhouette faible, car les données ne forment pas de groupes naturels bien séparés.

---

## 7. Conclusion et perspectives

Nous avons comparé cinq modèles supervisés avec un protocole identique et sans fuite. Les méthodes d'ensemble sont les meilleures sur les variables brutes (XGBoost : PR-AUC 0,83), mais l'ajout de trois variables physiques simples réduit presque à zéro leur avance et permet à un arbre de décision interprétable d'atteindre une PR-AUC de 0,92 sans fausse alarme. Le réglage du seuil de décision est plus efficace que le rééquilibrage des classes. K-Means identifie un profil « ambiance chaude » à risque accru.

**Perspectives :** validation croisée répétée pour réduire l'incertitude ; seuil fondé sur une matrice de coûts réelle ; test sur des données industrielles réelles ; modélisation temporelle de l'usure pour anticiper les pannes TWF.

---

## Références

- L. Breiman, « Random Forests », *Machine Learning*, 45(1), 5–32, 2001.
- N. V. Chawla, K. W. Bowyer, L. O. Hall, W. P. Kegelmeyer, « SMOTE: Synthetic Minority Over-sampling Technique », *Journal of Artificial Intelligence Research*, 16, 321–357, 2002.
- T. Chen, C. Guestrin, « XGBoost: A Scalable Tree Boosting System », *Proceedings of KDD*, 2016.
- S. M. Lundberg, S.-I. Lee, « A Unified Approach to Interpreting Model Predictions », *NeurIPS*, 2017.
- S. Matzka, « Explainable Artificial Intelligence for Predictive Maintenance Applications », *Third International Conference on Artificial Intelligence for Industries (AI4I)*, 2020.
- F. Pedregosa et al., « Scikit-learn: Machine Learning in Python », *Journal of Machine Learning Research*, 12, 2825–2830, 2011.
- T. Saito, M. Rehmsmeier, « The Precision-Recall Plot Is More Informative than the ROC Plot When Evaluating Binary Classifiers on Imbalanced Datasets », *PLoS ONE*, 10(3), 2015.
- AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository, licence CC BY 4.0.
- **[À COMPLÉTER — M4]** : articles de l'état de l'art.
