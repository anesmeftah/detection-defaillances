# tasks.md — Suivi des tâches du projet

> Fichier de suivi pour l'équipe et pour Claude Code. Voir `CLAUDE.md` pour le contexte, les règles anti-fuite et les conventions.
>
> **Légende :** `[ ]` à faire · `[~]` en cours · `[x]` terminé · `[!]` bloqué (préciser la raison)
>
> **Règle de mise à jour :** chaque membre met à jour ses cases à chaque commit important. Il met aussi à jour la section « État actuel » quand le travail en cours change. Claude Code lit ce fichier avant de commencer une tâche et le met à jour une fois la tâche finie.

---

## État actuel

- **Date de dernière mise à jour :** 30/11
- **Phase en cours :** Phase 2 — Modélisation (28/11–01/12)
- **Prochain jalon :** 01/12 — fin de la modélisation (5 modèles + K-Means + amélioration). Le jalon M1 du 27/11 est livré.
- **Travail en cours :**
  - M1 : Phase 1 terminée. Phase 2 : variables physiques ajoutées dans `src/data.py` (`add_physical_features`, `FEATURES_WITH_PHYSICS`). Suivant : vérifier les incohérences cible / modes de panne
  - M2 : _à compléter_
  - M3 : _à compléter_
  - M4 : _à compléter_
  - M5 : _à compléter_
- **Blocages / questions ouvertes :** env conda `ml` : il manque `imbalanced-learn`, `shap`, `streamlit` (à installer avant M5 / SHAP / démo)

---

## Calendrier

| Phase | Dates | Objectif |
|---|---|---|
| 1 | 25–27/11 | Cadrage, état de l'art, données, pipeline commun |
| 2 | 28/11–01/12 | Modélisation (5 modèles + K-Means + amélioration) |
| 3 | 02–03/12 | Analyse comparative, erreurs, ablation, démo |
| 4 | 04–05/12 | Rapport, README, reproductibilité |
| 5 | 06–08/12 | Soumission (06/12 minuit), répétition (07/12), soutenance (08/12) |

---

## M1 — Données & pipeline (+ Git)

Fichiers : `notebooks/01_eda.ipynb`, `src/data.py`, `src/evaluate.py`, `README.md`, `requirements.txt`

### Phase 1 — 🔴 jalon bloquant 27/11
- [x] Créer le dépôt Git, la structure de dossiers et les branches (une par membre)
- [x] Télécharger AI4I 2020 dans `data/raw/` ; décrire source, licence (CC BY 4.0), variables, dimensions
- [x] EDA : distributions, corrélations, déséquilibre (~3,4 % de pannes), répartition des modes de panne
- [x] Supprimer `UDI`, `Product ID` ; exclure `TWF`, `HDF`, `PWF`, `OSF`, `RNF` des variables d'entrée
- [x] Encoder `Type` (L/M/H)
- [x] Split stratifié 70/15/15 figé (`random_state=42`) sauvegardé dans `data/processed/`
- [x] `src/evaluate.py` : fonction commune (rappel, précision, F1, PR-AUC, ROC-AUC, matrice de confusion, temps)
- [ ] Prévenir l'équipe que le pipeline est prêt

### Phase 2
- [x] Variables physiques dans `src/data.py` : `power`, `temp_diff`, `strain`
- [ ] Vérifier les incohérences entre `Machine failure` et les modes de panne
- [ ] Aider M2 et M3 à brancher le pipeline

### Phase 3
- [ ] Relancer tous les notebooks de zéro (reproductibilité)
- [ ] Fixer les versions dans `requirements.txt`
- [ ] Centraliser les résultats et figures dans `results/`

### Phase 4
- [ ] Rapport : section Données (provenance, licence, limites), EDA, prétraitement
- [ ] README : installation, commandes, structure du dépôt, résultats principaux

### Phase 5
- [ ] Soumission sur Classroom le 06/12 avant minuit (lien Git, rapport, démo)
- [ ] 2–3 slides : données et prétraitement

---

## M2 — Modèles classiques

Fichiers : `notebooks/02_classical_models.ipynb`, `src/models.py`

### Phase 1
- [ ] Lire 2–3 articles qui utilisent arbre, KNN ou SVM pour détecter des pannes
- [ ] Noter leurs hyperparamètres et scores
- [ ] Préparer les grilles de recherche dans `src/models.py`

### Phase 2 _(dépend du jalon M1)_
- [ ] Baseline : `DummyClassifier` + régression logistique
- [ ] Arbre de décision : `max_depth`, `min_samples_leaf`, `class_weight`
- [ ] KNN : `n_neighbors`, `weights`, `metric` (avec `StandardScaler` dans le pipeline)
- [ ] SVM : `C`, `gamma`, noyau RBF / linéaire (avec `StandardScaler`, `probability=True`)
- [ ] `GridSearchCV` + `StratifiedKFold(5)`, score F1 ou PR-AUC
- [ ] Sauvegarder les meilleurs modèles dans `models/`

### Phase 3
- [ ] Évaluer sur le test avec `src/evaluate.py`
- [ ] Mesurer temps d'entraînement et de prédiction
- [ ] Visualiser l'arbre et ses règles de décision

### Phase 4
- [ ] Rapport : méthodologie (prétraitement par modèle, grilles, validation croisée)
- [ ] Rapport : résultats de la baseline et des 3 modèles (tableaux, courbes)

### Phase 5
- [ ] 2–3 slides : modèles classiques, réglages, résultats

---

## M3 — Ensembles & comparaison

Fichiers : `notebooks/03_ensembles.ipynb`, `notebooks/04_comparison.ipynb`

### Phase 1
- [ ] Lire les travaux publiés sur AI4I avec Random Forest / XGBoost
- [ ] Relever leurs protocoles et scores
- [ ] Installer `xgboost` et faire un test rapide

### Phase 2 _(dépend du jalon M1)_
- [ ] Random Forest : `n_estimators`, `max_depth`, `class_weight`
- [ ] XGBoost : `learning_rate`, `max_depth`, `n_estimators`, `scale_pos_weight`
- [ ] Même validation croisée que M2
- [ ] Importance des variables (+ SHAP si le temps le permet)

### Phase 3
- [ ] **Tableau comparatif des 5 modèles** sur le même test → `results/comparison_5_models.csv`
- [ ] Courbes PR et ROC superposées
- [ ] Analyse des pannes non détectées : quel mode (`TWF`, `HDF`, `PWF`, `OSF`) est raté ?
- [ ] Compromis performance / temps / interprétabilité

### Phase 4
- [ ] Rapport : ensembles et étude comparative
- [ ] Rapport : analyse des erreurs et discussion des compromis

### Phase 5
- [ ] 2–3 slides : comparaison des 5 modèles et analyse des erreurs

---

## M4 — K-Means & état de l'art

Fichiers : `notebooks/05_kmeans.ipynb`, `report/`

### Phase 1
- [ ] Lire 6 à 10 articles (maintenance prédictive, AI4I, déséquilibre)
- [ ] Tableau de synthèse : auteurs, dataset, modèles, métriques, scores
- [ ] Préparer la bibliographie

### Phase 2 _(dépend du jalon M1)_
- [ ] Variables : températures, vitesse, couple, usure, normalisées (cible exclue)
- [ ] K de 2 à 10 : inertie (coude), silhouette, Davies-Bouldin
- [ ] Stabilité : ARI entre 10 initialisations
- [ ] Choisir et justifier K

### Phase 3
- [ ] Décrire chaque cluster (moyennes, profil de fonctionnement)
- [ ] Taux de panne par cluster
- [ ] ARI / NMI face aux modes de panne
- [ ] Visualisation des clusters en 2D (PCA)
- [ ] Sauvegarder le modèle K-Means + scaler dans `models/` (pour la démo)

### Phase 4
- [ ] Rapport : volet non supervisé, travaux connexes
- [ ] Abstract, introduction, conclusion
- [ ] Assembler et mettre en forme le rapport final

### Phase 5
- [ ] 2–3 slides : introduction, problématique, K-Means

---

## M5 — Amélioration & démo

Fichiers : `notebooks/06_improvements.ipynb`, `app/streamlit_app.py`

### Phase 1
- [ ] Lire sur SMOTE, `class_weight` et le réglage du seuil
- [ ] Créer le squelette de l'appli Streamlit (formulaire de saisie des paramètres)

### Phase 2 _(dépend du jalon M1)_
- [ ] Comparer : sans traitement / `class_weight` / SMOTE (dans le pipeline imblearn, sur le train seulement)
- [ ] Régler le seuil sur la validation pour maximiser le rappel ou le F1
- [ ] Mesurer l'effet sur le nombre de pannes détectées

### Phase 3
- [ ] **Ablation** : meilleurs modèles avec / sans variables physiques
- [ ] Option : robustesse au bruit sur les capteurs
- [ ] Démo : saisie des paramètres → probabilité de panne + cluster (charge les modèles de `models/`)

### Phase 4
- [ ] Rapport : contribution, expériences complémentaires, discussion et limites

### Phase 5
- [ ] Démo en direct à la soutenance + vidéo de secours
- [ ] 2–3 slides : contribution
- [ ] Répétition générale le 07/12

---

## Tâches communes

- [ ] Chaque membre rédige sa section du rapport (avant le 05/12)
- [ ] Relecture croisée du rapport (05/12)
- [ ] Assemblage des slides (06/12)
- [ ] Vérification finale : `git clone` dans un dossier vide → installation → exécution des notebooks → lancement de la démo
- [ ] Soumission Classroom (06/12 avant minuit)
- [ ] Répétition (07/12)
- [ ] Soutenance (08/12)

---

## Journal des décisions

| Date | Décision | Raison |
|---|---|---|
| 25/11 | Dataset AI4I 2020 retenu (pas NASA C-MAPSS) | Tabulaire, adapté à la classification binaire ; C-MAPSS est orienté régression de durée de vie |
| 25/11 | Split stratifié 70/15/15, `random_state=42` | Classes déséquilibrées ; partitions identiques pour les 5 modèles |
| 25/11 | Métrique principale : rappel / F1 / PR-AUC | Seulement ~3,4 % de pannes : l'accuracy est trompeuse |
| 25/11 | Contribution : ablation des variables physiques | Ces variables correspondent à la façon dont les pannes HDF, PWF et OSF sont définies |
| 30/11 | Variables physiques calculées dans `load_splits()` (pas stockées dans les CSV) ; choix via `FEATURES` ou `FEATURES_WITH_PHYSICS` | Formule fixe ligne par ligne → pas de fuite, split figé intact, ablation = changer une seule liste |
| 30/11 | Environnement d'exécution : conda `ml` | Choix de l'équipe |
