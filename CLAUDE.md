# CLAUDE.md — Projet IDS4 Machine Learning, Sujet 1 : Maintenance prédictive

## Contexte

Projet de groupe (5 membres) du module Machine Learning IDS4.
Objectif : **prédire les défaillances d'équipements industriels** à partir de leurs mesures de fonctionnement (classification binaire panne / pas de panne), puis **identifier des profils de fonctionnement** avec K-Means et étudier la répartition des pannes dans ces profils.

- Soumission (lien Git, rapport, démo) sur Classroom : **06/12 avant minuit**
- Soutenance : **08/12**

## Question de recherche

> Les méthodes d'ensemble (Random Forest, XGBoost) détectent-elles mieux les pannes rares que les modèles classiques (Arbre, KNN, SVM) ? Des variables physiques construites (puissance, écart de température, usure × couple) réduisent-elles cet écart ?

La contribution principale est une **étude d'ablation** avec et sans variables physiques, complétée par le traitement du déséquilibre et le réglage du seuil de décision.

## Jeu de données

**AI4I 2020 Predictive Maintenance Dataset (UCI)** : https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset
Licence CC BY 4.0 : citer la source dans le rapport et le README.

- 10 000 lignes, données synthétiques reflétant une maintenance industrielle réelle
- Variables d'entrée : `Type` (L/M/H), `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`
- Cible : `Machine failure` (environ **3,4 % de pannes** : classes très déséquilibrées)
- Modes de panne : `TWF`, `HDF`, `PWF`, `OSF`, `RNF`

### ⚠️ Règles anti-fuite (à respecter impérativement)

- **Ne jamais utiliser `TWF`, `HDF`, `PWF`, `OSF`, `RNF` comme variables d'entrée** : ils révèlent la cible. Ils servent uniquement à l'analyse des erreurs (quel type de panne est raté ?) et à la comparaison avec les clusters (ARI/NMI).
- Supprimer les identifiants `UDI` et `Product ID`.
- Toute normalisation, tout encodage ou rééchantillonnage (SMOTE) se fait **dans un `Pipeline` sklearn / imblearn**, ajusté sur le train uniquement.
- **Le découpage train/validation/test est figé** (stratifié 70/15/15, `random_state=42`) et commun aux 5 modèles. Ne pas le modifier ni le recréer dans les notebooks : le charger depuis `data/processed/`.
- Le test set ne sert qu'à l'évaluation finale. Le réglage des hyperparamètres et du seuil se fait sur le train (CV) et la validation.

## Méthodes

**Supervisé** (comparés sur les mêmes partitions, protocole identique) :
- Baseline : `DummyClassifier` + régression logistique
- Arbre de décision, KNN, SVM (KNN et SVM nécessitent `StandardScaler`)
- Random Forest, XGBoost (`scale_pos_weight` pour le déséquilibre)
- Réglage : `GridSearchCV` / `RandomizedSearchCV` + `StratifiedKFold(5)`, score de référence F1 ou PR-AUC

**Non supervisé** : K-Means sur les variables de fonctionnement normalisées, sans utiliser la cible pour l'entraînement. K testé de 2 à 10. K-Means est évalué **séparément** et n'est jamais classé avec les modèles supervisés.

**Variables physiques construites** (pour l'ablation) :
- `power = torque * rotational_speed * 2π / 60` (W)
- `temp_diff = process_temperature - air_temperature` (K)
- `strain = tool_wear * torque`

## Métriques

- **Classification** : rappel de la classe panne (prioritaire), précision, F1, PR-AUC, ROC-AUC, matrice de confusion, temps d'entraînement et de prédiction. **Ne jamais se limiter à l'accuracy** (un modèle qui ne prédit jamais de panne obtient environ 96,6 %).
- **Clustering** : inertie (coude), silhouette, Davies-Bouldin, stabilité (ARI entre initialisations), ARI/NMI par rapport aux modes de panne, interprétation des profils.

Toutes les évaluations supervisées passent par la fonction commune de `src/evaluate.py` pour garantir des résultats comparables.

## Structure du dépôt

```
.
├── CLAUDE.md
├── README.md               # installation, reproduction, résultats
├── requirements.txt
├── data/
│   ├── raw/                # ai4i2020.csv (non modifié)
│   └── processed/          # splits figés train/val/test
├── notebooks/
│   ├── 01_eda.ipynb                 # M1
│   ├── 02_classical_models.ipynb    # M2
│   ├── 03_ensembles.ipynb           # M3
│   ├── 04_comparison.ipynb          # M3
│   ├── 05_kmeans.ipynb              # M4
│   └── 06_improvements.ipynb        # M5
├── src/
│   ├── data.py             # chargement, nettoyage, split, variables physiques
│   ├── evaluate.py         # métriques et temps communs
│   └── models.py           # pipelines et grilles d'hyperparamètres
├── app/
│   └── streamlit_app.py    # démo de prédiction du risque de panne
├── models/                 # modèles entraînés (.joblib)
├── results/                # tableaux CSV et figures
└── report/                 # rapport et slides
```

## Commandes

```bash
pip install -r requirements.txt
jupyter notebook                      # exécuter les notebooks dans l'ordre 01 → 06
streamlit run app/streamlit_app.py    # lancer la démo
```

## Conventions

- Python 3.10+, bibliothèques : pandas, numpy, scikit-learn, xgboost, imbalanced-learn, matplotlib, seaborn, shap, streamlit, joblib.
- `RANDOM_STATE = 42` partout, défini une seule fois dans `src/data.py`.
- Le code réutilisable va dans `src/`. Les notebooks importent ces fonctions et n'en contiennent pas de copies.
- Les résultats sont sauvegardés dans `results/` (CSV pour les tableaux, PNG pour les figures) avec des noms explicites, par ex. `results/comparison_5_models.csv`.
- Une branche Git par membre, fusion vers `main` par pull request. Commits courts et explicites.
- Code et commentaires : noms de variables en anglais, commentaires et rapport en français.

## Répartition de l'équipe

| Membre | Rôle | Périmètre |
|---|---|---|
| M1 | Données & pipeline (+ Git) | EDA, nettoyage, split figé, `src/data.py`, `src/evaluate.py`, variables physiques, README |
| M2 | Modèles classiques | Baseline, Arbre, KNN, SVM, réglage et temps |
| M3 | Ensembles & comparaison | Random Forest, XGBoost, importance des variables / SHAP, tableau comparatif, analyse des pannes non détectées |
| M4 | K-Means & état de l'art | Clustering, choix de K, profils, bibliographie, assemblage du rapport |
| M5 | Amélioration & démo | class_weight vs SMOTE, réglage du seuil, ablation, application Streamlit |

## Livrables

1. Rapport : abstract, introduction et problématique, travaux connexes, méthodologie, protocole expérimental, résultats, discussion, conclusion et perspectives, références.
2. Code source documenté sur Git avec instructions de reproduction.
3. Démonstration (Streamlit) : saisie des paramètres d'une machine, affichage de la probabilité de panne et du cluster.
4. Présentation orale.
