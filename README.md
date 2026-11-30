# Maintenance prédictive — AI4I 2020 (Projet ML IDS4)

Prédire les pannes de machines industrielles (classification binaire) et identifier des profils de fonctionnement (K-Means).

**Question de recherche :** les méthodes d'ensemble (Random Forest, XGBoost) détectent-elles mieux les pannes rares que les modèles classiques (Arbre, KNN, SVM) ? Des variables physiques construites (puissance, écart de température, usure × couple) réduisent-elles cet écart ?

Voir `CLAUDE.md` pour le contexte complet, `tasks.md` pour le suivi des tâches, `REMARQUES.md` pour les règles de l'équipe et `analysis.md` pour les observations détaillées.

## Données

**AI4I 2020 Predictive Maintenance Dataset** — UCI Machine Learning Repository
https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset
Licence : **CC BY 4.0**. 10 000 lignes, 14 colonnes, ~3,4 % de pannes.

- `data/raw/ai4i2020.csv` : fichier original, non modifié
- `data/processed/{train,val,test}.csv` : split figé stratifié 70/15/15 (`random_state=42`)

## Installation

Environnement testé : conda, Python 3.14 (Python 3.10+ suffit normalement).

```bash
conda create -n ml python=3.14
conda activate ml
pip install -r requirements.txt
```

## Reproduction

```bash
jupyter notebook          # exécuter les notebooks dans l'ordre 01 → 06
```

Ou en ligne de commande (≈ 4 minutes au total) :

```bash
cd notebooks
for nb in 01_eda 02_classical_models 03_ensembles 04_comparison 05_kmeans 06_improvements; do
    jupyter nbconvert --to notebook --execute --inplace $nb.ipynb
done
```

| Notebook | Contenu | Sorties principales |
|---|---|---|
| `01_eda` | Exploration, déséquilibre, incohérences cible / modes | `results/eda_*.png` |
| `02_classical_models` | Dummy, régression logistique, Arbre, KNN, SVM | `models/{logreg,tree,knn,svm}.joblib` |
| `03_ensembles` | Random Forest, XGBoost, importances, SHAP | `models/{random_forest,xgboost}.joblib` |
| `04_comparison` | Comparaison finale sur le test, erreurs par mode, bootstrap | `results/comparison_5_models.csv`, `models/best_model.joblib` |
| `05_kmeans` | K-Means, choix de K, profils, ARI / NMI | `models/kmeans.joblib` |
| `06_improvements` | class_weight vs SMOTE, seuil, **ablation**, bruit | `results/ablation_physical_features.csv` |

Les notebooks 04 et 06 utilisent les modèles sauvegardés par 02 et 03 : respecter l'ordre.

## Démo

```bash
streamlit run app/streamlit_app.py
```

Saisie des paramètres d'une machine → probabilité de panne (XGBoost, seuil réglé sur la validation) + profil de fonctionnement (cluster K-Means).
Les modèles doivent exister dans `models/` (ils sont versionnés ; sinon exécuter les notebooks 02 à 05).

## Protocole

- Split figé 70/15/15, identique pour tous les modèles. Les modes de panne (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) ne sont **jamais** des variables d'entrée.
- Normalisation et SMOTE **dans un Pipeline**, ajustés sur le train uniquement.
- Hyperparamètres : `GridSearchCV` + `StratifiedKFold(5)` sur le train, score **PR-AUC**.
- Seuil de décision réglé sur la **validation** (F1 maximal).
- Test utilisé **une seule fois** pour l'évaluation finale.

## Résultats principaux (test, 51 pannes sur 1 500 machines)

| Modèle | Famille | PR-AUC (6 variables) | PR-AUC (+ variables physiques) | Pannes détectées (6 → 9 var.) | Fausses alarmes (6 → 9 var.) |
|---|---|---|---|---|---|
| Régression logistique | baseline | 0,43 | 0,48 | 25 → 24 | 29 → 27 |
| Arbre de décision | classique | 0,75 | **0,92** | 29 → 40 | 5 → **0** |
| KNN | classique | 0,55 | 0,65 | 29 → 33 | 49 → 26 |
| SVM | classique | 0,77 | 0,82 | 30 → 31 | 7 → 7 |
| Random Forest | ensemble | 0,80 | **0,92** | 35 → **43** | 8 → **0** |
| XGBoost | ensemble | **0,83** | 0,87 | **38** → **43** | 13 → 5 |

- **Avec les 6 variables d'origine**, les ensembles sont les meilleurs (XGBoost : 38 pannes sur 51). L'avantage est probable mais pas statistiquement certain (bootstrap : XGBoost > SVM dans 91 % des tirages).
- **Avec les variables physiques**, tous les modèles progressent et l'écart entre le meilleur ensemble et le meilleur modèle classique passe de **0,061 à 0,005** de PR-AUC : un simple arbre atteint 0,92.
- Les pannes d'usure d'outil (**TWF**) restent indétectables (panne aléatoire entre 200 et 240 min d'usure).
- `class_weight` et SMOTE augmentent le rappel au seuil 0,5 mais pas la PR-AUC : régler le seuil suffit.
- **K-Means (K = 3)** : profils « ambiance froide », « ambiance chaude », « haute vitesse / faible couple ». Le profil chaud a un taux de panne 2,5 fois plus élevé et contient toutes les pannes HDF.

## Structure

```
data/raw/            données brutes
data/processed/      split figé
notebooks/           01_eda → 06_improvements
src/data.py          chargement, nettoyage, split, variables physiques
src/evaluate.py      métriques communes et réglage du seuil
src/models.py        pipelines, grilles d'hyperparamètres, GridSearchCV
results/             tableaux CSV et figures
models/              modèles entraînés (.joblib)
app/                 démo Streamlit
report/              rapport et slides
```

## Utilisation du pipeline commun

```python
import sys; sys.path.append("..")   # depuis un notebook de notebooks/

from src.data import load_splits, get_X_y, FEATURES_WITH_PHYSICS
from src.evaluate import train_model, evaluate_model, results_table

train, val, test = load_splits()           # NE PAS refaire le split
X_train, y_train = get_X_y(train)          # 6 variables d'origine, modes de panne exclus
X_train9, _ = get_X_y(train, features=FEATURES_WITH_PHYSICS)   # + power, temp_diff, strain
```

Pour régénérer le split (normalement inutile) : `python -m src.data`

## Référence des données

S. Matzka, « Explainable Artificial Intelligence for Predictive Maintenance Applications », *Third International Conference on Artificial Intelligence for Industries (AI4I)*, 2020.
Jeu de données : UCI Machine Learning Repository, licence CC BY 4.0.
