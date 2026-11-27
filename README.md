# Maintenance prédictive — AI4I 2020 (Projet ML IDS4)

Prédire les pannes de machines industrielles (classification binaire) et identifier des profils de fonctionnement (K-Means).
Voir `CLAUDE.md` pour le contexte complet et `tasks.md` pour le suivi des tâches.

## Données

**AI4I 2020 Predictive Maintenance Dataset** — UCI Machine Learning Repository
https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset
Licence : **CC BY 4.0**. 10 000 lignes, 14 colonnes, ~3,4 % de pannes.

- `data/raw/ai4i2020.csv` : fichier original, non modifié
- `data/processed/{train,val,test}.csv` : split figé stratifié 70/15/15 (`random_state=42`)

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Utilisation du pipeline commun (pour tous les membres)

```python
import sys; sys.path.append("..")   # depuis un notebook de notebooks/

from src.data import load_splits, get_X_y, RANDOM_STATE
from src.evaluate import train_model, evaluate_model, results_table

train, val, test = load_splits()           # NE PAS refaire le split
X_train, y_train = get_X_y(train)          # modes de panne exclus automatiquement
X_val, y_val = get_X_y(val)

train_time = train_model(model, X_train, y_train)
res = evaluate_model(model, X_val, y_val, name="Mon modèle", train_time=train_time)
results_table([res])                       # tableau pandas -> .to_csv("results/...")
```

Colonnes après nettoyage : `type` (L=0, M=1, H=2), `air_temperature`, `process_temperature`,
`rotational_speed`, `torque`, `tool_wear`, cible `machine_failure`, et les modes `TWF HDF PWF OSF RNF`
(gardés pour l'analyse des erreurs, **jamais en entrée**).

Pour régénérer le split (normalement inutile) : `python -m src.data`

## Structure

```
data/raw/            données brutes
data/processed/      split figé
notebooks/           01_eda → 06_improvements
src/data.py          chargement, nettoyage, split
src/evaluate.py      métriques communes
results/             tableaux CSV et figures
models/              modèles entraînés
app/                 démo Streamlit
report/              rapport et slides
```
