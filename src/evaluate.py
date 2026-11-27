"""
Fonctions d'évaluation communes à TOUS les modèles supervisés.

Tout le monde utilise ces fonctions pour que les résultats soient comparables.

Exemple :

    from src.evaluate import train_model, evaluate_model, results_table

    train_time = train_model(model, X_train, y_train)
    res = evaluate_model(model, X_test, y_test, name="Arbre", train_time=train_time)

    # plusieurs modèles -> un tableau
    table = results_table([res_tree, res_knn, res_svm])
    table.to_csv("results/mon_tableau.csv")
"""

import time

import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def train_model(model, X_train, y_train):
    """Entraîne le modèle et renvoie le temps d'entraînement (en secondes)."""
    start = time.perf_counter()
    model.fit(X_train, y_train)
    return time.perf_counter() - start


def get_scores(model, X):
    """
    Score de "risque de panne" pour chaque ligne (plus grand = plus de risque).
    - predict_proba si le modèle le permet (probabilité de la classe 1)
    - sinon decision_function (ex. SVM sans probability=True)
    """
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def evaluate_model(model, X, y, name="model", train_time=None, threshold=0.5):
    """
    Évalue un modèle DÉJÀ entraîné sur (X, y).

    threshold : seuil de décision appliqué à la probabilité de panne
                (0.5 par défaut ; M5 le règle sur la validation).
                Ignoré si le modèle n'a pas de predict_proba.

    Renvoie un dictionnaire avec toutes les métriques du projet.
    """
    # Prédiction (on chronomètre le calcul des scores + des classes)
    start = time.perf_counter()
    scores = get_scores(model, X)
    if hasattr(model, "predict_proba"):
        y_pred = (scores >= threshold).astype(int)
    else:
        y_pred = model.predict(X)
    predict_time = time.perf_counter() - start

    # Matrice de confusion : tn = vrais négatifs, fp = fausses alarmes,
    # fn = pannes ratées, tp = pannes détectées
    tn, fp, fn, tp = confusion_matrix(y, y_pred, labels=[0, 1]).ravel()
    tn, fp, fn, tp = int(tn), int(fp), int(fn), int(tp)

    return {
        "model": name,
        "recall": recall_score(y, y_pred, zero_division=0),  # métrique prioritaire
        "precision": precision_score(y, y_pred, zero_division=0),
        "f1": f1_score(y, y_pred, zero_division=0),
        "pr_auc": average_precision_score(y, scores),
        "roc_auc": roc_auc_score(y, scores),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "train_time_s": train_time,
        "predict_time_s": predict_time,
        "threshold": threshold if hasattr(model, "predict_proba") else None,
    }


def results_table(results):
    """Transforme une liste de résultats (dictionnaires) en tableau pandas."""
    return pd.DataFrame(results).set_index("model").round(4)
