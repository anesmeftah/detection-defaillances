"""
Pipelines et grilles d'hyperparamètres des modèles supervisés.

Chaque fonction make_... renvoie un Pipeline sklearn non entraîné.
Le StandardScaler est DANS le pipeline : pendant la validation croisée,
il est ajusté uniquement sur la partie entraînement de chaque pli (pas de fuite).

Exemple d'utilisation dans un notebook :

    from src.models import make_tree, TREE_GRID, tune_model

    search = tune_model(make_tree(), TREE_GRID, X_train, y_train)
    best_model = search.best_estimator_

Dans les grilles, le préfixe "model__" indique que le paramètre concerne
l'étape appelée "model" du pipeline (ex. "model__max_depth").
"""

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.data import RANDOM_STATE

# Score utilisé pour choisir les hyperparamètres : PR-AUC ("average_precision").
# Il ne dépend pas du seuil de décision (le seuil est réglé ensuite par M5)
# et il est adapté aux classes très déséquilibrées.
SCORING = "average_precision"


# ---------------------------------------------------------------------------
# 1. Pipelines
# ---------------------------------------------------------------------------

def make_dummy():
    """Baseline naïve : prédit toujours la classe majoritaire (pas de panne)."""
    return Pipeline([
        ("model", DummyClassifier(strategy="most_frequent")),
    ])


def make_logreg():
    """Régression logistique, avec normalisation (sensible à l'échelle)."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])


def make_tree():
    """Arbre de décision : pas besoin de normalisation (il compare des seuils)."""
    return Pipeline([
        ("model", DecisionTreeClassifier(random_state=RANDOM_STATE)),
    ])


def make_knn():
    """KNN : normalisation obligatoire, car il calcule des distances."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier()),
    ])


def make_svm():
    """
    SVM : normalisation obligatoire (il calcule des distances).
    Utilisé pendant GridSearchCV : la PR-AUC est calculée avec decision_function,
    donc on n'a pas besoin de probabilités à cette étape.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(random_state=RANDOM_STATE)),
    ])


def make_svm_with_proba(kernel, C, gamma, class_weight):
    """
    SVM final, avec les meilleurs hyperparamètres, qui sait donner une probabilité de panne.

    Un SVM ne donne pas de probabilité, seulement un score (distance à la frontière).
    CalibratedClassifierCV transforme ce score en probabilité (méthode de Platt,
    apprise par validation croisée sur le train).
    Remarque : SVC(probability=True) fait la même chose, mais cette option
    est obsolète depuis scikit-learn 1.9.
    """
    svm = SVC(kernel=kernel, C=C, gamma=gamma, class_weight=class_weight,
              random_state=RANDOM_STATE)
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", CalibratedClassifierCV(svm, method="sigmoid", ensemble=False)),
    ])


def make_random_forest():
    """
    Random Forest : ensemble d'arbres, pas besoin de normalisation.
    n_jobs=1 : c'est GridSearchCV qui utilise les cœurs du processeur.
    """
    return Pipeline([
        ("model", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1)),
    ])


def make_xgboost():
    """XGBoost : ensemble d'arbres construits les uns après les autres (boosting)."""
    return Pipeline([
        ("model", XGBClassifier(random_state=RANDOM_STATE, n_jobs=1, eval_metric="logloss")),
    ])


def make_smote_pipeline(model):
    """
    Pipeline avec SMOTE (bibliothèque imbalanced-learn).

    SMOTE crée des pannes "synthétiques" en interpolant entre des pannes proches,
    pour équilibrer les classes. Dans un pipeline imblearn, SMOTE n'est appliqué
    QUE pendant fit (sur les données d'entraînement) : la validation et le test
    ne sont jamais modifiés, donc pas de fuite.

    Le StandardScaler est placé avant SMOTE car SMOTE cherche les plus proches
    voisins (calcul de distances). Pour les arbres, la normalisation ne change rien.
    """
    return ImbPipeline([
        ("scaler", StandardScaler()),
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("model", model),
    ])


# ---------------------------------------------------------------------------
# 2. Grilles d'hyperparamètres
# ---------------------------------------------------------------------------

# class_weight="balanced" donne plus de poids aux pannes (classe rare)
LOGREG_GRID = {
    "model__C": [0.01, 0.1, 1, 10, 100],
    "model__class_weight": [None, "balanced"],
}

TREE_GRID = {
    "model__max_depth": [3, 5, 7, 10, None],
    "model__min_samples_leaf": [1, 5, 10, 20],
    "model__class_weight": [None, "balanced"],
}

KNN_GRID = {
    "model__n_neighbors": [3, 5, 11, 21, 31, 51],
    "model__weights": ["uniform", "distance"],
    "model__metric": ["euclidean", "manhattan"],
}

# Deux sous-grilles : gamma n'a de sens que pour le noyau RBF
SVM_GRID = [
    {
        "model__kernel": ["rbf"],
        "model__C": [1, 10, 100, 1000],
        "model__gamma": ["scale", 0.1, 1],
        "model__class_weight": [None, "balanced"],
    },
    {
        "model__kernel": ["linear"],
        "model__C": [0.1, 1],
        "model__class_weight": [None, "balanced"],
    },
]

RF_GRID = {
    "model__n_estimators": [100, 300],
    "model__max_depth": [5, 10, None],
    "model__min_samples_leaf": [1, 5],
    "model__class_weight": [None, "balanced"],
}

# scale_pos_weight = (nombre de non-pannes) / (nombre de pannes) dans le train
# = 6763 / 237 ≈ 28.5 : chaque panne compte autant que 28,5 lignes normales.
SCALE_POS_WEIGHT = 28.5

XGB_GRID = {
    "model__learning_rate": [0.01, 0.05, 0.1, 0.3],
    "model__max_depth": [3, 5, 7, 9],
    "model__n_estimators": [100, 300],
    "model__scale_pos_weight": [1, SCALE_POS_WEIGHT],
}


# ---------------------------------------------------------------------------
# 3. Réglage des hyperparamètres
# ---------------------------------------------------------------------------

def tune_model(pipeline, param_grid, X_train, y_train, scoring=SCORING):
    """
    Cherche les meilleurs hyperparamètres avec GridSearchCV
    et une validation croisée stratifiée à 5 plis (même découpage pour tous les modèles).

    Renvoie l'objet GridSearchCV entraîné :
    - search.best_params_    : meilleurs hyperparamètres
    - search.best_score_     : score moyen en validation croisée
    - search.best_estimator_ : pipeline ré-entraîné sur tout le train
    """
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    search = GridSearchCV(
        pipeline,
        param_grid,
        scoring=scoring,
        cv=cv,
        n_jobs=-1,  # utilise tous les cœurs du processeur
    )
    search.fit(X_train, y_train)
    return search
