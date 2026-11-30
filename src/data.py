"""
Chargement, nettoyage et découpage du jeu de données AI4I 2020.

Utilisation typique dans un notebook :

    from src.data import load_splits, get_X_y

    train, val, test = load_splits()
    X_train, y_train = get_X_y(train)
    X_val, y_val = get_X_y(val)

    # avec les variables physiques (power, temp_diff, strain)
    from src.data import FEATURES_WITH_PHYSICS
    X_train, y_train = get_X_y(train, features=FEATURES_WITH_PHYSICS)

Pour (re)créer les fichiers de data/processed/ (à faire UNE seule fois, par M1) :

    python -m src.data
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Graine aléatoire unique pour tout le projet
RANDOM_STATE = 42

# Chemins (calculés à partir de ce fichier, donc indépendants du dossier courant)
ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT_DIR / "data" / "raw" / "ai4i2020.csv"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

# Noms de colonnes plus simples (sans espaces ni crochets : XGBoost refuse les "[ ]")
RENAME_COLUMNS = {
    "Type": "type",
    "Air temperature [K]": "air_temperature",
    "Process temperature [K]": "process_temperature",
    "Rotational speed [rpm]": "rotational_speed",
    "Torque [Nm]": "torque",
    "Tool wear [min]": "tool_wear",
    "Machine failure": "machine_failure",
}

# Variables d'entrée du modèle
FEATURES = [
    "type",
    "air_temperature",
    "process_temperature",
    "rotational_speed",
    "torque",
    "tool_wear",
]

# Variables physiques construites (pour l'étude d'ablation)
PHYSICAL_FEATURES = [
    "power",      # puissance mécanique (W)
    "temp_diff",  # écart de température (K)
    "strain",     # usure x couple
]

# Variables d'entrée AVEC les variables physiques (6 + 3 = 9 variables)
FEATURES_WITH_PHYSICS = FEATURES + PHYSICAL_FEATURES

# Variable cible
TARGET = "machine_failure"

# Modes de panne : ils révèlent la cible -> JAMAIS en entrée du modèle.
# On les garde dans les fichiers uniquement pour l'analyse des erreurs et le clustering.
FAILURE_MODES = ["TWF", "HDF", "PWF", "OSF", "RNF"]

# Encodage de Type : L (low) < M (medium) < H (high) -> ordre naturel de qualité.
# C'est une table fixe (rien n'est appris sur les données), donc pas de fuite.
TYPE_MAPPING = {"L": 0, "M": 1, "H": 2}


def load_raw():
    """Lit le fichier CSV brut, sans aucune modification."""
    return pd.read_csv(RAW_PATH)


def clean(df):
    """
    Nettoie le jeu brut :
    - supprime les identifiants UDI et Product ID (aucune information utile)
    - renomme les colonnes
    - encode Type en entier (L=0, M=1, H=2)
    """
    df = df.drop(columns=["UDI", "Product ID"])
    df = df.rename(columns=RENAME_COLUMNS)
    df["type"] = df["type"].map(TYPE_MAPPING)
    return df


def split_data(df):
    """
    Découpage stratifié 70 / 15 / 15 (train / validation / test).

    On fait deux découpages successifs :
    1) 70 % train  |  30 % reste
    2) le reste est coupé en deux : 15 % validation | 15 % test
    La stratification garde ~3,4 % de pannes dans chaque partie.
    """
    train, rest = train_test_split(
        df, test_size=0.30, stratify=df[TARGET], random_state=RANDOM_STATE
    )
    val, test = train_test_split(
        rest, test_size=0.50, stratify=rest[TARGET], random_state=RANDOM_STATE
    )
    return train, val, test


def save_splits(train, val, test):
    """Enregistre les trois parties dans data/processed/."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(PROCESSED_DIR / "train.csv", index=False)
    val.to_csv(PROCESSED_DIR / "val.csv", index=False)
    test.to_csv(PROCESSED_DIR / "test.csv", index=False)


def add_physical_features(df):
    """
    Ajoute les 3 variables physiques au tableau.

    - power     = couple x vitesse angulaire = torque * rotational_speed * 2π / 60  (W)
                  (on convertit les tours/minute en radians/seconde avec 2π / 60)
    - temp_diff = process_temperature - air_temperature  (K)
    - strain    = tool_wear * torque  (contrainte subie par l'outil)

    Ces calculs se font ligne par ligne avec une formule fixe :
    rien n'est appris sur les données, donc il n'y a pas de fuite.
    """
    df = df.copy()  # on ne modifie pas le tableau d'origine
    df["power"] = df["torque"] * df["rotational_speed"] * 2 * np.pi / 60
    df["temp_diff"] = df["process_temperature"] - df["air_temperature"]
    df["strain"] = df["tool_wear"] * df["torque"]
    return df


def load_splits():
    """
    Charge le découpage figé (train, val, test) depuis data/processed/.
    À utiliser dans TOUS les notebooks : ne jamais refaire le split soi-même.

    Les variables physiques (power, temp_diff, strain) sont ajoutées
    automatiquement. Les fichiers CSV, eux, ne sont jamais modifiés.
    Pour choisir les variables d'entrée :
        get_X_y(train)                                   -> 6 variables d'origine
        get_X_y(train, features=FEATURES_WITH_PHYSICS)   -> 9 variables
    """
    train = pd.read_csv(PROCESSED_DIR / "train.csv")
    val = pd.read_csv(PROCESSED_DIR / "val.csv")
    test = pd.read_csv(PROCESSED_DIR / "test.csv")

    train = add_physical_features(train)
    val = add_physical_features(val)
    test = add_physical_features(test)
    return train, val, test


def get_X_y(df, features=FEATURES):
    """
    Sépare les variables d'entrée X et la cible y.
    Les modes de panne (TWF, HDF, ...) ne sont jamais inclus dans X.
    """
    X = df[features]
    y = df[TARGET]
    return X, y


def main():
    """Crée les fichiers train/val/test à partir du CSV brut."""
    df = clean(load_raw())
    train, val, test = split_data(df)
    save_splits(train, val, test)

    print("Découpage enregistré dans", PROCESSED_DIR)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        print(f"  {name:5s}: {len(part):5d} lignes, {part[TARGET].mean():.2%} de pannes")


if __name__ == "__main__":
    main()
