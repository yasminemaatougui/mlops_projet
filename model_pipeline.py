"""
model_pipeline.py
Pipeline ML modulaire pour la prédiction du churn clients (Churn_Modelling.csv).

Fonctions :
    prepare_data()  : charger, nettoyer, encoder et découper les données
    train_model()   : entraîner un RandomForestClassifier
    evaluate_model(): calculer les métriques de performance
    save_model()    : sauvegarder le modèle avec joblib
    load_model()    : recharger un modèle sauvegardé
    predict()       : prédire pour de nouveaux clients
"""

import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

TARGET = "Exited"
COLUMNS_TO_DROP = ["RowNumber", "CustomerId", "Surname", "Geography"]
FEATURE_ORDER = [
    "CreditScore",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]


def prepare_data(csv_path="Churn_Modelling.csv", test_size=0.2, random_state=1):
    """
    Charge et prétraite les données, puis les sépare en train/test.

    Étapes (issues du notebook) : lecture du CSV, contrôle des valeurs
    manquantes/doublons, encodage de Gender (LabelEncoder), suppression des
    colonnes inutiles (RowNumber, CustomerId, Surname, Geography).

    Args:
        csv_path (str): chemin du fichier CSV.
        test_size (float): proportion du jeu de test (0 < test_size < 1).
        random_state (int): graine pour la reproductibilité.

    Returns:
        tuple: (X_train, X_test, y_train, y_test)
    """
    if not os.path.isfile(csv_path):
        raise FileNotFoundError(f"Fichier introuvable : {csv_path}")
    if not 0 < test_size < 1:
        raise ValueError("test_size doit être compris entre 0 et 1 (exclus).")

    df = pd.read_csv(csv_path)
    if TARGET not in df.columns:
        raise ValueError(f"Colonne cible '{TARGET}' absente du fichier.")

    # Contrôle qualité
    print(f"[prepare_data] Shape : {df.shape}")
    print(f"[prepare_data] Valeurs manquantes : {int(df.isna().sum().sum())}")
    print(f"[prepare_data] Doublons : {bool(df.duplicated().any())}")

    # Encodage et nettoyage
    df["Gender"] = LabelEncoder().fit_transform(df["Gender"])
    df = df.drop(columns=COLUMNS_TO_DROP)

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def train_model(X_train, y_train, n_estimators=100, random_state=42):
    """
    Entraîne un RandomForestClassifier.

    Args:
        X_train (pd.DataFrame): features d'entraînement.
        y_train (pd.Series): cible d'entraînement.
        n_estimators (int): nombre d'arbres.
        random_state (int): graine pour la reproductibilité.

    Returns:
        RandomForestClassifier: modèle entraîné.
    """
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    model.fit(X_train, y_train)
    print("[train_model] Modèle entraîné.")
    return model


def evaluate_model(model, X_test, y_test):
    """
    Évalue le modèle sur le jeu de test.

    Args:
        model: modèle entraîné (avec méthode predict).
        X_test (pd.DataFrame): features de test.
        y_test (pd.Series): cible de test.

    Returns:
        dict: accuracy, matrice de confusion et rapport de classification.
    """
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    matrix = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    print(f"[evaluate_model] Accuracy : {accuracy * 100:.2f}%")
    print(f"[evaluate_model] Matrice de confusion :\n{matrix}")
    print(f"[evaluate_model] Rapport de classification :\n{report}")

    return {"accuracy": accuracy, "confusion_matrix": matrix, "report": report}


def save_model(model, path="classifier.joblib"):
    """
    Sauvegarde le modèle avec joblib.

    Args:
        model: modèle à sauvegarder.
        path (str): chemin du fichier de sortie.
    """
    joblib.dump(model, path)
    print(f"[save_model] Modèle sauvegardé : {path}")


def load_model(path="classifier.joblib"):
    """
    Charge un modèle sauvegardé avec joblib.

    Args:
        path (str): chemin du fichier .joblib.

    Returns:
        Le modèle chargé.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Modèle introuvable : {path}")
    model = joblib.load(path)
    print(f"[load_model] Modèle chargé : {path}")
    return model


def predict(model, features):
    """
    Prédit le churn pour un ou plusieurs clients.

    Args:
        model: modèle entraîné.
        features (list): liste de valeurs (ou liste de listes) dans l'ordre
            FEATURE_ORDER, soit : CreditScore, Gender, Age, Tenure, Balance,
            NumOfProducts, HasCrCard, IsActiveMember, EstimatedSalary.

    Returns:
        ndarray: 1 = le client quittera la banque, 0 = il restera.
    """
    if features and not isinstance(features[0], (list, tuple)):
        features = [features]
    X_new = pd.DataFrame(features, columns=FEATURE_ORDER)
    return model.predict(X_new)
