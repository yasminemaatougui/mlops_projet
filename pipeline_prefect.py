"""Pipeline Prefect pour le projet Churn."""

import argparse
import os
import subprocess  # nosec B404
import sys

from prefect import flow, get_run_logger, task

from model_pipeline import (
    evaluate_model,
    load_model,
    predict,
    prepare_data,
    save_model,
    train_model,
)

DATA_PATH = "Churn_Modelling.csv"
MODEL_PATH = "classifier.joblib"
REPO_URL = "https://github.com/yasminemaatougui/mlops_projet.git"

# On ne scanne que nos 3 fichiers (consigne de l'atelier)
FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]


def run_cmd(cmd):
    logger = get_run_logger()
    logger.info("Execution : %s", " ".join(cmd))
    subprocess.run(cmd, check=True)  # nosec B603


# ---------- TASKS : git ----------
@task(name="Recuperer le projet Git")
def git_clone():
    logger = get_run_logger()
    if not os.path.exists(".git"):
        logger.info("Clonage du repo : %s", REPO_URL)
        run_cmd(["git", "clone", REPO_URL, "."])
    else:
        logger.info("Repo deja present, mise a jour (git pull)")
        run_cmd(["git", "pull"])


# ---------- TASKS : dependances ----------
@task(name="Installer les dependances")
def install_dependencies():
    run_cmd([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])


# ---------- TASKS : suivi du code ----------
@task(name="Formatage du code")
def format_code():
    run_cmd([sys.executable, "-m", "black", *FILES])


@task(name="Qualite du code")
def check_quality():
    run_cmd([sys.executable, "-m", "flake8", "--max-line-length=88", *FILES])


@task(name="Securite du code")
def check_security():
    run_cmd([sys.executable, "-m", "bandit", "-q", *FILES])


@task(name="Tests unitaires")
def run_tests():
    run_cmd([sys.executable, "-m", "pytest", "tests/", "-v"])


# ---------- TASKS : data / modele ----------
@task(name="Preparation des donnees")
def task_prepare():
    return prepare_data(DATA_PATH)


@task(name="Entrainement du modele")
def task_train(X_train, y_train):
    return train_model(X_train, y_train)


@task(name="Sauvegarder le modele")
def task_save(model):
    save_model(model, MODEL_PATH)


@task(name="Charger le modele")
def task_load():
    return load_model(MODEL_PATH)


@task(name="Evaluer le modele")
def task_evaluate(model, X_test, y_test):
    result = evaluate_model(model, X_test, y_test)
    return result["accuracy"]


SAMPLE_FEATURES = [850, 0, 43, 2, 125510.82, 1, 1, 1, 79084.10]


@task(name="Prediction")
def task_predict(model, features=None):
    logger = get_run_logger()
    if features is None:
        features = SAMPLE_FEATURES
    result = predict(model, features)
    label = "quittera la banque (1)" if result[0] == 1 else "restera (0)"
    logger.info("Prediction : %s", label)
    return int(result[0])


# ---------- FLOWS ----------
@flow(name="install")
def install_flow():
    install_dependencies()


@flow(name="code")
def code_flow():
    format_code()
    check_quality()
    check_security()
    run_tests()


@flow(name="train")
def train_flow():
    X_train, X_test, y_train, y_test = task_prepare()
    model = task_train(X_train, y_train)
    task_save(model)


@flow(name="evaluate")
def evaluate_flow():
    X_train, X_test, y_train, y_test = task_prepare()
    model = task_load()
    task_evaluate(model, X_test, y_test)


@flow(name="all")
def all_flow():
    git_clone()
    install_dependencies()
    format_code()
    check_quality()
    check_security()
    run_tests()
    X_train, X_test, y_train, y_test = task_prepare()
    model = task_train(X_train, y_train)
    task_save(model)
    task_evaluate(model, X_test, y_test)
    task_predict(model)


FLOWS = {
    "install": install_flow,
    "code": code_flow,
    "all": all_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all")
    args = parser.parse_args()
    FLOWS[args.flow]()
