"""
main.py
Point d'entrée CLI du pipeline ML.

Exemples :
    python main.py --prepare
    python main.py --train
    python main.py --evaluate
    python main.py --predict 850 0 43 2 125510.82 1 1 1 79084.10
    python main.py --all
"""

import argparse
import sys

from model_pipeline import (
    evaluate_model,
    load_model,
    predict,
    prepare_data,
    save_model,
    train_model,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Pipeline ML - Churn clients")
    parser.add_argument(
        "--data", default="Churn_Modelling.csv", help="Chemin du fichier CSV"
    )
    parser.add_argument(
        "--model", default="classifier.joblib", help="Chemin du modèle sauvegardé"
    )
    parser.add_argument(
        "--prepare", action="store_true", help="Charger et prétraiter les données"
    )
    parser.add_argument(
        "--train", action="store_true", help="Entraîner et sauvegarder le modèle"
    )
    parser.add_argument(
        "--evaluate", action="store_true", help="Évaluer le modèle sauvegardé"
    )
    parser.add_argument(
        "--predict",
        nargs=9,
        type=float,
        metavar="V",
        help="CreditScore Gender Age Tenure Balance "
        "NumOfProducts HasCrCard IsActiveMember "
        "EstimatedSalary",
    )
    parser.add_argument(
        "--all", action="store_true", help="Exécuter prepare + train + evaluate"
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if not any([args.prepare, args.train, args.evaluate, args.predict, args.all]):
        print("Aucune action demandée. Utilisez --help.")
        sys.exit(1)

    if args.prepare or args.train or args.evaluate or args.all:
        X_train, X_test, y_train, y_test = prepare_data(args.data)

    if args.train or args.all:
        model = train_model(X_train, y_train)
        save_model(model, args.model)

    if args.evaluate or args.all:
        model = load_model(args.model)
        evaluate_model(model, X_test, y_test)

    if args.predict:
        model = load_model(args.model)
        result = predict(model, args.predict)
        print(
            "Prédiction :",
            (
                "Le client quittera la banque (1)"
                if result[0] == 1
                else "Le client restera (0)"
            ),
        )


if __name__ == "__main__":
    main()
