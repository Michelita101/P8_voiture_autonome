import mlflow
import os
import time
import json

def start_mlflow_run(run_name=None, experiment_name="deeplab_segmentation"):
    """
    Démarre une session MLflow avec le nom du run et de l'expérience.
    """
    mlflow.set_experiment(experiment_name)
    mlflow.start_run(run_name=run_name)
    print(f":-) Run MLflow démarré : {run_name} (exp: {experiment_name})")


def log_hyperparams(params: dict):
    """
    Log les hyperparamètres dans MLflow.
    """
    for key, value in params.items():
        mlflow.log_param(key, value)
    print("Hyperparamètres loggés dans MLflow ;-)")


def log_metrics(metrics: dict, step=None):
    """
    Log les métriques d’évaluation.
    """
    for key, value in metrics.items():
        mlflow.log_metric(key, value, step=step)
    print(f"Métriques loggées : {metrics}")


def log_artifacts_from_dir(dir_path):
    """
    Log tous les fichiers contenus dans un dossier donné.
    """
    if os.path.exists(dir_path):
        mlflow.log_artifacts(dir_path)
        print(f"Artéfacts loggés depuis {dir_path}")
    else:
        print(f":-( Dossier non trouvé : {dir_path}")


def end_mlflow_run():
    """
    Termine proprement un run MLflow.
    """
    mlflow.end_run()
    print("Run MLflow terminé !")

def log_model_summary(model):
    """
    Sauvegarde le résumé du modèle dans MLflow sous forme de fichier texte.
    """
    from contextlib import redirect_stdout

    summary_path = os.path.join("reports", "model_summary.txt")
    os.makedirs(os.path.dirname(summary_path), exist_ok=True)

    with open(summary_path, "w") as f:
        with redirect_stdout(f):
            model.summary()

    mlflow.log_artifact(summary_path)
    print(f"Résumé du modèle loggé dans MLflow : {summary_path}")

