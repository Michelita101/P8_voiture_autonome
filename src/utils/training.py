import os
import numpy as np
import tensorflow as tf
import cv2
import albumentations as A
import mlflow
from tqdm import tqdm
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from pathlib import Path
import time

def train_model(model, train_ds, val_ds, model_name, report_dir, epochs=30, patience=5):
    """
    Entraîne le modèle avec callbacks. Retourne l'historique et le temps total.
    """
    # Création dossier si nécessaire
    model_dir = os.path.join(report_dir, "models")
    os.makedirs(model_dir, exist_ok=True)
    
    checkpoint_path = os.path.join(model_dir, f"{model_name}.h5")

    # Callbacks
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=patience, restore_best_weights=True
    )

    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=patience // 2, verbose=1
    )

    model_ckpt = tf.keras.callbacks.ModelCheckpoint(
        checkpoint_path,
        save_best_only=True,
        monitor="val_loss",
        verbose=1
    )

    callbacks = [early_stop, reduce_lr, model_ckpt]

    # Chronométrage
    print(f"Entraînement du modèle : {model_name}")
    start_time = time.time()

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1
    )

    training_time = (time.time() - start_time) / 60  # minutes
    print(f"Temps total d'entraînement : {training_time:.2f} minutes")

    return history, training_time
