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
from utils.metrics import dice_coefficient, IGNORE_LABEL, NUM_CLASSES

def loss_fn(y_true, y_pred):
    """
    Fonction de perte principale :
    Sparse Categorical Crossentropy avec gestion de la classe ignorée (255).
    """
    # Suppression de la dimension inutile de y_true (passage de (H, W, 1) à (H, W))
    y_true = tf.squeeze(y_true, axis=-1)  # [B, H, W]
    y_true = tf.cast(y_true, tf.int32)
    y_pred = tf.cast(y_pred, tf.float32)

    # Création d’un masque pour ignorer les pixels à 255
    mask = tf.not_equal(y_true, 255)  # [B, H, W]

    # Filtrage avec le masque
    y_true = tf.boolean_mask(y_true, mask)           # [N]
    y_pred = tf.boolean_mask(y_pred, mask)           # [N, 8]

    return tf.keras.losses.sparse_categorical_crossentropy(
        y_true,
        y_pred,
        from_logits=True
    )


def dice_loss(y_true, y_pred, smooth=1e-6):
    """
    Dice Loss = 1 - Dice Coefficient
    (utile pour équilibrer la segmentation des petites classes)
    """
    # On récupère le dice coefficient depuis metrics.py
    dice = dice_coefficient(y_true, y_pred, smooth)
    return 1 - dice

def combined_loss(y_true, y_pred, alpha=0.7):
    """
    Combinaison de deux pertes :
    70% Crossentropy + 30% Dice Loss.
    Ajuste alpha selon les performances de ton modèle.
    """
    ce = loss_fn(y_true, y_pred)
    dl = dice_loss(y_true, y_pred)
    return alpha * ce + (1 - alpha) * dl
