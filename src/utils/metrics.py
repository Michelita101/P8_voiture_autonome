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
from tensorflow.keras.metrics import MeanIoU

# ⚙️ Constante : label à ignorer (255 dans Cityscapes)
IGNORE_LABEL = 255
NUM_CLASSES = 8  # Les classes valides vont de 0 à 7


def dice_coefficient(y_true, y_pred, smooth=1e-6):
    """
    Dice Coefficient : mesure de similarité entre les masques prédits et réels.
    """
    y_pred = tf.argmax(y_pred, axis=-1)
    y_true = tf.squeeze(y_true, axis=-1)

    # Masque : on ignore les pixels à 255
    mask = tf.not_equal(y_true, 255)

    y_true = tf.boolean_mask(y_true, mask)
    y_pred = tf.boolean_mask(y_pred, mask)

    y_true_onehot = tf.one_hot(y_true, depth=8)
    y_pred_onehot = tf.one_hot(y_pred, depth=8)

    intersection = tf.reduce_sum(y_true_onehot * y_pred_onehot)
    union = tf.reduce_sum(y_true_onehot) + tf.reduce_sum(y_pred_onehot)

    return (2. * intersection + smooth) / (union + smooth)

def pixel_accuracy(y_true, y_pred):
    """
    Précision pixel : pourcentage de pixels correctement prédits (hors 255).
    """
    y_pred = tf.argmax(y_pred, axis=-1)
    y_true = tf.squeeze(y_true, axis=-1)
    matches = tf.equal(y_true, tf.cast(y_pred, tf.uint8))
    mask = tf.not_equal(y_true, 255)  # 255 = ignore
    matches = tf.logical_and(matches, mask)
    return tf.reduce_mean(tf.cast(matches, tf.float32))

class MeanIoUWithIgnore(tf.keras.metrics.Metric):
    """
    mIoU personnalisé pour ignorer la classe 255.
    """
    def __init__(self, num_classes=8, ignore_class=255, name="mean_iou_with_ignore", **kwargs):
        super().__init__(name=name, **kwargs)
        self.num_classes = num_classes
        self.ignore_class = ignore_class
        self.mean_iou = MeanIoU(num_classes=num_classes)

    def update_state(self, y_true, y_pred, sample_weight=None):
        # Convertir logits en prédictions (classe avec probas max)
        y_pred = tf.argmax(y_pred, axis=-1)
        y_true = tf.squeeze(y_true, axis=-1)

        # Masque : garder uniquement les pixels != 255
        mask = tf.not_equal(y_true, self.ignore_class)

        # Appliquer le masque
        y_true_masked = tf.boolean_mask(y_true, mask)
        y_pred_masked = tf.boolean_mask(y_pred, mask)

        # Mettre à jour le MeanIoU
        self.mean_iou.update_state(y_true_masked, y_pred_masked)

    def result(self):
        return self.mean_iou.result()

    def reset_state(self):
        self.mean_iou.reset_state()
