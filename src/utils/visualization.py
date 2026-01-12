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

PALETTE_8CLASS = np.array([
    [128, 64, 128],   # 0: route
    [244, 35, 232],   # 1: trottoir
    [70, 70, 70],     # 2: bâtiments/murs
    [220, 220, 0],    # 3: panneaux/feux
    [107, 142, 35],   # 4: végétation/terrain
    [70, 130, 180],   # 5: ciel
    [220, 20, 60],    # 6: piétons/riders
    [0, 0, 142],      # 7: véhicules
    [0, 0, 0]         # 255: ignore (affiché en noir)
], dtype=np.uint8)

def decode_segmentation_mask(mask, palette=PALETTE_8CLASS):
    """
    Convertit une image de masques (valeurs entre 0 et 7 ou 255) en image RGB.
    """
    rgb_mask = np.zeros((*mask.shape, 3), dtype=np.uint8)

    for class_id in range(8):  # de 0 à 7
        rgb_mask[mask == class_id] = palette[class_id]

    rgb_mask[mask == 255] = palette[8]  # classe ignorée → noir

    return rgb_mask

def show_image_mask_batch_colored(dataset, n=3):
    images, masks = [], []

    for img, mask in dataset.take(n):
        images.append(img.numpy())
        masks.append(decode_segmentation_mask(mask.numpy()[..., 0]))

    plt.figure(figsize=(4 * n, 6))
    
    for i in range(n):
        plt.subplot(2, n, i + 1)
        plt.imshow(images[i])
        plt.title(f"Image {i+1}")
        plt.axis("off")
        
    for i in range(n):
        plt.subplot(2, n, n + i + 1)
        plt.imshow(masks[i])
        plt.title(f"Masque {i+1}")
        plt.axis("off")

    plt.tight_layout()
    plt.show()

def display_prediction_sample(model, dataset, palette, save_dir, n=3, show_error_map=False, ignore_label=255):
    """
    Affiche et sauvegarde n échantillons avec image, masque réel, prédiction (+ carte d'erreur optionnelle).
    """
    os.makedirs(save_dir, exist_ok=True)

    for i, (images, masks) in enumerate(dataset.take(n)):
        preds = model.predict(images)

        for j in range(images.shape[0]):
            image = images[j].numpy()
            mask_true = tf.squeeze(masks[j]).numpy()
            mask_pred = tf.argmax(preds[j], axis=-1).numpy()

            # Conversion pour affichage
            image_vis = (image * 255).astype(np.uint8)
            mask_true_rgb = decode_segmentation_mask(mask_true, palette)
            mask_pred_rgb = decode_segmentation_mask(mask_pred, palette)

            # Préparer le subplot
            n_cols = 4 if show_error_map else 3
            fig, axs = plt.subplots(1, n_cols, figsize=(4 * n_cols, 4))

            axs[0].imshow(image_vis)
            axs[0].set_title("Image")

            axs[1].imshow(mask_true_rgb)
            axs[1].set_title("Masque réel")

            axs[2].imshow(mask_pred_rgb)
            axs[2].set_title("Prédiction")

            if show_error_map:
                error_map = compute_error_map(mask_true, mask_pred, ignore_label)
                axs[3].imshow(error_map)
                axs[3].set_title("Carte d'erreur")

            for ax in axs:
                ax.axis("off")

            fig.suptitle(f"Échantillon {i}-{j}")
            plt.tight_layout()

            # Nom du fichier
            suffix = "errormap" if show_error_map else "simple"
            save_path = os.path.join(save_dir, f"sample_{i}_{j}_{suffix}.png")
            plt.savefig(save_path, bbox_inches="tight")
            plt.show()
            plt.close()

            print(f"Sauvegardé :-) : {save_path}")
            
def plot_training_curves(history, save_path=None):
    metrics = ["loss", "dice_coefficient", "mean_iou_with_ignore", "pixel_accuracy"]

    plt.figure(figsize=(20, 10))
    for i, metric in enumerate(metrics):
        plt.subplot(2, 2, i + 1)
        plt.plot(history.history[metric], label="Train")
        plt.plot(history.history[f"val_{metric}"], label="Val")
        plt.title(metric.replace("_", " ").title())
        plt.xlabel("Epochs")
        plt.ylabel(metric)
        plt.legend()
        plt.grid(True)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path)
        print(f"Graphique sauvegardé ;-) : {save_path}")
    plt.show()

def show_image_mask_batch_colored_augmented(dataset, n=3):
    images, masks = [], []

    for img, mask in dataset.take(n):
        # ➤ Inverse preprocessing uniquement pour affichage
        img = postprocess_for_display(img)
        images.append(img.numpy())
        masks.append(decode_segmentation_mask(mask.numpy()[..., 0]))

    plt.figure(figsize=(4 * n, 6))

    for i in range(n):
        plt.subplot(2, n, i + 1)
        plt.imshow(images[i])
        plt.title(f"Image {i+1}")
        plt.axis("off")

    for i in range(n):
        plt.subplot(2, n, n + i + 1)
        plt.imshow(masks[i])
        plt.title(f"Masque {i+1}")
        plt.axis("off")

    plt.tight_layout()
    plt.show()

def compute_error_map(mask_true, mask_pred, ignore_label=255):
    """
    Calcule une carte d’erreur pour visualiser TP, FP, FN, etc.
    """
    h, w = mask_true.shape

    # Masques valides
    valid_mask = mask_true != ignore_label

    error_map = np.zeros((h, w, 3), dtype=np.uint8)

    # Cas : vraie classe = prédiction
    correct = (mask_pred == mask_true) & valid_mask
    error_map[correct] = [0, 255, 0]  # VERT = TP

    # Cas : prédiction fausse ≠ ignore
    wrong = (mask_pred != mask_true) & valid_mask
    error_map[wrong] = [255, 0, 0]  # ROUGE = FP

    # Cas : pixel ignoré mais présent dans vrai masque
    missed = (mask_pred == ignore_label) & valid_mask
    error_map[missed] = [0, 0, 255]  # BLEU = FN

    return error_map


def postprocess_for_display(image):
    """
    Ramène une image normalisée avec preprocess_input à un format affichable [0, 255]
    """
    image = image + [123.68, 116.779, 103.939] # inverse de preprocess_input
    image = tf.clip_by_value(image, 0, 255)
    return tf.cast(image, tf.uint8)



