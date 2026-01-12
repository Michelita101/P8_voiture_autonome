import numpy as np
from typing import Tuple
import cv2
from PIL import Image


# --- Paramètres fixes du modèle ---
INPUT_HEIGHT = 256   # à adapter
INPUT_WIDTH = 512    # idem
NUM_CLASSES = 8        # 8 classes principales Cityscapes


# Palette de couleurs simple
PALETTE_8CLASS = np.array([
    [128, 64, 128],   # 0: route
    [244, 35, 232],   # 1: trottoir
    [70, 70, 70],     # 2: bâtiments/murs
    [220, 220, 0],    # 3: panneaux/feux
    [107, 142, 35],   # 4: végétation/terrain
    [70, 130, 180],   # 5: ciel
    [220, 20, 60],    # 6: piétons/riders
    [0, 0, 142],      # 7: véhicules
])


def preprocess_image_inference(image_buffer: bytes) -> Tuple[np.ndarray, Image.Image]:
    """
    Prépare une image pour l’inférence :
    - chargement depuis un buffer
    - padding si besoin
    - crop centré
    - normalisation ResNet50
    """
    img = Image.open(image_buffer).convert("RGB")
    img_np = np.array(img)
    H, W = img_np.shape[:2]

    # Padding si nécessaire
    pad_h = max(INPUT_HEIGHT - H, 0)
    pad_w = max(INPUT_WIDTH - W, 0)

    if pad_h > 0 or pad_w > 0:
        img_np = cv2.copyMakeBorder(
            img_np,
            top=pad_h // 2,
            bottom=pad_h - pad_h // 2,
            left=pad_w // 2,
            right=pad_w - pad_w // 2,
            borderType=cv2.BORDER_REFLECT_101
        )

    # Crop centré
    H2, W2 = img_np.shape[:2]
    start_y = (H2 - INPUT_HEIGHT) // 2
    start_x = (W2 - INPUT_WIDTH) // 2
    img_np = img_np[start_y:start_y + INPUT_HEIGHT, start_x:start_x + INPUT_WIDTH]

    # Normalisation ResNet50
    x = img_np.astype(np.float32) / 127.5 - 1.0
    x = np.expand_dims(x, axis=0)  # (1, H, W, 3)

    return x, Image.fromarray(img_np)

def predict_mask(image_buffer, model) -> np.ndarray:
    """
    Prédit le mask depuis un buffer image + modèle déjà chargé.
    """
    x, _ = preprocess_image_inference(image_buffer)
    y_pred = model.predict(x)  # (1, H, W, NUM_CLASSES)
    mask = np.argmax(y_pred, axis=-1)[0]  # (H, W)
    return mask

def colorize_mask(mask: np.ndarray) -> Image.Image:
    """
    Transforme un mask de classes (H, W) en image RGB colorée selon PALETTE_8CLASS.
    """
    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)

    for class_id in range(NUM_CLASSES):
        color_mask[mask == class_id] = PALETTE_8CLASS[class_id]

    return Image.fromarray(color_mask)


