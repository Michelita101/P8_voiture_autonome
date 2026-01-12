import os
import cv2
import numpy as np
import tensorflow as tf
from tqdm import tqdm
from tensorflow.keras.applications.resnet50 import preprocess_input

LABELID_TO_8CLASS = {
    7: 0,    # road
    8: 1,    # sidewalk
    11: 2, 12: 2, 13: 2,     # construction elements
    17: 3, 19: 3, 20: 3,     # objects
    21: 4, 22: 4,            # vegetation + terrain
    23: 5,                  # sky
    24: 6, 25: 6,            # person & rider
    26: 7, 27: 7, 28: 7, 31: 7, 32: 7, 33: 7  # vehicles
}

def map_to_8_classes(label_mask, mapping):
    """
    Convertit un masque labelId (Cityscapes) en masque à 8 classes.
    Les classes non mappées sont marquées 255 (ignorées).
    """
    new_mask = np.ones_like(label_mask, dtype=np.uint8) * 255  # classe ignorée
    for label_id, class_8 in mapping.items():
        new_mask[label_mask == label_id] = class_8
    return new_mask

def resize_and_save(image_path, mask_path, output_dir_img, output_dir_mask, size=(256, 512)):
    """
    Redimensionne une image et son masque associé, puis les sauvegarde dans des dossiers distincts.
    size = (height, width) → conversion explicite pour OpenCV (width, height)
    """

    # Vérifier les chemins d'entrée
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image introuvable ! : {image_path}")
    if not os.path.exists(mask_path):
        raise FileNotFoundError(f"Masque introuvable ! : {mask_path}")

    # Charger l'image
    image = cv2.imread(image_path)
    if image is None:
        with open("erreurs_images.txt", "a") as f:
            f.write(f"{image_path}\n")
        print(f"Image illisible, ignorée : {image_path} !")
        return  # On saute cette image

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Charger le masque
    label_mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
    if label_mask is None:
        with open("erreurs_masques.txt", "a") as f:
            f.write(f"{mask_path}\n")
        print(f"Masque illisible, ignoré : {mask_path} !")
        return  # On saute ce masque

    # Conversion du masque en 8 classes
    converted_mask = map_to_8_classes(label_mask, LABELID_TO_8CLASS)

    # Resize : OpenCV attend (width, height)
    h, w = size
    image_resized = cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)
    mask_resized = cv2.resize(converted_mask, (w, h), interpolation=cv2.INTER_NEAREST)

    # Préparer les chemins de sortie
    os.makedirs(output_dir_img, exist_ok=True)
    os.makedirs(output_dir_mask, exist_ok=True)

    name = os.path.basename(image_path).replace("_leftImg8bit.png", "")
    img_out_path = os.path.join(output_dir_img, f"{name}.png")
    mask_out_path = os.path.join(output_dir_mask, f"{name}_mask.png")

    # Enregistrer sur disque
    cv2.imwrite(img_out_path, cv2.cvtColor(image_resized, cv2.COLOR_RGB2BGR))
    cv2.imwrite(mask_out_path, mask_resized)

def process_all_splits(
    root_images=None,
    root_masks=None,
    out_img_root=None,
    out_mask_root=None,
    size=(256, 512),
    splits=None
):
    """
    Parcourt les splits Cityscapes (train/val/test),
    parcourt chaque ville, et applique resize_and_save()
    sur chaque paire (image, masque), avec barre de progression.
    """
    # Valeurs par défaut basées sur le Drive
    if root_images is None:
        root_images = os.path.join(BASE_DIR, "data", "raw", "leftImg8bit")
    if root_masks is None:
        root_masks = os.path.join(BASE_DIR, "data", "raw", "gtFine")
    if out_img_root is None:
        out_img_root = os.path.join(BASE_DIR, "data", "processed", "images_256x512")
    if out_mask_root is None:
        out_mask_root = os.path.join(BASE_DIR, "data", "processed", "masks_256x512")

    if splits is None:
        splits = ['train', 'val', 'test']

    for split in splits:
        print(f"Traitement du split ... : {split}")

        split_img_dir = os.path.join(root_images, split)
        split_mask_dir = os.path.join(root_masks, split)

        if not os.path.exists(split_img_dir) or not os.path.exists(split_mask_dir):
            print(f"Dossier images introuvable pour {split} ! : {split_img_dir}")
            continue

        out_img_dir = os.path.join(out_img_root, split)
        out_mask_dir = os.path.join(out_mask_root, split)
        os.makedirs(out_img_dir, exist_ok=True)
        os.makedirs(out_mask_dir, exist_ok=True)

        # Lister tous les fichiers à traiter
        tasks = []
        for city in os.listdir(split_img_dir):
            img_city_dir = os.path.join(split_img_dir, city)
            mask_city_dir = os.path.join(split_mask_dir, city)

            if not os.path.isdir(img_city_dir):
                continue

            for filename in os.listdir(img_city_dir):
                if filename.endswith("_leftImg8bit.png"):
                    name_base = filename.replace("_leftImg8bit.png", "")
                    img_path = os.path.join(img_city_dir, filename)
                    mask_path = os.path.join(mask_city_dir, f"{name_base}_gtFine_labelIds.png")
                    tasks.append((img_path, mask_path))

        # Progression
        for img_path, mask_path in tqdm(tasks, desc=f"{split}", ncols=100):
            try:
                resize_and_save(img_path, mask_path, out_img_dir, out_mask_dir, size)
            except Exception as e:
                print(f"Erreur avec {img_path} ! : {e}")
                continue

        print(f"Traitement terminé pour le split :-) : {split} ({len(tasks)} images traitées)")

def parse_example(example_proto):
    """
    Décode un exemple TFRecord en couple (image, masque).
    """
    # Description du format
    feature_description = {
        "image": tf.io.FixedLenFeature([], tf.string),
        "mask": tf.io.FixedLenFeature([], tf.string),
    }

    # Parsing
    example = tf.io.parse_single_example(example_proto, feature_description)

    # Décodage
    image = tf.io.decode_png(example["image"], channels=3)  # (H, W, 3)
    mask = tf.io.decode_png(example["mask"], channels=1)    # (H, W, 1)

    return image, mask

def normalize_image_mask(image, mask):
    """
    Normalise l’image entre 0 et 1. Laisse le masque tel quel.
    """
    image = tf.cast(image, tf.float32) / 255.0  # Normalisation
    return image, mask

def normalize_image_mask_resnet(image, mask):
    """
    Normalisation adaptée à ResNet50 (attendu : preprocess_input).
    """
    image = tf.cast(image, tf.float32)
    image = preprocess_input(image)
    return image, mask     

def augmentation_fn(image, mask):
    """
    Applique des augmentations légères cohérentes image/masque.
    """
    # Flip horizontal aléatoire
    if tf.random.uniform(()) > 0.5:
        image = tf.image.flip_left_right(image)
        mask = tf.image.flip_left_right(mask)

    # Crop aléatoire (puis resize à la taille d'origine)
    crop_size = (int(0.9 * tf.shape(image)[0]), int(0.9 * tf.shape(image)[1]))
    concat = tf.concat([image, tf.cast(mask, tf.float32)], axis=-1)
    concat = tf.image.random_crop(concat, size=(crop_size[0], crop_size[1], tf.shape(concat)[-1]))
    concat = tf.image.resize(concat, size=(tf.shape(image)[0], tf.shape(image)[1]))

    # Séparation à nouveau image / mask
    image = concat[..., :3]
    mask = tf.cast(concat[..., 3:], tf.uint8)

    # Variation de luminosité et contraste
    image = tf.image.random_brightness(image, max_delta=0.1)
    image = tf.image.random_contrast(image, lower=0.9, upper=1.1)

    return image, tf.squeeze(mask)

