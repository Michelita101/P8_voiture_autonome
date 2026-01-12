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

def _bytes_feature(value):
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=[value]))

def serialize_example(image, mask):
    feature = {
        "image": _bytes_feature(image),
        "mask": _bytes_feature(mask)
    }
    example_proto = tf.train.Example(features=tf.train.Features(feature=feature))
    return example_proto.SerializeToString()

def convert_to_tfrecords(img_dir, mask_dir, output_path):
    """
    Convertit un dossier d'images et de masques en un fichier TFRecord.
    """
    image_filenames = sorted([f for f in os.listdir(img_dir) if f.endswith(".png")])
    mask_filenames = sorted([f for f in os.listdir(mask_dir) if f.endswith(".png")])

    assert len(image_filenames) == len(mask_filenames), "Image et masque : tailles différentes !"

    with tf.io.TFRecordWriter(output_path) as writer:
        for img_name, mask_name in tqdm(zip(image_filenames, mask_filenames), total=len(image_filenames), desc=f"TFRecord {os.path.basename(output_path)}"):
            img_path = os.path.join(img_dir, img_name)
            mask_path = os.path.join(mask_dir, mask_name)

            # Lecture image en RGB
            image = cv2.imread(img_path)
            if image is not None:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # Lecture masque (uint8 brut)
            mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
            mask = np.expand_dims(mask, axis=-1) if mask is not None else None

            if image is None or mask is None:
                print(f":-( Fichier manquant ou corrompu : {img_name}")
                continue

            # Conversion en bytes
            image_bytes = tf.io.encode_png(image).numpy()
            mask_bytes = tf.io.encode_png(mask).numpy()

            example = serialize_example(image_bytes, mask_bytes)
            writer.write(example)

    print(f"TFRecord créé :-) : {output_path} ({len(image_filenames)} exemples)")


