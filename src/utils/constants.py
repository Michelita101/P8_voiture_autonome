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

# Classe à ignorer dans les métriques
IGNORE_LABEL = 255

# Nombre de classes effectives (hors classe "ignore")
NUM_CLASSES = 8
