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
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import (
    Input, Conv2D, ReLU, UpSampling2D, Concatenate, BatchNormalization, DepthwiseConv2D
)
from tensorflow.keras.models import Model
from utils.losses import combined_loss
from utils.metrics import dice_coefficient, MeanIoUWithIgnore, pixel_accuracy
from utils.constants import NUM_CLASSES, IGNORE_LABEL

def conv_block(x, filters):
    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    return x

def encoder_block(x, filters):
    f = conv_block(x, filters)
    p = layers.MaxPooling2D((2, 2))(f)
    return f, p

def decoder_block(x, skip, filters):
    x = layers.UpSampling2D((2, 2))(x)
    x = layers.Concatenate()([x, skip])
    x = conv_block(x, filters)
    return x

def build_unet_model(input_shape=(256, 512, 3), num_classes=8):
    inputs = tf.keras.layers.Input(shape=input_shape)

    # Bloc d'encodage
    x = tf.keras.layers.Conv2D(32, 3, activation="relu", padding="same")(inputs)
    x = tf.keras.layers.MaxPooling2D()(x)

    x = tf.keras.layers.Conv2D(64, 3, activation="relu", padding="same")(x)
    x = tf.keras.layers.MaxPooling2D()(x)

    # Bottleneck
    x = tf.keras.layers.Conv2D(128, 3, activation="relu", padding="same")(x)

    # Bloc de décodage
    x = tf.keras.layers.UpSampling2D()(x)
    x = tf.keras.layers.Conv2D(64, 3, activation="relu", padding="same")(x)

    x = tf.keras.layers.UpSampling2D()(x)
    x = tf.keras.layers.Conv2D(32, 3, activation="relu", padding="same")(x)

    outputs = tf.keras.layers.Conv2D(num_classes, 1, activation=None, padding="same")(x)

    return tf.keras.models.Model(inputs, outputs)


def build_unet_resnet50(input_shape=(256, 512, 3), num_classes=8):
    """
    U-Net avec encodeur ResNet50 pré-entraîné sur ImageNet.
    """
    # ----- ENCODEUR -----
    base_model = ResNet50(weights="imagenet", include_top=False, input_shape=input_shape)
    base_model.trainable = False  # gèle les poids du backbone pour cette étape

    # Récupération des couches utiles pour le skip-connection
    skips = [
        base_model.get_layer("conv1_relu").output,   # 128x256
        base_model.get_layer("conv2_block3_out").output,  # 64x128
        base_model.get_layer("conv3_block4_out").output,  # 32x64
        base_model.get_layer("conv4_block6_out").output,  # 16x32
    ]
    encoder_output = base_model.get_layer("conv5_block3_out").output  # 8x16

    # ----- DÉCODEUR -----
    x = encoder_output
    for skip in reversed(skips):
        x = UpSampling2D((2, 2))(x)
        x = Concatenate()([x, skip])
        x = Conv2D(128, 3, activation="relu", padding="same")(x)
        x = Conv2D(128, 3, activation="relu", padding="same")(x)

    # Dernières couches
    x = UpSampling2D((2, 2))(x)  # Retour à la taille initiale
    x = Conv2D(64, 3, activation="relu", padding="same")(x)
    x = Conv2D(32, 3, activation="relu", padding="same")(x)

    # Sortie finale : logits (sans activation)
    outputs = Conv2D(num_classes, 1, activation=None, padding="same")(x)

    return Model(inputs=base_model.input, outputs=outputs)

def ASPP(x, filters):
    """Atrous Spatial Pyramid Pooling module"""

    # On récupère la taille statique du tenseur (H, W)
    shape = K.int_shape(x)
    h, w = shape[1], shape[2]

    # 1x1 conv
    y1 = Conv2D(filters, 1, padding='same', use_bias=False)(x)
    y1 = BatchNormalization()(y1)
    y1 = ReLU()(y1)

    # 3x3 conv rate=6
    y2 = DepthwiseConv2D(3, dilation_rate=6, padding='same', use_bias=False)(x)
    y2 = Conv2D(filters, 1, padding='same', use_bias=False)(y2)
    y2 = BatchNormalization()(y2)
    y2 = ReLU()(y2)

    # 3x3 conv rate=12
    y3 = DepthwiseConv2D(3, dilation_rate=12, padding='same', use_bias=False)(x)
    y3 = Conv2D(filters, 1, padding='same', use_bias=False)(y3)
    y3 = BatchNormalization()(y3)
    y3 = ReLU()(y3)

    # 3x3 conv rate=18
    y4 = DepthwiseConv2D(3, dilation_rate=18, padding='same', use_bias=False)(x)
    y4 = Conv2D(filters, 1, padding='same', use_bias=False)(y4)
    y4 = BatchNormalization()(y4)
    y4 = ReLU()(y4)

    # Image pooling
    y5 = tf.keras.layers.GlobalAveragePooling2D()(x)
    y5 = tf.keras.layers.Reshape((1, 1, -1))(y5)
    y5 = Conv2D(filters, 1, padding='same', use_bias=False)(y5)
    y5 = BatchNormalization()(y5)
    y5 = ReLU()(y5)

    # On encapsule le resize dans Lambda
    @register_keras_serializable()
    def resize_to_16x32(t):
        return tf.image.resize(t, (16, 32), method='bilinear')

    y5 = Lambda(resize_to_16x32)(y5)

    # Fusion ASPP
    y = Concatenate()([y1, y2, y3, y4, y5])
    y = Conv2D(filters, 1, padding='same', use_bias=False)(y)
    y = BatchNormalization()(y)
    y = ReLU()(y)

    return y


def build_deeplabv3(input_shape=(256, 512, 3), num_classes=8):
    """
    DeepLabV3+ avec backbone ResNet50 pré-entraîné.
    """
    base_model = ResNet50(weights='imagenet', include_top=False, input_shape=input_shape)

    # Geler tous les layers
    for layer in base_model.layers:
        layer.trainable = False

    # Dégeler uniquement les blocs du conv4
    for layer in base_model.layers:
      if "conv4_block" in layer.name:
        layer.trainable = True

    # Encoder outputs
    x = base_model.get_layer('conv4_block6_out').output  # [None, 16, 32, 1024]
    low_level_feat = base_model.get_layer('conv2_block3_out').output  # [None, 128, 256, 256]

    # ASPP module
    x = ASPP(x, 256) # [None, 16, 32, 256]

    # Upsampling
    x = UpSampling2D(size=(4, 4), interpolation='bilinear')(x)

    # Low-level processing
    low_level_feat = Conv2D(48, 1, padding='same', use_bias=False)(low_level_feat)
    low_level_feat = BatchNormalization()(low_level_feat)
    low_level_feat = ReLU()(low_level_feat)

    # Fusion
    x = Concatenate()([x, low_level_feat])
    x = Conv2D(256, 3, padding='same', use_bias=False)(x)
    x = BatchNormalization()(x)
    x = ReLU()(x)
    x = Conv2D(256, 3, padding='same', use_bias=False)(x)
    x = BatchNormalization()(x)
    x = ReLU()(x)

    # Upsampling final
    x = UpSampling2D(size=(4, 4), interpolation='bilinear')(x)

    # Final logits
    outputs = Conv2D(num_classes, 1, padding='same', activation=None)(x)

    return Model(inputs=base_model.input, outputs=outputs)
