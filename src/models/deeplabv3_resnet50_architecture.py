import tensorflow as tf
from tensorflow.keras.layers import (
    Conv2D, DepthwiseConv2D, BatchNormalization,
    ReLU, Concatenate, UpSampling2D, GlobalAveragePooling2D,
    Reshape, Input, Lambda
)
from tensorflow.keras.models import Model
from tensorflow.keras.applications import ResNet50
from tensorflow.keras import backend as K


def ASPP(x, filters):
    """Atrous Spatial Pyramid Pooling module"""

    shape = K.int_shape(x)
    h, w = shape[1], shape[2]

    # 1x1 conv
    y1 = Conv2D(filters, 1, padding='same', use_bias=False)(x)
    y1 = BatchNormalization()(y1)
    y1 = ReLU()(y1)

    # 3x3 conv dilated
    y2 = DepthwiseConv2D(3, dilation_rate=6, padding='same', use_bias=False)(x)
    y2 = Conv2D(filters, 1, padding='same', use_bias=False)(y2)
    y2 = BatchNormalization()(y2)
    y2 = ReLU()(y2)

    y3 = DepthwiseConv2D(3, dilation_rate=12, padding='same', use_bias=False)(x)
    y3 = Conv2D(filters, 1, padding='same', use_bias=False)(y3)
    y3 = BatchNormalization()(y3)
    y3 = ReLU()(y3)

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
    y5 = Lambda(lambda t: tf.image.resize(t, (h, w), method='bilinear'))(y5)

    # Concatenate
    y = Concatenate()([y1, y2, y3, y4, y5])
    y = Conv2D(filters, 1, padding='same', use_bias=False)(y)
    y = BatchNormalization()(y)
    y = ReLU()(y)

    return y


def build_deeplabv3_resnet50(input_shape=(512, 256, 3), num_classes=8):
    base_model = ResNet50(weights='imagenet', include_top=False, input_shape=input_shape)

    # Freeze all
    for layer in base_model.layers:
        layer.trainable = False

    # Unfreeze conv4 block
    for layer in base_model.layers:
        if "conv4_block" in layer.name:
            layer.trainable = True

    # Encoder outputs
    x = base_model.get_layer('conv4_block6_out').output
    low = base_model.get_layer('conv2_block3_out').output

    # ASPP
    x = ASPP(x, 256)

    # Decoder
    x = UpSampling2D(size=(4, 4), interpolation="bilinear")(x)

    low = Conv2D(48, 1, padding='same', use_bias=False)(low)
    low = BatchNormalization()(low)
    low = ReLU()(low)

    x = Concatenate()([x, low])

    x = Conv2D(256, 3, padding='same', use_bias=False)(x)
    x = BatchNormalization()(x)
    x = ReLU()(x)

    x = Conv2D(256, 3, padding='same', use_bias=False)(x)
    x = BatchNormalization()(x)
    x = ReLU()(x)

    x = UpSampling2D(size=(4, 4), interpolation="bilinear")(x)

    outputs = Conv2D(num_classes, 1, padding="same")(x)

    return Model(inputs=base_model.input, outputs=outputs)
