import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import DenseNet169
from tensorflow.keras.models import load_model


'''==============================================================================================
            Swin Transformer and the Dense Group Shuffle Non-Local Attention (DGSNLA)
==============================================================================================='''

def window_partition(x, window_size):
    B = tf.shape(x)[0]
    N = tf.shape(x)[1]
    C = tf.shape(x)[2]
    x = tf.reshape(x, (B, N // window_size, window_size, C))
    return x

def window_reverse(x, window_size):
    B = tf.shape(x)[0]
    num_windows = tf.shape(x)[1]
    C = tf.shape(x)[3]
    x = tf.reshape(x, (B, num_windows * window_size, C))
    return x


class SwinBlock(layers.Layer):
    def __init__(self, dim, num_heads=4, window_size=8, shift_size=0, **kwargs):
        super().__init__(**kwargs)

        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size

        self.norm1 = layers.LayerNormalization()
        self.attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=dim)

        self.norm2 = layers.LayerNormalization()
        self.mlp = tf.keras.Sequential([
            layers.Dense(dim * 4, activation="gelu"),
            layers.Dense(dim)
        ])

    def call(self, x):
        B = tf.shape(x)[0]
        N = tf.shape(x)[1]
        C = tf.shape(x)[2]

        shortcut = x
        x = self.norm1(x)

        if self.shift_size > 0:
            x = tf.roll(x, shift=-self.shift_size, axis=1)

        x_windows = window_partition(x, self.window_size)
        x_windows = tf.reshape(x_windows, (-1, self.window_size, C))

        attn_windows = self.attn(x_windows, x_windows)

        attn_windows = tf.reshape(attn_windows, (B, -1, self.window_size, C))
        x = window_reverse(attn_windows, self.window_size)

        if self.shift_size > 0:
            x = tf.roll(x, shift=self.shift_size, axis=1)

        x = shortcut + x
        x = x + self.mlp(self.norm2(x))

        return x

    def get_config(self):
        config = super().get_config()
        config.update({
            "dim": self.dim,
            "num_heads": self.num_heads,
            "window_size": self.window_size,
            "shift_size": self.shift_size
        })
        return config


class DGSNLA(layers.Layer):
    def __init__(self, groups=4, **kwargs):
        super().__init__(**kwargs)
        self.groups = groups

    def build(self, input_shape):
        self.channels = input_shape[-1]

        self.theta = layers.Dense(self.channels)
        self.phi   = layers.Dense(self.channels)
        self.g     = layers.Dense(self.channels)
        self.out   = layers.Dense(self.channels)

    def channel_shuffle(self, x):
        B = tf.shape(x)[0]
        N = tf.shape(x)[1]
        C = tf.shape(x)[2]
        g = self.groups

        x = tf.reshape(x, (B, N, g, C // g))
        x = tf.transpose(x, [0, 1, 3, 2])
        x = tf.reshape(x, (B, N, C))
        return x

    def call(self, x):
        theta = self.theta(x)
        phi   = self.phi(x)
        g     = self.g(x)

        attn = tf.matmul(theta, phi, transpose_b=True)
        attn = tf.nn.softmax(attn)

        out = tf.matmul(attn, g)
        out = self.out(out)
        out = self.channel_shuffle(out)

        return x + out

    def get_config(self):
        config = super().get_config()
        config.update({
            "groups": self.groups
        })
        return config


def build_model(input_dim=128, num_classes=20):

    inputs = layers.Input(shape=(input_dim,))

    x = layers.Reshape((input_dim, 1))(inputs)
    x = layers.Dense(64)(x)

    x = SwinBlock(64, num_heads=4, window_size=8, shift_size=0)(x)
    x = SwinBlock(64, num_heads=4, window_size=8, shift_size=4)(x)

    x = DGSNLA(groups=4)(x)

    x = layers.GlobalAveragePooling1D()(x)

    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = Model(inputs, outputs)
    return model


def DGSNLA_train_model(X_train, X_test, y_train, y_test):

    model = build_model()

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"])

    model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=300,
        batch_size=32)
    return model


def DGSNLA_test_model(X_test):

    model = load_model(
        "features/model_DGSNLA.keras",
        custom_objects={
            "SwinBlock": SwinBlock,
            "DGSNLA": DGSNLA })

    predictions = model.predict(X_test)
    predictions = np.argmax(predictions, axis=1)

    return predictions


'''===========================================================================================
                       Enhanced Vision Transformer with Dens169 (EViT-Dens169)
============================================================================================='''

@tf.keras.utils.register_keras_serializable()
class TransformerBlock(layers.Layer):
    def __init__(self, embed_dim, num_heads=4, mlp_dim=128, **kwargs):
        super().__init__(**kwargs)

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.mlp_dim = mlp_dim

        self.norm1 = layers.LayerNormalization()
        self.attn = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=embed_dim
        )

        self.norm2 = layers.LayerNormalization()
        self.mlp = tf.keras.Sequential([
            layers.Dense(mlp_dim, activation="gelu"),
            layers.Dense(embed_dim)
        ])

    def call(self, x):
        attn_out = self.attn(x, x)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x

    def get_config(self):
        config = super().get_config()
        config.update({
            "embed_dim": self.embed_dim,
            "num_heads": self.num_heads,
            "mlp_dim": self.mlp_dim
        })
        return config


def build_evit_dense169(input_dim=128, num_classes=20):

    inputs = layers.Input(shape=(input_dim,))
    x = layers.Reshape((16, 8, 1))(inputs)
    x = layers.Conv2D(3, kernel_size=1, padding="same")(x)
    x = layers.Resizing(64, 64)(x)
    base_model = DenseNet169(
        include_top=False,
        weights=None,
        input_shape=(64, 64, 3))
    x = base_model(x)
    C = x.shape[-1] 
    x = layers.Reshape((-1, C))(x)
    x = TransformerBlock(embed_dim=C, num_heads=4)(x)
    x = TransformerBlock(embed_dim=C, num_heads=4)(x)
    x = layers.GlobalAveragePooling1D()(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = Model(inputs, outputs)
    return model


def EViT_Dens169_train_model(X_train, X_test, y_train, y_test):

    model = build_evit_dense169()

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"])

    model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=300,
        batch_size=32)

    return model


def EViT_Dens169_test_model(X_test):
    model = load_model("features/model_EVit_Dens.keras")
    preds = model.predict(X_test)
    preds = np.argmax(preds, axis=1)
    return preds




'''============================================================================================
                            inception-dilated ResNetV2 Model
============================================================================================='''


def inception_module(x, filters):
    f1, f3, f5, fp = filters

    path1 = layers.Conv2D(f1, 1, padding='same', activation='relu')(x)

    path2 = layers.Conv2D(f3, 1, padding='same', activation='relu')(x)
    path2 = layers.Conv2D(f3, 3, padding='same', activation='relu')(path2)

    path3 = layers.Conv2D(f5, 1, padding='same', activation='relu')(x)
    path3 = layers.Conv2D(f5, 3, dilation_rate=2, padding='same', activation='relu')(path3)

    path4 = layers.MaxPooling2D(3, strides=1, padding='same')(x)
    path4 = layers.Conv2D(fp, 1, padding='same', activation='relu')(path4)

    return layers.Concatenate()([path1, path2, path3, path4])


def dilated_resnet_block(x, filters, dilation_rate=2):
    shortcut = x

    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(filters, 3, padding='same', dilation_rate=dilation_rate)(x)

    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(filters, 3, padding='same')(x)

    # Match channels if needed
    if shortcut.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, 1, padding='same')(shortcut)

    return layers.Add()([x, shortcut])



def build_inception_dilated_resnetv2(input_dim=128, num_classes=20):

    inputs = layers.Input(shape=(input_dim,))

    # 1D → 2D
    x = layers.Reshape((16, 8, 1))(inputs)

    x = layers.Conv2D(32, 3, padding='same', activation='relu')(x)

    x = inception_module(x, [32, 32, 32, 32])
    x = inception_module(x, [64, 64, 64, 64])

    x = dilated_resnet_block(x, 128, dilation_rate=2)
    x = dilated_resnet_block(x, 128, dilation_rate=4)

    x = layers.MaxPooling2D(2)(x)

    x = inception_module(x, [128, 128, 128, 128])

    x = dilated_resnet_block(x, 256, dilation_rate=2)

    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = Model(inputs, outputs)
    return model


def ID_resnet_train_model(X_train, X_test, y_train, y_test):

    model = build_inception_dilated_resnetv2()

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=300,
        batch_size=32
    )
    return model


def ID_resnet_test_model(X_test):

    model = load_model("features/model_ID_ResNet.keras")

    preds = model.predict(X_test)
    preds = np.argmax(preds, axis=1)

    return preds





'''============================================================================================
                  ResNet with long short-term memory (ResNet-LSTM)
==========================================================================================='''

def resnet_block_1d(x, filters, kernel_size=3):

    shortcut = x

    x = layers.Conv1D(filters, kernel_size, padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)

    x = layers.Conv1D(filters, kernel_size, padding='same')(x)
    x = layers.BatchNormalization()(x)

    if shortcut.shape[-1] != filters:
        shortcut = layers.Conv1D(filters, 1, padding='same')(shortcut)
        shortcut = layers.BatchNormalization()(shortcut)

    x = layers.Add()([x, shortcut])
    x = layers.Activation('relu')(x)

    return x



def build_resnet_lstm(input_dim=128, num_classes=20):

    inputs = layers.Input(shape=(input_dim,))
    x = layers.Reshape((input_dim, 1))(inputs)

    x = layers.Conv1D(64, 3, padding='same', activation='relu')(x)

    x = resnet_block_1d(x, 64)
    x = resnet_block_1d(x, 64)

    x = resnet_block_1d(x, 128)
    x = layers.MaxPooling1D(2)(x)

    x = resnet_block_1d(x, 128)

    x = layers.Bidirectional(layers.LSTM(128, return_sequences=False))(x)

    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.4)(x)

    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = Model(inputs, outputs)
    return model



def resnet_lstm_train_model(X_train, X_test, y_train, y_test):

    model = build_resnet_lstm()

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=300,
        batch_size=32)

    return model



def resnet_lstm_test_model(X_test):

    model = load_model("features/model_resnet_lstm.keras")
    preds = model.predict(X_test)
    preds = np.argmax(preds, axis=1)

    return preds




'''============================================================================================
            Distributed Learning enabled Parallel Convolutional Memory Network (DL-PCMNet)
================================================================================================'''

def parallel_conv_block(x, filters):
    b1 = layers.Conv1D(filters, 3, padding='same', activation='relu')(x)
    b2 = layers.Conv1D(filters, 5, padding='same', activation='relu')(x)
    b3 = layers.Conv1D(filters, 7, padding='same', activation='relu')(x)

    x = layers.Concatenate()([b1, b2, b3])
    x = layers.BatchNormalization()(x)

    return x


class MemoryBlock(layers.Layer):
    def __init__(self, units=128, **kwargs):
        super().__init__(**kwargs)
        self.units = units

    def build(self, input_shape):
        self.key   = layers.Dense(self.units)
        self.query = layers.Dense(self.units)
        self.value = layers.Dense(self.units)

    def call(self, x):
        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        attn = tf.matmul(Q, K, transpose_b=True)
        attn = tf.nn.softmax(attn)

        out = tf.matmul(attn, V)

        return x + out


    def get_config(self):
        config = super().get_config()
        config.update({"units": self.units})
        return config



def build_dl_pcmnet(input_dim=128, num_classes=20):

    inputs = layers.Input(shape=(input_dim,))
    x = layers.Reshape((input_dim, 1))(inputs)

    x = parallel_conv_block(x, 32)
    x = parallel_conv_block(x, 64)

    x = layers.Conv1D(128, 1, activation='relu')(x)

    x = MemoryBlock(128)(x)
    x = MemoryBlock(128)(x)

    x = layers.GlobalAveragePooling1D()(x)

    x = layers.Dense(128, activation='relu')(x)
    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(num_classes, activation='softmax')(x)

    model = Model(inputs, outputs)
    return model



def dl_pcmnet_train_model(X_train, X_test, y_train, y_test):

    strategy = tf.distribute.MirroredStrategy()

    with strategy.scope():
        model = build_dl_pcmnet()

        model.compile(
            optimizer=tf.keras.optimizers.Adam(1e-3),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )

    model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=1,
        batch_size=32)

    return model



def dl_pcmnet_test_model(X_test, model_path="features/model_dl_pcmnet.keras"):
    model = load_model(
        "features/model_dl_pcmnet.keras",
        custom_objects={"MemoryBlock": MemoryBlock})
    preds = model.predict(X_test)
    return preds


