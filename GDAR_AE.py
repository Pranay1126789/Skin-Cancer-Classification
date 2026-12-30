import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model



def build_encoder():

    inp = layers.Input(shape=(13, 1))

    x = layers.Conv1D(32, 3, padding="same", activation="relu")(inp)
    x = layers.Conv1D(64, 3, padding="same", activation="relu")(x)

    x = layers.Flatten()(x)
    z = layers.Dense(8, activation="relu")(x)

    return Model(inp, z)



def resnext_block(x, filters=32):

    shortcut = layers.Conv1D(filters, 1)(x)

    x1 = layers.Conv1D(filters, 1, activation="relu")(x)
    x1 = layers.Conv1D(filters, 3, padding="same", activation="relu")(x1)
    x1 = layers.Conv1D(filters, 1)(x1)

    x1 = layers.BatchNormalization()(x1)

    out = layers.Activation("relu")(x1 + shortcut)

    return out



def gated_attention(x, y, hidden_dim=64):

    x_proj = layers.Dense(hidden_dim)(x)
    y_proj = layers.Dense(hidden_dim)(y)

    f = layers.Activation("tanh")(x_proj + y_proj)

    gate = layers.Dense(hidden_dim, activation="sigmoid")(f)

    out = layers.Multiply()([gate, x_proj])

    return out


def dual_attention(x, num_heads=4, key_dim=16):

    attn = layers.MultiHeadAttention(
        num_heads=num_heads,
        key_dim=key_dim
    )(x, x)

    out = layers.LayerNormalization()(x + attn)

    return out



def build_gdar_model():

    inputs = layers.Input(shape=(13,))
    x_conv = layers.Reshape((13, 1))(inputs)
    encoder = build_encoder()
    z = encoder(x_conv)
    r = layers.Reshape((13, 1))(inputs)
    r = resnext_block(r)
    r = layers.Flatten()(r)
    f = gated_attention(z, r)
    f = layers.Reshape((1, 64))(f)
    f = dual_attention(f)
    f = layers.Reshape((64,))(f)
    outputs = layers.Dense(64)(f)
    model = Model(inputs, outputs, name="GDAR_Functional")

    return model



def save_model(model, path="features/gdar_ae_model.keras"):
    model.save(path)



def load_gdar_features(data,
                       path="features/gdar_ae_model.keras",
                       batch_size=1):

    model = tf.keras.models.load_model(
        path,
        compile=False)

    features = model.predict(
        data,
        batch_size=batch_size,
        verbose=1)

    return features