import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model


# ==========================================
# SOFT ATTENTION LAYER
# ==========================================
class SoftAttention(layers.Layer):

    def __init__(self, units, **kwargs):
        super(SoftAttention, self).__init__(**kwargs)

        self.units = units

        self.W = layers.Dense(units)
        self.V = layers.Dense(1)

    def call(self, features):

        # Attention score
        score = tf.nn.tanh(self.W(features))

        score = self.V(score)

        # Attention weights
        attention_weights = tf.nn.softmax(score, axis=1)

        # Weighted features
        context = attention_weights * features

        context = tf.reduce_sum(context, axis=1)

        return context

    def get_config(self):

        config = super().get_config()

        config.update({
            "units": self.units
        })

        return config


# ==========================================
# BUILD FEATURE EXTRACTOR MODEL
# ==========================================
def build_feature_extractor():

    # -----------------------------
    # INPUTS
    # -----------------------------
    image_input = layers.Input(
        shape=(128,),
        name="image_features"
    )

    meta_input = layers.Input(
        shape=(64,),
        name="metadata_features"
    )

    # -----------------------------
    # PROJECTION
    # -----------------------------
    img_proj = layers.Dense(
        128,
        activation="relu"
    )(image_input)

    meta_proj = layers.Dense(
        128,
        activation="relu"
    )(meta_input)

    # -----------------------------
    # CONVERT TO SEQUENCE
    # -----------------------------
    img_seq = layers.Reshape((1, 128))(img_proj)

    meta_seq = layers.Reshape((1, 128))(meta_proj)

    # -----------------------------
    # CONCATENATE
    # -----------------------------
    combined = layers.Concatenate(axis=1)(
        [img_seq, meta_seq]
    )

    # -----------------------------
    # SOFT ATTENTION
    # -----------------------------
    context = SoftAttention(64)(combined)

    # -----------------------------
    # FINAL FUSED FEATURE
    # -----------------------------
    fused_feature = layers.Dense(
        128,
        activation="relu",
        name="fused_feature"
    )(context)

    # -----------------------------
    # MODEL
    # -----------------------------
    model = Model(
        inputs=[image_input, meta_input],
        outputs=fused_feature,
        name="Fusion_Feature_Extractor"
    )

    return model


# ==========================================
# SAVE MODEL
# ==========================================
def save_feature_extractor(
        model,
        path="features/fusion_feature_extractor_model.h5"):

    model.save(path)

    print("Model saved successfully")


# ==========================================
# LOAD MODEL
# ==========================================
def load_feature_extractor(
        path="features/fusion_feature_extractor_model.h5"):

    model = tf.keras.models.load_model(
        path,
        custom_objects={
            "SoftAttention": SoftAttention
        },
        compile=False
    )

    print("Model loaded successfully")

    return model


# ==========================================
# EXTRACT FEATURES
# ==========================================
def extract_fused_features(
        image_features,
        metadata_features,
        path="features/fusion_feature_extractor_model.h5",
        batch_size=1):

    # Convert to float32
    image_features = image_features.astype(np.float32)

    metadata_features = metadata_features.astype(np.float32)

    # Load model
    model = load_feature_extractor(path)

    # Predict
    fused_features = model.predict(
        [image_features, metadata_features],
        batch_size=batch_size,
        verbose=1
    )

    return fused_features

