import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model




def patch_embedding(x, patch_size=16, embed_dim=128):
    x = layers.Conv2D(embed_dim, patch_size, strides=patch_size)(x)
    x = layers.Reshape((-1, embed_dim))(x)
    return x



class PositionalEmbedding(layers.Layer):
    def __init__(self, num_patches, embed_dim, **kwargs):
        super().__init__(**kwargs)
        self.num_patches = num_patches
        self.embed_dim = embed_dim
        self.pos_embed = layers.Embedding(num_patches, embed_dim)

    def call(self, x):
        positions = tf.range(start=0, limit=self.num_patches, delta=1)
        return x + self.pos_embed(positions)

    def get_config(self):
        config = super().get_config()
        config.update({
            "num_patches": self.num_patches,
            "embed_dim": self.embed_dim
        })
        return config



def axial_attention_block(x, embed_dim, num_heads=4):

    num_tokens = x.shape[1]
    h = w = int(np.sqrt(num_tokens))

    x_2d = layers.Reshape((h, w, embed_dim))(x)

    v = layers.Permute((2, 1, 3))(x_2d)
    v = layers.Reshape((w, h * embed_dim))(v)
    v = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)(v, v)
    v = layers.Reshape((w, h, embed_dim))(v)
    v = layers.Permute((2, 1, 3))(v)

    h_attn = layers.Reshape((h, w * embed_dim))(x_2d)
    h_attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)(h_attn, h_attn)
    h_attn = layers.Reshape((h, w, embed_dim))(h_attn)

    out = layers.Add()([v, h_attn])
    out = layers.Reshape((-1, embed_dim))(out)

    return out



def mlp_block(x, dim):
    y = layers.Dense(dim, activation='gelu')(x)
    y = layers.Dense(x.shape[-1])(y)
    return y




class MemoryTokens(layers.Layer):
    def __init__(self, num_tokens, embed_dim, **kwargs):
        super().__init__(**kwargs)
        self.num_tokens = num_tokens
        self.embed_dim = embed_dim

    def build(self, input_shape):
        self.memory = self.add_weight(
            shape=(1, self.num_tokens, self.embed_dim),
            initializer="random_normal",
            trainable=True
        )

    def call(self, x):
        batch_size = tf.shape(x)[0]
        return tf.tile(self.memory, [batch_size, 1, 1])

    def get_config(self):
        config = super().get_config()
        config.update({
            "num_tokens": self.num_tokens,
            "embed_dim": self.embed_dim
        })
        return config



def dual_attention_block(patch_tokens, memory_tokens, embed_dim, num_heads=4):

    # Self-attention
    x1 = layers.LayerNormalization()(patch_tokens)
    attn1 = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)(x1, x1)
    patch_tokens = layers.Add()([patch_tokens, attn1])

    patch_tokens = layers.Add()([
        patch_tokens,
        mlp_block(layers.LayerNormalization()(patch_tokens), embed_dim * 2)
    ])

    x_mem = layers.LayerNormalization()(memory_tokens)

    attn2 = layers.MultiHeadAttention(num_heads=num_heads, key_dim=embed_dim)(
        query=patch_tokens,
        key=x_mem,
        value=x_mem
    )

    patch_tokens = layers.Add()([patch_tokens, attn2])

    patch_tokens = layers.Add()([
        patch_tokens,
        mlp_block(layers.LayerNormalization()(patch_tokens), embed_dim * 2)
    ])

    return patch_tokens, memory_tokens



def build_AADF_ViT():

    inputs = layers.Input(shape=(128, 128, 3))

    x = layers.Conv2D(128, 1, padding='same')(inputs)

    patch_tokens = patch_embedding(x)

    num_patches = (128 // 16) ** 2 

    patch_tokens = PositionalEmbedding(num_patches, 128)(patch_tokens)

    memory_tokens = MemoryTokens(16, 128)(patch_tokens)

    for _ in range(3):
        patch_tokens = axial_attention_block(patch_tokens, 128)
        patch_tokens, memory_tokens = dual_attention_block(
            patch_tokens, memory_tokens, 128
        )

    x = layers.LayerNormalization()(patch_tokens)
    x = layers.GlobalAveragePooling1D()(x)
    model = Model(inputs, x, name="AADF_ViT")

    return model



def save_model(model, path="features/AADF_ViT.keras"):
    model.save(path)



def load_features(images, model_path="features/AADF_ViT.keras", batch_size=1):
    
    model = tf.keras.models.load_model(
        model_path,
        custom_objects={
            "MemoryTokens": MemoryTokens,
            "PositionalEmbedding": PositionalEmbedding,
            "axial_attention_block": axial_attention_block,
            "mlp_block": mlp_block,
            "dual_attention_block": dual_attention_block
        },
        compile=False
    )
    
    features = model.predict(images, batch_size=batch_size, verbose=1)
    
    return features





















