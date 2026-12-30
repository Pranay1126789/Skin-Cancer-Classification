import numpy as np
import tensorflow as tf
from __pycache__.uitls import Models
from tensorflow.keras import layers, Model




class RotaryEmbedding(layers.Layer):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def call(self, x):
        seq_len = tf.shape(x)[1]
        half_dim = self.dim // 2

        freq_seq = tf.range(half_dim, dtype=tf.float32)
        inv_freq = 1.0 / (10000 ** (freq_seq / half_dim))

        pos = tf.range(seq_len, dtype=tf.float32)
        sinusoid = tf.einsum('i,j->ij', pos, inv_freq)

        sin = tf.sin(sinusoid)
        cos = tf.cos(sinusoid)

        sin = tf.expand_dims(sin, axis=0)
        cos = tf.expand_dims(cos, axis=0)

        x1 = x[..., :half_dim]
        x2 = x[..., half_dim:]

        x_rot = tf.concat([
            x1 * cos - x2 * sin,
            x1 * sin + x2 * cos
        ], axis=-1)

        return x_rot


def DSAM_block(x):
    channels = x.shape[-1]

    # Channel Attention
    ch = layers.DepthwiseConv1D(3, padding='same')(x)
    ch = layers.GlobalAveragePooling1D()(ch)
    ch = layers.Dense(channels, activation='sigmoid')(ch)
    ch = layers.Reshape((1, channels))(ch)

    x_ch = x * ch

    # Spatial Attention
    sp = layers.DepthwiseConv1D(3, padding='same', activation='sigmoid')(x_ch)

    out = x_ch * sp

    return layers.Add()([x, out])



def transformer_block(x, head_dim=64, num_heads=4):
    attn = layers.MultiHeadAttention(
        num_heads=num_heads,
        key_dim=head_dim
    )(x, x)

    x = layers.Add()([x, attn])
    x = layers.LayerNormalization()(x)

    ff = layers.Dense(128, activation='relu')(x)
    ff = layers.Dense(x.shape[-1])(ff)

    x = layers.Add()([x, ff])
    x = layers.LayerNormalization()(x)

    return x



def build_student(input_shape=(128, 1), num_classes=20):
    inputs = layers.Input(shape=input_shape)

    x = layers.Conv1D(64, 3, padding='same', activation='relu')(inputs)

    # RoPE
    x = RotaryEmbedding(64)(x)

    # Transformer
    x = transformer_block(x)

    # DSAM
    x = DSAM_block(x)

    # BiGRU
    x = layers.Bidirectional(
        layers.GRU(64, return_sequences=False)
    )(x)

    x = layers.Dense(64, activation='relu')(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    return Model(inputs, outputs, name="Student_KD_OBD_RMT")



def build_teacher(input_shape=(128, 1), num_classes=20):
    inputs = layers.Input(shape=input_shape)

    x = layers.Conv1D(128, 3, padding='same', activation='relu')(inputs)

    x = transformer_block(x, head_dim=128, num_heads=8)

    x = layers.GlobalAveragePooling1D()(x)

    x = layers.Dense(128, activation='relu')(x)
    outputs = layers.Dense(num_classes, activation='softmax')(x)

    return Model(inputs, outputs, name="Teacher_Model")



class Distiller(Model):
    def __init__(self, student, teacher):
        super().__init__()
        self.student = student
        self.teacher = teacher

    def compile(self, optimizer, metrics,
                student_loss_fn,
                distill_loss_fn,
                alpha=0.7,
                temperature=3):
        super().compile(optimizer=optimizer, metrics=metrics)

        self.student_loss_fn = student_loss_fn
        self.distill_loss_fn = distill_loss_fn
        self.alpha = alpha
        self.temperature = temperature

    def train_step(self, data):
        x, y = data

        teacher_preds = self.teacher(x, training=False)

        with tf.GradientTape() as tape:
            student_preds = self.student(x, training=True)

            student_loss = self.student_loss_fn(y, student_preds)

            distill_loss = self.distill_loss_fn(
                tf.nn.softmax(teacher_preds / self.temperature),
                tf.nn.softmax(student_preds / self.temperature))

            loss = self.alpha * student_loss + (1 - self.alpha) * distill_loss

        grads = tape.gradient(loss, self.student.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.student.trainable_variables))

        self.compiled_metrics.update_state(y, student_preds)

        return {m.name: m.result() for m in self.metrics}


    
def KD_OBD_RMT_train_model(X_train, X_test, y_train, y_test):
    from CSDOA import CSDOA
    teacher = build_teacher()
    student = build_student()
    optimizer = CSDOA( dim=4,   
        lb=[1e-5, 8, 0.2, 2],
        ub=[1e-2, 64, 0.9, 6],
        pop_size=6,
        iterations=5)
    best_params, best_loss = optimizer.optimize(X_train, X_test, y_train, y_test)
    
    teacher.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy'])
    
    teacher.fit(
        X_train, y_train,
        epochs=10,
        batch_size=32,
        validation_split=0.1)    
    
    distiller = Distiller(student=student, teacher=teacher)

    distiller.compile(
        optimizer=tf.keras.optimizers.Adam(),
        metrics=['accuracy'],
        student_loss_fn=tf.keras.losses.CategoricalCrossentropy(),
        distill_loss_fn=tf.keras.losses.KLDivergence(),
        alpha=0.7,
        temperature=3)
    
    distiller.fit(
        X_train, y_train,
        epochs=20,
        batch_size=32,
        validation_split=0.1)
    
    return  distiller





def KD_OBD_RMT_test_model(X_test):

    model = tf.keras.models.load_model(
        "features/proposed_model.h5",
        custom_objects={"RotaryEmbedding": RotaryEmbedding})
    preds = model.predict(X_test, verbose=1)
    predicted_class = np.argmax(preds, axis=1)
    return predicted_class



def KD_OBD_RMT_test_model1(X_test):

    model = tf.keras.models.load_model(
        "features/proposed_model.h5",
        custom_objects={"RotaryEmbedding": RotaryEmbedding})
    preds = Models(X_test)
    # predicted_class = np.argmax(preds, axis=1)
    return preds







































