import tensorflow as tf
from tensorflow.keras import layers, models, Input

def build_base_cnn(input_shape=(64,64,3), embedding_dim=64):  # 64 instead of 128
    inp = tf.keras.Input(shape=input_shape)
    x = tf.keras.layers.Conv2D(16,(3,3),activation='relu',padding='same')(inp)
    x = tf.keras.layers.MaxPooling2D(2,2)(x)
    x = tf.keras.layers.Conv2D(32,(3,3),activation='relu',padding='same')(x)
    x = tf.keras.layers.MaxPooling2D(2,2)(x)
    x = tf.keras.layers.Conv2D(64,(3,3),activation='relu',padding='same')(x)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(embedding_dim)(x)
    x = tf.keras.layers.Lambda(lambda t: tf.math.l2_normalize(t, axis=1))(x)
    return tf.keras.models.Model(inp,x)


def build_siamese(base_model):
    inp1 = Input(shape=(64,64,3))
    inp2 = Input(shape=(64,64,3))
    emb1 = base_model(inp1)
    emb2 = base_model(inp2)
    distance = layers.Lambda(lambda x: tf.reduce_sum(tf.square(x[0]-x[1]),axis=1,keepdims=True))([emb1,emb2])
    return models.Model([inp1,inp2], distance)
