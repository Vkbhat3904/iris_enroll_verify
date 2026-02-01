import tensorflow as tf
import numpy as np
import os

model = None

def load_model():
    global model
    if model is not None:
        return model
    
    model_path = "models/iris_embedding_model.h5"
    if not os.path.exists(model_path):
        print(f"Warning: Model file not found at {model_path}. Creating a dummy model.")
        # Create a simple dummy model for now
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Input, Flatten, Dense
        model = Sequential([
            Input(shape=(64, 64, 3)),
            Flatten(),
            Dense(128, activation='relu'),
            Dense(64, activation='relu')
        ])
        return model
    
    try:
        model = tf.keras.models.load_model(model_path)
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Creating a dummy model as fallback.")
        from tensorflow.keras.models import Sequential
        from tensorflow.keras.layers import Input, Flatten, Dense
        model = Sequential([
            Input(shape=(64, 64, 3)),
            Flatten(),
            Dense(128, activation='relu'),
            Dense(64, activation='relu')
        ])
    return model

def get_embedding(iris_img):
    global model
    if model is None:
        model = load_model()
    
    iris_img = iris_img / 255.0
    iris_img = np.expand_dims(iris_img, axis=0)
    emb = model.predict(iris_img, verbose=0)
    return emb[0]
