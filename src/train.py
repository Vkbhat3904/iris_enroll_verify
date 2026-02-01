import numpy as np
import tensorflow as tf
from tensorflow.keras.optimizers import Adam
from model import build_base_cnn, build_siamese
from data_loader import load_images, generate_pairs
import os

# Load all dataset images (001-005)
all_images = []
all_labels = []
label_offset = 0

for dataset_dir in sorted(os.listdir("datasets")):
    dataset_path = os.path.join("datasets", dataset_dir)
    if not os.path.isdir(dataset_path) or not dataset_dir.isdigit():
        continue
    
    images, labels, label_map = load_images(dataset_path)
    # Offset labels to avoid conflicts between datasets
    adjusted_labels = [l + label_offset for l in labels]
    all_images.extend(images)
    all_labels.extend(adjusted_labels)
    label_offset += max(adjusted_labels) + 1 if adjusted_labels else 0

print(f"Loaded {len(all_images)} images from {len(set(all_labels))} subjects")

pairs, pair_labels = generate_pairs(all_images, all_labels, num_pairs=1000)

# Split 80/20 for train/validation
split = int(0.8 * len(pairs))
train_pairs, train_labels = pairs[:split], pair_labels[:split]
val_pairs, val_labels = pairs[split:], pair_labels[split:]

train_x1 = np.array([p[0] for p in train_pairs])
train_x2 = np.array([p[1] for p in train_pairs])
val_x1 = np.array([p[0] for p in val_pairs])
val_x2 = np.array([p[1] for p in val_pairs])

# Smaller embedding for CPU
base_cnn = build_base_cnn(input_shape=(64,64,3), embedding_dim=64)
siamese = build_siamese(base_cnn)

def contrastive_loss(y_true, y_pred, margin=1):
    y_true = tf.cast(y_true, y_pred.dtype)
    return tf.reduce_mean(y_true * tf.square(y_pred) + (1 - y_true) * tf.square(tf.maximum(margin - y_pred, 0)))

siamese.compile(optimizer=Adam(0.0003), loss=contrastive_loss)
siamese.fit([train_x1, train_x2], train_labels,
            validation_data=([val_x1, val_x2], val_labels),
            batch_size=8,  # CPU-friendly
            epochs=10)     # reduced epochs

# Save embedding model
base_cnn.save("models/iris_embedding_model.h5")
print("Embedding model saved!")
