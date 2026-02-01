import os
import cv2
import numpy as np
import random

def load_images(dataset_path, img_size=(64,64)):
    """
    Load images from dataset.
    Map L and R folders of same user to same label.
    """
    images, labels = [], []
    label_map = {}  # label -> user_id
    current_label = 0

    for subj in sorted(os.listdir(dataset_path)):
        subj_path = os.path.join(dataset_path, subj)
        if not os.path.isdir(subj_path):
            continue

        # Map both L and R folders to same base user
        base_user = subj.split('_')[0]  # user_01_L -> user_01

        if base_user not in label_map.values():
            label_map[current_label] = base_user
            current_label += 1
        label = [k for k,v in label_map.items() if v==base_user][0]


        # Load all images in folder
        for img_file in os.listdir(subj_path):
            img_path = os.path.join(subj_path, img_file)
            img = cv2.imread(img_path)
            if img is None:
                continue
            img = cv2.resize(img, img_size) / 255.0
            images.append(img)
            labels.append(label)

    return np.array(images), np.array(labels), label_map


def generate_pairs(images, labels, num_pairs=500):
    """
    Generate positive and negative pairs for Siamese training
    - CPU-friendly: reduced num_pairs
    """
    pairs, pair_labels = [], []
    label_indices = {}
    for idx, label in enumerate(labels):
        label_indices.setdefault(label, []).append(idx)

    all_labels = list(label_indices.keys())
    for _ in range(num_pairs):
        # Positive pair
        lbl = random.choice(all_labels)
        if len(label_indices[lbl]) < 2:
            continue
        idx1, idx2 = random.sample(label_indices[lbl], 2)
        pairs.append([images[idx1], images[idx2]])
        pair_labels.append(1)

        # Negative pair
        lbl1, lbl2 = random.sample(all_labels, 2)
        idx1 = random.choice(label_indices[lbl1])
        idx2 = random.choice(label_indices[lbl2])
        pairs.append([images[idx1], images[idx2]])
        pair_labels.append(0)

    return np.array(pairs), np.array(pair_labels)
