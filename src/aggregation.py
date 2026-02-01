import numpy as np

def aggregate_embeddings(embeddings, qualities=None):
    return np.mean(embeddings, axis=0)

