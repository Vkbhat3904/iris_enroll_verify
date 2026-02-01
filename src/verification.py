from sklearn.metrics.pairwise import cosine_similarity

THRESHOLD = 0.6

def verify(enroll_emb, test_emb):
    score = cosine_similarity([enroll_emb],[test_emb])[0][0]
    return score > THRESHOLD, score
