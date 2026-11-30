import numpy as np


def euclidean_distance(a, b):

    return np.linalg.norm(a-b)

def cosine_simularity(a, b):
    dot_product = np.dot(a, b)

    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    similarity = dot_product / (norm_a * norm_b)

    return similarity


if __name__ == "__main__":
    face_1 = np.array([1, 2])
    face_2 = np.array([2, 4])
    print(euclidean_distance(face_1, face_2))
    print(cosine_simularity(face_1, face_2))

