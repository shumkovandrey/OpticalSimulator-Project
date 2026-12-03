import numpy as np

from constants import MIN_DOT_FOR_TANGENT, VECTOR_ZERO_EPSILON


def get_tangents(normal):
    normal = np.asarray(normal, dtype=float)
    normal = normal / np.linalg.norm(normal)
    if abs(normal[0]) < MIN_DOT_FOR_TANGENT:
        arbitrary = np.array([1.0, 0.0, 0.0])
    else:
        arbitrary = np.array([0.0, 1.0, 0.0])
    t1 = np.cross(normal, arbitrary)
    t1 = t1 / np.linalg.norm(t1)
    t2 = np.cross(normal, t1)
    t2 = t2 / np.linalg.norm(t2)
    return t1, t2


def calculate_rotation_matrix(v_to):
    v_to = np.array(v_to, dtype=float)
    norm = np.linalg.norm(v_to)
    if norm < 1e-10:
        return np.eye(3)
    v_to /= norm

    v_from = np.array([1.0, 0.0, 0.0])

    if np.allclose(v_from, v_to):
        return np.eye(3)

    if np.allclose(v_from, -v_to):
        return np.array([[-1, 0, 0], [0, 1, 0], [0, 0, -1]])

    v = np.cross(v_from, v_to)
    c = np.dot(v_from, v_to)

    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])

    return np.eye(3) + K + (K @ K) * (1 / (1 + c))
