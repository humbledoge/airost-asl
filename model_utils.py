import numpy as np
from torch import nn


LETTERS = ["A", "B", "C", "L", "Y"]


THUMB_DISTANCE_INPUT_SIZE = 79


def prepare_coordinates(
    coordinates, image_aspect_ratio=1.0, *, include_thumb_distances=False
):
    """Normalize hand landmarks and optionally add thumb-to-finger distances."""
    points = np.asarray(coordinates, dtype=np.float32).reshape(21, 3).copy()
    points[:, 1] *= image_aspect_ratio
    points -= points[0].copy()

    scale = np.linalg.norm(points, axis=1).max()
    if not np.isfinite(points).all() or scale < 1e-6:
        raise ValueError("Invalid or collapsed hand coordinates.")

    normalized = points / scale
    features = normalized.reshape(63)

    if include_thumb_distances:
        thumb_tip = normalized[4]
        finger_joints = normalized[5:21]
        distances = np.linalg.norm(finger_joints - thumb_tip, axis=1)
        return np.concatenate((features, distances))

    return features


def build_model(number_of_letters, *, input_size=63):
    """Build the letter classifier."""
    return nn.Sequential(
        nn.Linear(input_size, 128),
        nn.ReLU(),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, number_of_letters),
    )