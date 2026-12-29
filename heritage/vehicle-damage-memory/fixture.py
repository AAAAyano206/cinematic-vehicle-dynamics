"""Small original point fixture spanning the inputs to the Rebar core."""
import numpy as np

from deformation import Body


def example_body() -> Body:
    names = ("door_FL_body", "door_RL_body", "card_FL", "card_RL",
             "body", "wheel_FL", "roof_fin", "mirror_R")
    positions = np.array([
        [-.92, .30, .10], [-.92, -.50, .10],
        [-.78, .30, .10], [-.78, -.50, .10],
        [-.62, -.90, .72], [.62, -.90, .72],
        [-.62, .86, .72], [.62, .86, .72],
        [-.90, 1.35, -.45], [-.90, 1.35, -.76],
        [.00, -.39, .76], [.99, .40, .19],
    ], dtype="f4")
    normals = np.array([
        [-1, 0, 0], [-1, 0, 0], [-1, 0, 0], [-1, 0, 0],
        [0, 0, 1], [0, 0, 1], [0, 0, 1], [0, 0, 1],
        [-1, 0, 0], [-1, 0, 0], [0, 0, 1], [1, 0, 0],
    ], dtype="f4")
    parts = np.array([0, 1, 2, 3, 4, 4, 4, 4, 5, 5, 6, 7], dtype="i4")
    return Body(positions, normals, parts, names, {5: positions[8].copy()})
