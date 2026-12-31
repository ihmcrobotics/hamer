"""The MANO hand model in NumPy.

There is only the model of the right hand. A left hand is the mirror image of a right one: its x coordinates
change their sign before the hand is moved to its position. Lengths are in meters.
"""
import pickle
from dataclasses import dataclass

import numpy as np
import scipy.sparse
from scipy.spatial.transform import Rotation

FINGERS = ("thumb", "index", "middle", "ring", "little")
JOINT_NAMES = ("wrist",) + tuple(f"{finger}_{part}" for finger in FINGERS for part in (1, 2, 3, "tip"))
BONES = [(0 if part == 0 else 4 * finger + part, 4 * finger + part + 1) for finger in range(5) for part in range(4)]
_TIP_VERTICES = (744, 320, 443, 554, 671)  # thumb to little finger
# the place of every joint in JOINT_NAMES among the 16 joints of MANO, followed by the five tips
_ORDER = (0, 13, 14, 15, 16, 1, 2, 3, 17, 4, 5, 6, 18, 10, 11, 12, 19, 7, 8, 9, 20)


@dataclass
class HandPose:
    """The numbers that describe a hand in front of the camera (x right, y down, z forward)."""
    is_right: bool
    rotations: np.ndarray    # 16 x 3 x 3: the whole hand, then the joints in the order of MANO
    shape: np.ndarray        # 10 numbers
    position: np.ndarray     # added to every point, in meters

    def copy(self):
        return HandPose(self.is_right, self.rotations.copy(), self.shape.copy(), self.position.copy())

    def rotation_vectors(self):
        return Rotation.from_matrix(self.rotations).as_rotvec()


class _Unknown:
    """Stands for the classes of chumpy, which is not needed to read the numbers."""

    def __init__(self, *_args, **_kwargs):
        self.values = {}

    def __setstate__(self, state):
        self.values = state


class _Reader(pickle.Unpickler):
    """Opens only what a MANO file consists of, so that a wrong file cannot run anything."""

    def find_class(self, module, name):
        if module.split(".")[0] == "chumpy":
            return _Unknown
        if (module, name) in (("numpy", "dtype"), ("numpy", "ndarray")):
            return getattr(np, name)
        if module.startswith("numpy") and name == "_reconstruct":
            return np.ndarray.__reduce__(np.zeros(1))[0]
        if module.startswith("scipy.sparse") and name == "csc_matrix":
            return scipy.sparse.csc_matrix
        if module in ("__builtin__", "builtins") and name == "set":
            return set
        raise pickle.UnpicklingError(f"This is not a MANO file: it contains {module}.{name}")


def _numbers(value):
    if isinstance(value, _Unknown):
        parts = value.values
        if "idxs" in parts:  # a selection from a larger array
            return _numbers(parts["a"]).ravel()[parts["idxs"]].reshape(parts["preferred_shape"])
        return np.asarray(parts["x"], dtype=float)
    if scipy.sparse.issparse(value):
        value = value.toarray()
    return np.asarray(value, dtype=float)


class HandModel:
    def __init__(self, mano_file):
        """`mano_file` is MANO_RIGHT.pkl from https://mano.is.tue.mpg.de"""
        with open(mano_file, "rb") as file:
            data = _Reader(file, encoding="latin1").load()
        try:
            self._template = _numbers(data["v_template"])
            self._shape_directions = _numbers(data["shapedirs"])
            self._pose_directions = _numbers(data["posedirs"])
            self._joint_weights = _numbers(data["J_regressor"])
            self._skin_weights = _numbers(data["weights"])
            self._parents = [int(parent) for parent in data["kintree_table"][0]]
            self.faces = np.asarray(data["f"], dtype=np.int64)
        except (KeyError, TypeError, IndexError) as error:
            raise ValueError(f"This is not a MANO file: {mano_file}") from error
        if self._template.shape != (778, 3) or self._shape_directions.shape != (778, 3, 10):
            raise ValueError(f"This is not a MANO file: {mano_file}")
        if self._template[_TIP_VERTICES[2], 0] > 0:  # the fingers of the right hand point the other way
            raise ValueError("This is the model of the left hand. MANO_RIGHT.pkl is needed; it is used for both hands.")

    def mesh_faces(self, is_right):
        """The corners of every triangle, counterclockwise when seen from outside."""
        return self.faces if is_right else self.faces[:, ::-1]

    def points(self, hand):
        """(21 joints in the order of JOINT_NAMES, 778 vertices) in the frame of the camera"""
        shaped = self._template + self._shape_directions @ hand.shape
        rest = self._joint_weights @ shaped
        bend = (hand.rotations[1:] - np.eye(3)).ravel()
        vertices = shaped + self._pose_directions @ bend

        turns, places = np.empty((16, 3, 3)), np.empty((16, 3))
        turns[0], places[0] = hand.rotations[0], rest[0]
        for joint in range(1, 16):
            parent = self._parents[joint]
            turns[joint] = turns[parent] @ hand.rotations[joint]
            places[joint] = places[parent] + turns[parent] @ (rest[joint] - rest[parent])
        offsets = places - np.einsum("jab,jb->ja", turns, rest)
        blended = np.einsum("vj,jab->vab", self._skin_weights, turns)
        vertices = np.einsum("vab,vb->va", blended, vertices) + self._skin_weights @ offsets

        joints = np.concatenate([places, vertices[list(_TIP_VERTICES)]])[list(_ORDER)]
        if not hand.is_right:
            joints, vertices = joints * (-1, 1, 1), vertices * (-1, 1, 1)
        return joints + hand.position, vertices + hand.position
