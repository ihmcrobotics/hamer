"""Hand poses with HaMeR, in plain PyTorch and NumPy.

`HandModel` turns the numbers of a hand into joints and a mesh, and needs only the MANO file.
`HandEstimator` finds those numbers in an image, and needs the weights and PyTorch.
"""
from .mano import BONES, JOINT_NAMES, HandModel, HandPose

__all__ = ["BONES", "JOINT_NAMES", "HandModel", "HandPose", "HandEstimator"]


def __getattr__(name):
    if name == "HandEstimator":  # PyTorch is loaded only when it is needed
        from .estimator import HandEstimator
        return HandEstimator
    raise AttributeError(name)
