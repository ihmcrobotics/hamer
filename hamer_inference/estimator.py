"""Finds the pose of hands in an image, given a box around each hand."""
from dataclasses import replace

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .mano import HandPose
from .networks import Hamer

CROP = 256                # pixels
ROOM = 2.0                # the crop is this much larger than the box around the hand
FAR_CAMERA = 5000.0       # focal length in pixels of the crop, of the camera that the network assumes
_MEAN = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
_SPREAD = torch.tensor([0.229, 0.224, 0.225])[:, None, None]


def crop_square(box):
    """(center x, center y, side) of the part of the image that the network looks at"""
    left, top, right, bottom = (float(value) for value in box)
    width, height = right - left, bottom - top
    return (left + right) / 2, (top + bottom) / 2, ROOM * max(height, width * 4 / 3, 1.0)


def cut_out(image, square, mirrored):
    """The square as `CROP` x `CROP` pixels, mirrored for a left hand."""
    x, y, side = square
    scale = CROP / side
    if scale < 1 / 2.2:  # smooth it first, as many pixels become one
        sigma = (1 / scale / 2 - 1) / 2
        reach = int(np.ceil(side / 2 + 4 * sigma)) + 2
        left, top = max(int(x) - reach, 0), max(int(y) - reach, 0)
        image = image[top:max(int(y) + reach, 0), left:max(int(x) + reach, 0)]
        x, y = x - left, y - top
        if image.size:
            size = 2 * int(4 * sigma + 0.5) + 1
            image = cv2.GaussianBlur(image.astype(np.float32), (size, size), sigma, borderType=cv2.BORDER_REPLICATE)
    if not image.size:
        return np.zeros((CROP, CROP, 3), dtype=np.float32)
    matrix = np.array([[scale, 0, CROP / 2 - scale * x], [0, scale, CROP / 2 - scale * y]])
    if mirrored:
        matrix[0] = [-scale, 0, CROP / 2 + scale * x]
    return cv2.warpAffine(image, matrix, (CROP, CROP), flags=cv2.INTER_LINEAR)


def _to_matrices(numbers):
    """Two directions (6 numbers) -> rotation matrix"""
    first, second = numbers.reshape(-1, 2, 3).unbind(1)
    first = F.normalize(first, dim=-1)
    second = F.normalize(second - (first * second).sum(-1, keepdim=True) * first, dim=-1)
    return torch.stack([first, second, torch.linalg.cross(first, second)], dim=-1)


def _turn_towards(x, y, camera):
    """The rotation from straight ahead to the direction in which the camera sees a pixel"""
    ray = np.array([(x - camera[0, 2]) / camera[0, 0], (y - camera[1, 2]) / camera[1, 1], 1.0])
    ray /= np.linalg.norm(ray)
    axis = np.cross([0.0, 0.0, 1.0], ray)
    length = np.linalg.norm(axis)
    return cv2.Rodrigues(axis / max(length, 1e-12) * np.arctan2(length, ray[2]))[0]


def _put_in_view(hand, seen, square, camera, model):
    """
    The network looks at every hand straight on and from far away. Turn the hand to where it really is in the
    view, and find the position at which its joints appear in the same pixels with the real camera.
    `seen` is the camera of the crop: the size of the hand and its place.
    """
    x, y, side = square
    size, dx, dy = max(seen[0], 1e-3), seen[1] if hand.is_right else -seen[1], seen[2]
    joints = model.points(hand)[0]  # still at the origin
    depth = joints[:, 2] + 2 * FAR_CAMERA / (CROP * size)
    pixels = (x, y) + FAR_CAMERA * (joints[:, :2] + (dx, dy)) / depth[:, None] * side / CROP

    turn = _turn_towards(x, y, camera)
    if not hand.is_right:
        turn = turn * np.outer((-1, 1, 1), (-1, 1, 1))  # the same turn for the mirror image
    rotations = hand.rotations.copy()
    rotations[0] = turn @ rotations[0]
    hand = replace(hand, rotations=rotations)
    joints = model.points(hand)[0]
    rays = (pixels - camera[[0, 1], 2]) / camera[[0, 1], [0, 1]]
    ones, zeros = np.ones(len(joints)), np.zeros(len(joints))
    sums = np.concatenate([np.stack([ones, zeros, -rays[:, 0]], axis=1), np.stack([zeros, ones, -rays[:, 1]], axis=1)])
    wanted = (rays * joints[:, 2:] - joints[:, :2]).T.ravel()
    return replace(hand, position=np.linalg.lstsq(sums, wanted, rcond=None)[0])


class HandEstimator:
    def __init__(self, weights, device=None):
        """`weights` is the file that `python -m hamer_inference.download` makes, or hamer.ckpt."""
        self._device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._type = torch.float16 if self._device.type == "cuda" else torch.float32
        from .download import read_weights
        with torch.device("meta"):
            network = Hamer()
        network.load_state_dict(read_weights(weights), strict=True, assign=True)
        self._network = network.to(self._device, self._type).eval().requires_grad_(False)

    def to(self, device):
        """Move it, for example to make room on the GPU. On the CPU it only waits."""
        self._network.to(device)

    @torch.inference_mode()
    def estimate(self, image, boxes, is_right, camera, model):
        """
        image: height x width x 3, RGB, 8 bits
        boxes: (left, top, right, bottom) around each hand, in pixels
        is_right: whether each hand is a right one
        camera: 3 x 3 matrix
        model: a HandModel
        Returns a HandPose for each box. The distance follows from the size of the hand, so it is a guess.
        """
        if not len(boxes):
            return []
        self._network.to(self._device)
        squares = [crop_square(box) for box in boxes]
        crops = np.stack([cut_out(image, square, not right) for square, right in zip(squares, is_right)])
        crops = torch.from_numpy(crops).permute(0, 3, 1, 2).float() / 255
        crops = ((crops - _MEAN) / _SPREAD).to(self._device, self._type)
        turns, shapes, cameras = (part.float() for part in self._network(crops))
        turns = _to_matrices(turns).reshape(len(boxes), 16, 3, 3).cpu().numpy().astype(float)
        shapes, cameras = shapes.cpu().numpy().astype(float), cameras.cpu().numpy().astype(float)

        return [_put_in_view(HandPose(bool(right), turn, shape, np.zeros(3)), seen, square, np.asarray(camera), model)
                for right, turn, shape, seen, square in zip(is_right, turns, shapes, cameras, squares)]
