"""
utils.py — shared helpers used across the K-Drama Face Matcher modules.

Centralises small pieces of logic that were previously duplicated in
app.py, collect_data.py, preprocessing.py and feature_extraction.py:
face-cascade creation, image-file detection, byte decoding, uint8
conversion, actor-name formatting and actor-folder iteration.
"""
import os

import cv2
import numpy as np

# ── image file handling ────────────────────────────────────
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


def is_image_file(name):
    """True if *name* looks like a supported image file."""
    return name.lower().endswith(IMAGE_EXTENSIONS)


def decode_image(data, flags=cv2.IMREAD_COLOR):
    """Decode raw image *bytes* into an OpenCV image (or None on failure)."""
    arr = np.frombuffer(data, np.uint8)
    return cv2.imdecode(arr, flags)


def to_uint8(img):
    """Return *img* as a uint8 array, scaling normalised floats to 0-255."""
    if img.dtype != np.uint8:
        img = (img * 255).astype(np.uint8)
    return img


# ── face detection ─────────────────────────────────────────
FACE_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"


def create_face_cascade():
    """Create the shared frontal-face Haar cascade classifier."""
    return cv2.CascadeClassifier(FACE_CASCADE_PATH)


# ── dataset helpers ────────────────────────────────────────
def pretty_name(actor_key):
    """Turn a folder-style key (``Lee_Min_Ho``) into a display name."""
    return actor_key.replace("_", " ")


def iter_actor_dirs(root):
    """Yield ``(actor, actor_path)`` for each actor sub-folder of *root*."""
    if not os.path.isdir(root):
        return
    for actor in sorted(os.listdir(root)):
        apath = os.path.join(root, actor)
        if os.path.isdir(apath):
            yield actor, apath


def iter_actor_images(root):
    """Yield ``(actor, actor_path, filename)`` for every image in *root*."""
    for actor, apath in iter_actor_dirs(root):
        for fname in sorted(os.listdir(apath)):
            if is_image_file(fname):
                yield actor, apath, fname
