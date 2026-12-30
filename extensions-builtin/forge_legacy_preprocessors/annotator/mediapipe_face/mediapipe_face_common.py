import os

import cv2
import mediapipe as mp
import numpy
from mediapipe.tasks.python import BaseOptions, vision

from annotator.annotator_path import models_path

# mediapipe dropped `mp.solutions`, which had the face mesh built in. The task that
# replaced it finds the same 478 points, but reads its model from a file.
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
MODEL_DIR = os.path.join(models_path, "mediapipe")

min_face_size_pixels: int = 64
thickness = 2

# The colours that the control model was trained with, in BGR.
_C = vision.FaceLandmarksConnections
PARTS = (
    (_C.FACE_LANDMARKS_FACE_OVAL, (10, 200, 10)),
    (_C.FACE_LANDMARKS_LEFT_EYE, (180, 200, 10)),
    (_C.FACE_LANDMARKS_LEFT_EYEBROW, (180, 220, 10)),
    (_C.FACE_LANDMARKS_RIGHT_EYE, (10, 200, 180)),
    (_C.FACE_LANDMARKS_RIGHT_EYEBROW, (10, 220, 180)),
    (_C.FACE_LANDMARKS_LIPS, (10, 180, 10)),
)
PUPILS = {468: (10, 200, 250), 473: (250, 200, 10)}


def draw_face(image, landmarks):
    height, width = image.shape[:2]

    def at(i):
        """Where this point is in the picture, or None when it lies outside."""
        x, y = landmarks[i].x, landmarks[i].y
        if 0 <= x <= 1 and 0 <= y <= 1:
            return min(int(x * width), width - 1), min(int(y * height), height - 1)

    for connections, color in PARTS:
        for c in connections:
            start, end = at(c.start), at(c.end)
            if start and end:
                cv2.line(image, start, end, color, thickness)

    for i, color in PUPILS.items():
        if i < len(landmarks) and at(i):
            x, y = at(i)
            image[max(y - 2, 0):y + 2, max(x - 2, 0):x + 2] = color


def large_enough(landmarks, height, width):
    xs, ys = [p.x for p in landmarks], [p.y for p in landmarks]
    return min((max(xs) - min(xs)) * width, (max(ys) - min(ys)) * height) >= min_face_size_pixels


def generate_annotation(
        img_rgb,
        max_faces: int,
        min_confidence: float
):
    """Find up to 'max_faces' in the picture, and draw their outlines on black."""
    from modules.modelloader import load_file_from_url

    # Read here, because mediapipe cannot open every path on Windows.
    with open(load_file_from_url(MODEL_URL, model_dir=MODEL_DIR), "rb") as f:
        model = f.read()

    options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_buffer=model),
        num_faces=max(max_faces, 1),
        min_face_detection_confidence=min_confidence,
    )
    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        found = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=numpy.ascontiguousarray(img_rgb)))

    if not found.face_landmarks:
        print("No faces detected in controlnet image for Mediapipe face annotator.")

    drawn = numpy.zeros_like(img_rgb)
    for landmarks in found.face_landmarks:
        if large_enough(landmarks, *img_rgb.shape[:2]):
            draw_face(drawn, landmarks)

    return drawn[:, :, ::-1].copy()     # BGR to RGB
