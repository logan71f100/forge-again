"""InsightFace, which finds the faces for FaceID and InstantID. Its model packs come
from the project's own releases; the person at the page is asked before the download."""

import os
import shutil
import tempfile
import zipfile

import numpy as np

from modules.util import load_file_from_url
from modules_forge.shared import models_path

ROOT = os.path.join(models_path, "insightface")
RELEASE = "https://github.com/deepinsight/insightface/releases/download/model-zoo/"
PACKS = {       # name -> sha256 of the zip. The adapters were trained on these two, a newer pack does not fit them
    "buffalo_l": "80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f",
    "antelopev2": "8e182f14fc6e80b3bfa375b33eb6cff7ee05d8ef7633e738d1c89021dcf0c5c5",
}


def install_pack(name):
    """The pack's .onnx files in models/insightface/models/<name>, all of them or none."""
    models = os.path.join(ROOT, "models")
    folder = os.path.join(models, name)
    if os.path.isdir(folder) and any(f.endswith(".onnx") for f in os.listdir(folder)):
        return folder

    archive = load_file_from_url(f"{RELEASE}{name}.zip", model_dir=models, hash_prefix=PACKS[name],
                                 why="This needs the models that find and compare faces:")
    unpacked = tempfile.mkdtemp(prefix=name + "_", dir=models)
    try:
        with zipfile.ZipFile(archive) as z:
            for member in z.namelist():
                if member.endswith(".onnx"):        # one of the zips has a folder in it, the other does not
                    with z.open(member) as source, open(os.path.join(unpacked, os.path.basename(member)), "wb") as target:
                        shutil.copyfileobj(source, target)
        if os.path.isdir(folder):
            os.rmdir(folder)            # an empty one, left by an earlier attempt
        os.replace(unpacked, folder)
    finally:
        shutil.rmtree(unpacked, ignore_errors=True)
    os.remove(archive)
    return folder


def face_analysis(name="buffalo_l"):
    try:
        from insightface.app import FaceAnalysis
    except ImportError as e:
        raise RuntimeError(f"face models need the Python package 'insightface', which is not installed ({e}).") from e

    install_pack(name)
    model = FaceAnalysis(name=name, root=ROOT, providers=["CPUExecutionProvider"])      # the onnxruntime Forge installs has no other
    model.prepare(ctx_id=0, det_size=(640, 640))
    return model


def find_faces(model, image):
    """The faces in a BGR picture, the biggest first. Raises when there is none."""
    image = np.ascontiguousarray(image)     # OpenCV takes no reversed view
    height, width = image.shape[:2]
    for border in (0, 0.25, 0.5):       # a face that fills the picture is only seen with space around it
        pad = int(max(height, width) * border)
        faces = model.get(np.pad(image, ((pad, pad), (pad, pad), (0, 0))) if pad else image)
        if faces:
            for face in faces:
                face.bbox = face.bbox - pad
                face.kps = face.kps - pad
            return sorted(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]), reverse=True)
    raise RuntimeError("no face was found in the picture.")
