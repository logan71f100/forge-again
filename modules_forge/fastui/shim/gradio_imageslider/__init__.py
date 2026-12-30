"""Two pictures to compare, shown next to each other."""

import gradio as gr


class ImageSlider(gr.Gallery):
    PARAMS = {**gr.Gallery.PARAMS, "columns": 2, "position": 0.5, "upload_count": 2, "image_mode": "RGB", "sources": None,
              "width": None, "type": "numpy", "interactive": False}

    def preprocess(self, payload):
        pictures = super().preprocess(payload)
        return tuple(p for p, _ in pictures) if pictures else None

    def postprocess(self, value):
        if value is not None and not isinstance(value, (tuple, list)):
            value = (value,)
        return super().postprocess([(v, None) for v in value or () if v is not None])
