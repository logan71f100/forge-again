import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn

from depth_anything_v2.dpt import DepthAnythingV2
from modules.util import load_file_from_url

from .annotator_path import models_path
from .depth_anything_v2 import transform


class DepthAnythingV3Mono(DepthAnythingV2):
    """Depth Anything 3, the model for single pictures (https://github.com/ByteDance-Seed/Depth-Anything-3).

    It is the network of version 2 with three differences: it gives distance
    instead of closeness, as an exponent; it says where the sky is; and the
    first fusion step has no residual."""

    def __init__(self):
        super().__init__(encoder="vitl", features=256, out_channels=[256, 512, 1024, 1024])
        head = self.depth_head.scratch
        del head.refinenet4.resConfUnit1
        head.output_conv2 = nn.ModuleList([
            nn.Sequential(nn.Conv2d(128, 32, 3, padding=1), nn.ReLU(True), nn.Conv2d(32, 1, 1)) for _ in ("distance", "sky")
        ])

    def load(self, state_dict):
        names = {}
        for k, v in state_dict.items():
            k = k.replace("model.backbone.pretrained.", "pretrained.").replace("model.head.", "depth_head.")
            k = k.replace("scratch.output_conv2.", "scratch.output_conv2.0.").replace("scratch.sky_output_conv2.", "scratch.output_conv2.1.")
            names[k] = v
        # version 2 has one weight for masked training that is of no use here
        missing, unknown = self.load_state_dict(names, strict=False)
        if unknown or set(missing) - {"pretrained.mask_token"}:
            raise RuntimeError(f"not a Depth Anything 3 mono model: missing {missing[:3]}, unknown {unknown[:3]}")

    def forward(self, x):
        h, w = x.shape[-2:]
        features = self.pretrained.get_intermediate_layers(x, self.intermediate_layer_idx[self.encoder], return_class_token=True)
        head = self.depth_head
        maps = [resize(project(f[0].permute(0, 2, 1).reshape(x.shape[0], -1, h // 14, w // 14)))
                for f, project, resize in zip(features, head.projects, head.resize_layers)]
        net = head.scratch
        maps = [layer(m) for m, layer in zip(maps, (net.layer1_rn, net.layer2_rn, net.layer3_rn, net.layer4_rn))]
        out = net.refinenet4(maps[3], size=maps[2].shape[2:])
        out = net.refinenet3(out, maps[2], size=maps[1].shape[2:])
        out = net.refinenet2(out, maps[1], size=maps[0].shape[2:])
        out = net.refinenet1(out, maps[0])
        out = F.interpolate(net.output_conv1(out), (h, w), mode="bilinear", align_corners=True)
        distance, sky = (layer(out) for layer in net.output_conv2)
        return distance.exp(), sky.relu()


class DepthAnythingV3Detector:
    model_dir = os.path.join(models_path, "depth_anything_v3")

    def __init__(self, device: torch.device):
        self.device = device
        path = load_file_from_url(
            "https://huggingface.co/depth-anything/DA3MONO-LARGE/resolve/main/model.safetensors",
            model_dir=self.model_dir,
            file_name="depth_anything_v3_mono_large.safetensors",
        )
        self.model = DepthAnythingV3Mono()
        self.model.load(load_file(path))
        self.model.eval()

    @torch.no_grad()
    def __call__(self, image: np.ndarray, colored: bool = True) -> np.ndarray:
        self.model.to(self.device)
        h, w = image.shape[:2]
        x = torch.from_numpy(transform({"image": image / 255.0})["image"]).unsqueeze(0).to(self.device)
        distance, sky = self.model(x)

        # control models know closeness: near is bright, and the sky is as far away as it gets
        closeness = 1 / distance
        ground = sky < 0.3
        if ground.sum() > 10:
            closeness = torch.where(ground, closeness, closeness[ground].min())
        # as its authors draw it: without the nearest and farthest 2 %, one close thing would leave the rest dark
        far, near = closeness.flatten().quantile(torch.tensor([0.02, 0.98], device=closeness.device))
        closeness = ((closeness - far) / (near - far).clamp_min(1e-6)).clamp(0, 1)
        closeness = F.interpolate(closeness, (h, w), mode="bilinear", align_corners=False)[0, 0]
        depth = (closeness * 255.0).cpu().numpy().astype(np.uint8)
        return cv2.applyColorMap(depth, cv2.COLORMAP_INFERNO)[:, :, ::-1] if colored else depth

    def unload_model(self):
        self.model.to("cpu")
