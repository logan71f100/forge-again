import os
import torch

from huggingface_guess.detection import unet_config_from_diffusers_unet, model_config_from_unet
from huggingface_guess.utils import unet_to_diffusers
from backend import memory_management
from backend.operations import using_forge_operations
from backend.nn.chroma import IntegratedChromaTransformer2DModel
from backend.nn.cnets import cldm
from backend.nn.cnets import flux as flux_cnet
from backend.nn.flux import IntegratedFluxTransformer2DModel
from backend.patcher.controlnet import ControlLora, ControlNet, FluxControlNetPatch, load_t2i_adapter, apply_controlnet_advanced
from modules_forge.shared import add_supported_control_model


def is_flux_model(unet):
    return isinstance(unet.model.diffusion_model, (IntegratedFluxTransformer2DModel, IntegratedChromaTransformer2DModel))


def kind_of_checkpoint(model):
    """'sd', 'xl' or 'flux' as the modes are called; None for anything else."""
    if is_flux_model(model.forge_objects.unet):
        return 'flux'
    return 'xl' if model.is_sdxl else 'sd' if model.is_sd1 else None


class ControlModelPatcher:
    @staticmethod
    def try_build_from_state_dict(state_dict, ckpt_path):
        return None

    def __init__(self, model_patcher=None):
        self.model_patcher = model_patcher
        self.strength = 1.0
        self.start_percent = 0.0
        self.end_percent = 1.0
        self.positive_advanced_weighting = None
        self.negative_advanced_weighting = None
        self.advanced_frame_weighting = None
        self.advanced_sigma_weighting = None
        self.advanced_mask_weighting = None

    def process_after_running_preprocessors(self, process, params, *args, **kwargs):
        return

    def process_before_every_sampling(self, process, cond, mask, *args, **kwargs):
        return

    def process_after_every_sampling(self, process, params, *args, **kwargs):
        return


def kind_of_picture(kwargs, kinds):
    """What the control picture is, in the numbers of a union model: by the control type that
    was chosen, or else by the preprocessor. None when neither tells."""
    unit, params = kwargs.get('unit', None), kwargs.get('params', None)
    tags = [getattr(unit, 'control_type', None), *(getattr(getattr(params, 'preprocessor', None), 'tags', None) or [])]
    return next((kinds[t] for t in tags if t in kinds), None)


class ControlNetPatcher(ControlModelPatcher):
    UNION_KINDS = {'OpenPose': 0, 'Depth': 1, 'SoftEdge': 2, 'Scribble': 2, 'Sketch': 2, 'Canny': 3, 'Lineart': 3, 'MLSD': 3,
                   'NormalMap': 4, 'Segmentation': 5, 'Tile': 6, 'Blur': 6, 'Inpaint': 7}
    # width of the text input -> what it is made for
    MADE_FOR = {768: 'SD 1.5', 1024: 'SD 2', 2048: 'SDXL'}

    @staticmethod
    def try_build_from_state_dict(controlnet_data, ckpt_path):
        if "lora_controlnet" in controlnet_data:
            return ControlNetPatcher(ControlLora(controlnet_data))

        controlnet_config = None
        union = {}
        if "task_embedding" in controlnet_data:
            for k in [k for k in controlnet_data if k.startswith(("task_embedding", "transformer_layes.", "spatial_ch_projs.", "control_add_embedding."))]:
                union[k.replace(".attn.in_proj_", ".attn.in_proj.")] = controlnet_data.pop(k)

        if "controlnet_cond_embedding.conv_in.weight" in controlnet_data:  # diffusers format
            unet_dtype = memory_management.unet_dtype()
            controlnet_config = unet_config_from_diffusers_unet(controlnet_data, unet_dtype)
            diffusers_keys = unet_to_diffusers(controlnet_config)
            diffusers_keys["controlnet_mid_block.weight"] = "middle_block_out.0.weight"
            diffusers_keys["controlnet_mid_block.bias"] = "middle_block_out.0.bias"

            count = 0
            loop = True
            while loop:
                suffix = [".weight", ".bias"]
                for s in suffix:
                    k_in = "controlnet_down_blocks.{}{}".format(count, s)
                    k_out = "zero_convs.{}.0{}".format(count, s)
                    if k_in not in controlnet_data:
                        loop = False
                        break
                    diffusers_keys[k_in] = k_out
                count += 1

            count = 0
            loop = True
            while loop:
                suffix = [".weight", ".bias"]
                for s in suffix:
                    if count == 0:
                        k_in = "controlnet_cond_embedding.conv_in{}".format(s)
                    else:
                        k_in = "controlnet_cond_embedding.blocks.{}{}".format(count - 1, s)
                    k_out = "input_hint_block.{}{}".format(count * 2, s)
                    if k_in not in controlnet_data:
                        k_in = "controlnet_cond_embedding.conv_out{}".format(s)
                        loop = False
                    diffusers_keys[k_in] = k_out
                count += 1

            new_sd = {}
            for k in diffusers_keys:
                if k in controlnet_data:
                    new_sd[diffusers_keys[k]] = controlnet_data.pop(k)

            leftover_keys = controlnet_data.keys()
            if len(leftover_keys) > 0:
                print("leftover keys:", leftover_keys)
            controlnet_data = new_sd

        pth_key = 'control_model.zero_convs.0.0.weight'
        pth = False
        key = 'zero_convs.0.0.weight'
        if pth_key in controlnet_data:
            pth = True
            key = pth_key
            prefix = "control_model."
        elif key in controlnet_data:
            prefix = ""
        else:
            net = load_t2i_adapter(controlnet_data)
            if net is None:
                return None
            return ControlNetPatcher(net)

        if controlnet_config is None:
            unet_dtype = memory_management.unet_dtype()
            controlnet_config = model_config_from_unet(controlnet_data, prefix, True).unet_config
            controlnet_config['dtype'] = unet_dtype

        load_device = memory_management.get_torch_device()
        computation_dtype = memory_management.get_computation_dtype(load_device)

        controlnet_config.pop("out_channels")
        controlnet_config["hint_channels"] = controlnet_data["{}input_hint_block.0.weight".format(prefix)].shape[1]
        if union:
            controlnet_config["union_types"] = len(union["task_embedding"])
            controlnet_data.update({prefix + k: v for k, v in union.items()})

        with using_forge_operations(dtype=unet_dtype, manual_cast_enabled=computation_dtype != unet_dtype):
            control_model = cldm.ControlNet(**controlnet_config).to(dtype=unet_dtype)

        if pth:
            if 'difference' in controlnet_data:
                print("WARNING: Your controlnet model is diff version rather than official float16 model. "
                      "Please use an official float16/float32 model for robust performance.")

            class WeightsLoader(torch.nn.Module):
                pass

            w = WeightsLoader()
            w.control_model = control_model
            missing, unexpected = w.load_state_dict(controlnet_data, strict=False)
        else:
            missing, unexpected = control_model.load_state_dict(controlnet_data, strict=False)
        print(missing, unexpected)

        global_average_pooling = False
        filename = os.path.splitext(ckpt_path)[0]
        if filename.endswith("_shuffle") or filename.endswith("_shuffle_fp16"):
            # TODO: smarter way of enabling global_average_pooling
            global_average_pooling = True

        control = ControlNet(control_model, global_average_pooling=global_average_pooling, load_device=load_device, manual_cast_dtype=computation_dtype)
        return ControlNetPatcher(control, made_for=ControlNetPatcher.MADE_FOR.get(controlnet_config.get("context_dim")))

    def __init__(self, model_patcher, made_for=None):
        super().__init__(model_patcher)
        self.made_for = made_for

    def process_before_every_sampling(self, process, cond, mask, *args, **kwargs):
        unet = process.sd_model.forge_objects.unet
        if is_flux_model(unet):
            raise ValueError("this control model is for Stable Diffusion, but a Flux or Chroma checkpoint is loaded. Choose a Flux control model.")

        model = process.sd_model
        loaded = 'SDXL' if model.is_sdxl else 'SD 2' if model.is_sd2 else 'SD 1.5' if model.is_sd1 else None
        if self.made_for and loaded and self.made_for != loaded:
            raise ValueError(f"this control model is for {self.made_for}, but the checkpoint is {loaded}. Choose a control model for {loaded}.")

        if getattr(getattr(self.model_patcher, 'control_model', None), 'union_types', None):
            kind = kind_of_picture(kwargs, self.UNION_KINDS)
            self.model_patcher.control_kind = kind if kind is not None and kind < self.model_patcher.control_model.union_types else None

        unet = apply_controlnet_advanced(
            unet=unet,
            controlnet=self.model_patcher,
            image_bchw=cond,
            strength=self.strength,
            start_percent=self.start_percent,
            end_percent=self.end_percent,
            positive_advanced_weighting=self.positive_advanced_weighting,
            negative_advanced_weighting=self.negative_advanced_weighting,
            advanced_frame_weighting=self.advanced_frame_weighting,
            advanced_sigma_weighting=self.advanced_sigma_weighting,
            advanced_mask_weighting=self.advanced_mask_weighting
        )

        process.sd_model.forge_objects.unet = unet
        return


class FluxControlNetPatcher(ControlModelPatcher):
    # What the first union models call the kinds of control picture. Later ones
    # (Union Pro 2.0) recognise the picture by themselves.
    MODES = {'Canny': 0, 'Lineart': 0, 'MLSD': 0, 'Scribble': 0, 'SoftEdge': 0, 'Tile': 1, 'Depth': 2, 'OpenPose': 4, 'Recolor': 5}

    @staticmethod
    def try_build_from_state_dict(controlnet_data, ckpt_path):
        if not flux_cnet.is_flux_controlnet(controlnet_data):
            return None
        controlnet_data, config = flux_cnet.convert(controlnet_data)

        load_device = memory_management.get_torch_device()
        computation_dtype = memory_management.get_computation_dtype(load_device)
        given = controlnet_data['txt_in.weight'].dtype
        dtype = given if given in (torch.float8_e4m3fn, torch.float8_e5m2) else memory_management.unet_dtype()

        with using_forge_operations(dtype=dtype, manual_cast_enabled=computation_dtype != dtype):
            control_model = flux_cnet.FluxControlNet(**config).to(dtype=dtype)
        missing, unexpected = control_model.load_state_dict(controlnet_data, strict=False)
        missing = [k for k in missing if not k.endswith('dummy')]
        if missing or unexpected:
            raise ValueError(f"this Flux control model has a layout that is not supported (missing {missing[:3]}, unknown {unexpected[:3]}).")
        control_model.dtype = dtype
        control_model.requires_grad_(False).eval()

        return FluxControlNetPatcher(FluxControlNetPatch(control_model, load_device=load_device, manual_cast_dtype=computation_dtype))

    def process_before_every_sampling(self, process, cond, mask, *args, **kwargs):
        unet = process.sd_model.forge_objects.unet
        if not is_flux_model(unet):
            raise ValueError("this control model is for Flux and Chroma, but another kind of checkpoint is loaded. Choose a control model that fits it.")

        net = self.model_patcher
        cond = cond[:, :3].float().clip(0.0, 1.0)
        if cond.shape[1] == 1:
            cond = cond.repeat(1, 3, 1, 1)
        if not net.control_model.xlabs:
            cond = process.sd_model.encode_first_stage(cond * 2.0 - 1.0)

        net.mode = None
        if net.control_model.mode_in is not None:
            net.mode = kind_of_picture(kwargs, self.MODES)
            if net.mode is None:
                net.mode = self.MODES['Depth']

        # The weights per layer that the control modes use are made for a UNet.
        # Here: "My prompt is more important" weakens control everywhere, and
        # "ControlNet is more important" leaves the negative prompt uncontrolled.
        negative = self.negative_advanced_weighting
        if negative is None:
            net.cond_scale, net.uncond_scale = 1.0, 1.0
        elif not any(negative.get('middle', [1.0])):
            net.cond_scale, net.uncond_scale = 1.0, 0.0
        else:
            net.cond_scale, net.uncond_scale = 0.6, 0.6

        process.sd_model.forge_objects.unet = apply_controlnet_advanced(
            unet=unet, controlnet=net, image_bchw=cond, strength=self.strength,
            start_percent=self.start_percent, end_percent=self.end_percent,
            advanced_frame_weighting=self.advanced_frame_weighting, advanced_sigma_weighting=self.advanced_sigma_weighting,
            advanced_mask_weighting=self.advanced_mask_weighting)


add_supported_control_model(FluxControlNetPatcher)
add_supported_control_model(ControlNetPatcher)
