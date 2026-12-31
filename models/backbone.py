# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
"""
Backbone modules.
"""
from collections import OrderedDict

import torch
import torch.nn.functional as F
import torchvision
from torch import nn
from torchvision.models._utils import IntermediateLayerGetter
from typing import Dict, List

from util.misc import NestedTensor, is_main_process

from .position_encoding import build_position_encoding
from .vision_transformer import VIT_CONFIGS, VisionTransformer


class FrozenBatchNorm2d(torch.nn.Module):
    """
    BatchNorm2d where the batch statistics and the affine parameters are fixed.

    Copy-paste from torchvision.misc.ops with added eps before rqsrt,
    without which any other models than torchvision.models.resnet[18,34,50,101]
    produce nans.
    """

    def __init__(self, n):
        super(FrozenBatchNorm2d, self).__init__()
        self.register_buffer("weight", torch.ones(n))
        self.register_buffer("bias", torch.zeros(n))
        self.register_buffer("running_mean", torch.zeros(n))
        self.register_buffer("running_var", torch.ones(n))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        num_batches_tracked_key = prefix + 'num_batches_tracked'
        if num_batches_tracked_key in state_dict:
            del state_dict[num_batches_tracked_key]

        super(FrozenBatchNorm2d, self)._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs)

    def forward(self, x):
        # move reshapes to the beginning
        # to make it fuser-friendly
        w = self.weight.reshape(1, -1, 1, 1)
        b = self.bias.reshape(1, -1, 1, 1)
        rv = self.running_var.reshape(1, -1, 1, 1)
        rm = self.running_mean.reshape(1, -1, 1, 1)
        eps = 1e-5
        scale = w * (rv + eps).rsqrt()
        bias = b - rm * scale
        return x * scale + bias


class BackboneBase(nn.Module):

    def __init__(self, backbone: nn.Module, train_backbone: bool, num_channels: int, return_interm_layers: bool):
        super().__init__()
        for name, parameter in backbone.named_parameters():
            if not train_backbone or 'layer2' not in name and 'layer3' not in name and 'layer4' not in name:
                parameter.requires_grad_(False)
        if return_interm_layers:
            return_layers = {"layer1": "0", "layer2": "1", "layer3": "2", "layer4": "3"}
        else:
            return_layers = {'layer4': "0"}
        self.body = IntermediateLayerGetter(backbone, return_layers=return_layers)
        self.num_channels = num_channels

    def forward(self, tensor_list: NestedTensor):
        xs = self.body(tensor_list.tensors)
        out: Dict[str, NestedTensor] = {}
        for name, x in xs.items():
            m = tensor_list.mask
            assert m is not None
            mask = F.interpolate(m[None].float(), size=x.shape[-2:]).to(torch.bool)[0]
            out[name] = NestedTensor(x, mask)
        return out


class Backbone(BackboneBase):
    """ResNet backbone with frozen BatchNorm."""
    def __init__(self, name: str,
                 train_backbone: bool,
                 return_interm_layers: bool,
                 dilation: bool):
        backbone = getattr(torchvision.models, name)(
            replace_stride_with_dilation=[False, False, dilation],
            pretrained=is_main_process(), norm_layer=FrozenBatchNorm2d)
        num_channels = 512 if name in ('resnet18', 'resnet34') else 2048
        super().__init__(backbone, train_backbone, num_channels, return_interm_layers)


class BackboneViT(nn.Module):
    """DINOv2 ViT backbone returning one 1/patch_size feature map."""

    def __init__(self, name: str, train_backbone: bool, weights_path: str):
        super().__init__()
        if name not in VIT_CONFIGS:
            raise ValueError(f"unknown ViT backbone: {name}")
        config = VIT_CONFIGS[name]
        self.patch_size = config["patch_size"]
        self.num_channels = config["embed_dim"]
        self.train_backbone = train_backbone
        self.vit = VisionTransformer(
            embed_dim=config["embed_dim"],
            depth=config["depth"],
            num_heads=config["num_heads"],
            patch_size=config["patch_size"],
        )
        self._load_weights(weights_path)
        if not train_backbone:
            for parameter in self.vit.parameters():
                parameter.requires_grad_(False)

    def _load_weights(self, weights_path: str):
        if not weights_path:
            raise ValueError(
                "--backbone_weights is required for ViT backbones "
                "(e.g. /path/to/dinov2_vitb14_pretrain.pth)"
            )
        state = torch.load(weights_path, map_location="cpu")
        if isinstance(state, dict):
            for key in ("state_dict", "model"):
                if key in state and isinstance(state[key], dict):
                    state = state[key]
                    break
        # DINOv2 checkpoints also contain iBOT's mask token, which DETR does not use.
        state = {key: value for key, value in state.items() if key != "mask_token"}
        missing, unexpected = self.vit.load_state_dict(state, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"ViT checkpoint mismatch for {weights_path}: "
                f"missing={missing}, unexpected={unexpected}"
            )

    def forward(self, tensor_list: NestedTensor):
        x = tensor_list.tensors
        mask = tensor_list.mask
        batch, _, height, width = x.shape
        patch = self.patch_size

        # Pad right/bottom so the spatial size is a multiple of the patch size.
        grid_h = (height + patch - 1) // patch
        grid_w = (width + patch - 1) // patch
        pad_h, pad_w = grid_h * patch - height, grid_w * patch - width
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))
            mask = F.pad(mask.float(), (0, pad_w, 0, pad_h), value=1.0)
        else:
            mask = mask.float()

        if self.train_backbone:
            tokens = self.vit(x)
        else:
            with torch.no_grad():
                tokens = self.vit(x)

        features = tokens.transpose(1, 2).reshape(batch, self.num_channels, grid_h, grid_w)
        feature_mask = F.interpolate(mask[None], size=(grid_h, grid_w), mode="nearest")[0] > 0.5
        return {"0": NestedTensor(features, feature_mask)}


class Joiner(nn.Sequential):
    def __init__(self, backbone, position_embedding):
        super().__init__(backbone, position_embedding)

    def forward(self, tensor_list: NestedTensor):
        xs = self[0](tensor_list)
        out: List[NestedTensor] = []
        pos = []
        for name, x in xs.items():
            out.append(x)
            # position encoding
            pos.append(self[1](x).to(x.tensors.dtype))

        return out, pos


def build_backbone(args):
    position_embedding = build_position_encoding(args)
    train_backbone = args.lr_backbone > 0 and not getattr(args, 'freeze_backbone', False)
    return_interm_layers = args.masks
    if args.backbone in VIT_CONFIGS:
        if return_interm_layers:
            raise ValueError("ViT backbone provides single-scale features; remove --masks")
        weights = getattr(args, 'backbone_weights', '')
        backbone = BackboneViT(args.backbone, train_backbone, weights)
    else:
        backbone = Backbone(args.backbone, train_backbone, return_interm_layers, args.dilation)
    model = Joiner(backbone, position_embedding)
    model.num_channels = backbone.num_channels
    return model
