"""Skip DETR feature connections from Liu et al. (2023), Sections 3.2–3.3.

Reference: https://doi.org/10.3389/fpls.2023.1219474
"""

from typing import List

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .transformer import Transformer


class DepthwiseSeparableConv(nn.Module):
    """The two 1 x 1 convolutions in Figure 2."""

    def __init__(self, channels: int):
        super().__init__()
        self.depthwise = nn.Conv2d(channels, channels, kernel_size=1, groups=channels)
        self.pointwise = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, features: Tensor) -> Tensor:
        return self.pointwise(self.depthwise(features))


class SpatialPyramidPooling(nn.Module):
    """Create 100 query features from the three pooled grids in Figure 3."""

    def _pool_level(self, features: Tensor, bins: int) -> Tensor:
        height, width = features.shape[-2:]
        kernel_height = (height + bins - 1) // bins
        kernel_width = (width + bins - 1) // bins
        stride_height, stride_width = height // bins, width // bins

        # Equations 3–4 can give a zero stride or more bins than requested.
        if (stride_height > 0 and stride_width > 0
                and (height - kernel_height) // stride_height + 1 == bins
                and (width - kernel_width) // stride_width + 1 == bins):
            return F.max_pool2d(
                features, (kernel_height, kernel_width), (stride_height, stride_width)
            )
        return F.adaptive_max_pool2d(features, (bins, bins))

    def _pool_pyramid(self, features: Tensor) -> Tensor:
        coarse = self._pool_level(features, 2).flatten(2)
        middle = self._pool_level(features, 4).flatten(2)
        fine = self._pool_level(features, 8).flatten(2)
        return torch.cat((coarse, middle, middle, fine), dim=2).transpose(1, 2)

    def forward(self, features: Tensor, padding_mask: Tensor) -> Tensor:
        """Pool each image over its valid top-left rectangle, as padded by DETR."""
        valid = ~padding_mask
        sizes = torch.stack((valid.any(dim=2).sum(dim=1), valid.any(dim=1).sum(dim=1)), dim=1)
        valid_sizes: List[List[int]] = sizes.tolist()
        pooled: List[Tensor] = []
        for index, size in enumerate(valid_sizes):
            height, width = size[0], size[1]
            if height == 0 or width == 0:
                raise ValueError("Spatial pyramid pooling requires a non-empty feature map")
            pooled.append(self._pool_pyramid(features[index:index + 1, :, :height, :width]))
        return torch.cat(pooled, dim=0)


class SkipTransformer(Transformer):
    """Add backbone residuals to the memory and the learned decoder queries."""

    num_queries = 100

    def __init__(self, *, fuse_encoder_memory: bool, **kwargs):
        super().__init__(**kwargs)
        self.fuse_encoder_memory = fuse_encoder_memory
        self.skip_conv = DepthwiseSeparableConv(self.d_model)
        self.spp = SpatialPyramidPooling()

    def _prepare_decoder_inputs(self, src: Tensor, mask: Tensor,
                                query_embed: Tensor, memory: Tensor):
        features = self.skip_conv(src)
        if self.fuse_encoder_memory:
            memory = memory + features.flatten(2).permute(2, 0, 1)
        query_pos = query_embed.unsqueeze(1) + self.spp(features, mask).transpose(0, 1)
        return memory, query_pos
