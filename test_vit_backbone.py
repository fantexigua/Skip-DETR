import argparse
import unittest
from pathlib import Path

import torch

from models.backbone import build_backbone
from util.misc import NestedTensor

WEIGHTS = Path(__file__).resolve().parents[1] / "pretrained_weights" / "dinov2_vitb14_pretrain.pth"


def make_args(**overrides):
    base = dict(
        backbone="vit_b_14",
        backbone_weights=str(WEIGHTS),
        lr_backbone=1e-5,
        freeze_backbone=True,
        masks=False,
        position_embedding="sine",
        hidden_dim=256,
        dilation=False,
    )
    base.update(overrides)
    return argparse.Namespace(**base)


class ViTBackboneTests(unittest.TestCase):
    def test_frozen_backbone_has_no_trainable_parameter(self):
        backbone = build_backbone(make_args())
        self.assertTrue(all(not p.requires_grad for p in backbone.parameters()))

    def test_unfrozen_backbone_is_trainable(self):
        backbone = build_backbone(make_args(freeze_backbone=False))
        self.assertTrue(all(p.requires_grad for p in backbone.parameters()))

    def test_forward_shapes_and_padding(self):
        backbone = build_backbone(make_args())
        backbone.eval()
        images = torch.randn(2, 3, 64, 64)
        mask = torch.zeros(2, 64, 64, dtype=torch.bool)
        mask[1, 50:, :] = True

        features, pos = backbone(NestedTensor(images, mask))

        self.assertEqual(tuple(features[0].tensors.shape), (2, 768, 5, 5))
        self.assertEqual(tuple(features[0].mask.shape), (2, 5, 5))
        self.assertEqual(tuple(pos[0].shape), (2, 256, 5, 5))
        self.assertFalse(features[0].tensors.requires_grad)


if __name__ == "__main__":
    unittest.main()
