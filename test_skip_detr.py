import unittest

import torch
from torch.nn import functional as F

from models.skip_detr import SpatialPyramidPooling, SkipTransformer


class SkipDETRTests(unittest.TestCase):
    def test_pooling_matches_paper_grid_and_token_order(self):
        features = torch.arange(24 * 40, dtype=torch.float32).reshape(1, 1, 24, 40)
        mask = torch.zeros((1, 24, 40), dtype=torch.bool)
        coarse = F.max_pool2d(features, (12, 20)).flatten(2)
        middle = F.max_pool2d(features, (6, 10)).flatten(2)
        fine = F.max_pool2d(features, (3, 5)).flatten(2)
        expected = torch.cat((coarse, middle, middle, fine), dim=2).transpose(1, 2)
        torch.testing.assert_close(SpatialPyramidPooling()(features, mask), expected)

    def test_pooling_excludes_padding_for_unequal_and_small_images(self):
        features = torch.randn(2, 3, 15, 19)
        mask = torch.zeros((2, 15, 19), dtype=torch.bool)
        mask[0, 7:, :] = True
        mask[0, :, 13:] = True
        features.masked_fill_(mask.unsqueeze(1), 1e6)

        spp = SpatialPyramidPooling()
        pooled = spp(features, mask)
        first = spp(features[:1, :, :7, :13], mask[:1, :7, :13])
        torch.testing.assert_close(pooled[:1], first)
        self.assertEqual(pooled.shape, (2, 100, 3))
        self.assertTrue(torch.isfinite(pooled).all())

    def test_memory_skip_and_query_skip_are_independent(self):
        kwargs = dict(d_model=8, nhead=2, num_encoder_layers=1, num_decoder_layers=1)
        full = SkipTransformer(fuse_encoder_memory=True, **kwargs)
        spp_only = SkipTransformer(fuse_encoder_memory=False, **kwargs)
        spp_only.load_state_dict(full.state_dict())
        features = torch.randn(2, 8, 4, 5)
        mask = torch.zeros((2, 4, 5), dtype=torch.bool)
        queries = torch.randn(100, 8)
        encoder_memory = torch.randn(20, 2, 8)

        full_memory, full_queries = full._prepare_decoder_inputs(features, mask, queries, encoder_memory)
        spp_memory, spp_queries = spp_only._prepare_decoder_inputs(features, mask, queries, encoder_memory)
        convolution = full.skip_conv(features)
        torch.testing.assert_close(spp_memory, encoder_memory)
        torch.testing.assert_close(full_memory, encoder_memory + convolution.flatten(2).permute(2, 0, 1))
        torch.testing.assert_close(full_queries, spp_queries)
        torch.testing.assert_close(full_queries, queries[:, None] + full.spp(convolution, mask).transpose(0, 1))


if __name__ == "__main__":
    unittest.main()
