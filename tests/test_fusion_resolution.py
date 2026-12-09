# tests/test_fusion_resolution.py
"""size_match pool<N> of GeneralFusionHead (the SAIL fusion-resolution ablation of multiseed_sail_res_tmp.sh)."""
import pytest
import torch
import torch.nn.functional as F

from SMP.special_header import GeneralFusionHead


def head(size_match, enc_channels=1024):
    return GeneralFusionHead(enc_channels=enc_channels, dec_channels=9, num_classes=2, merge_method='weighted_sum',
                             fusion_dim=9, align='pre', learnable_alpha=True, alpha_init=0.5, size_match=size_match,
                             use_mask=True, smp_classifier='conv')


# shapes at 512 input, resnet50 encoder: enc -2 = layer3 (1024, 32x32), enc -1 = layer4 (2048, 16x16), seg mask (9, 512x512)
@pytest.mark.parametrize('size_match,enc_ch,enc_hw,fused', [
    ('decoder_to_encoder', 1024, 32, 32),  # SAIL
    ('pool16', 1024, 32, 16),              # r1-16
    ('pool8', 1024, 32, 8),                # r1-8
    ('decoder_to_encoder', 2048, 16, 16),  # r2-16
    ('pool8', 2048, 16, 8),                # r2-8
])
def test_fused_resolution_of_each_variant(size_match, enc_ch, enc_hw, fused):
    h = head(size_match, enc_ch)
    enc, dec = torch.randn(2, enc_ch, enc_hw, enc_hw), torch.rand(2, 9, 512, 512)
    e, d = h._match_spatial(enc, dec)
    assert e.shape[-2:] == d.shape[-2:] == (fused, fused)
    assert h(enc_feats=enc, dec_feats=dec).shape == (2, 2)


def test_pool_shrinks_by_average_pooling_like_decoder_to_encoder():
    dec = torch.rand(1, 9, 512, 512)
    _, d = head('pool16')._match_spatial(torch.randn(1, 1024, 32, 32), dec)
    torch.testing.assert_close(d, F.adaptive_avg_pool2d(dec, 16))
    _, d32 = head('decoder_to_encoder')._match_spatial(torch.randn(1, 1024, 16, 16), dec)
    torch.testing.assert_close(d, d32)


@pytest.mark.parametrize('bad', ['pool', 'pool0', 'poolx', 'avg16'])
def test_bad_pool_size_match_is_rejected(bad):
    with pytest.raises(ValueError):
        head(bad)
