# tests/test_option_audit.py
"""Audit of the options NCex E6 reuses (docs/plans/2026-12-04-ncex-e6-anatomy-retention.md, section 0)."""
import pytest
import torch

timm = pytest.importorskip('timm')
transformers = pytest.importorskip('transformers')
smp = pytest.importorskip('segmentation_models_pytorch')
import models_vit
from SMP.smp_classifier import SMPClassifier
from util.freeze import classifier_module, freeze_backbone, set_frozen_eval


def baseline_models():
    """Zero-arg factories for the four baselines, with the same classes main_finetune.get_model builds, without
    downloading weights. Call baseline_models()[name]() so only the model under test is built."""
    return {
        'resnet-50': lambda: transformers.ResNetForImageClassification(transformers.ResNetConfig(num_labels=2)),
        'vit-base-patch16-224': lambda: transformers.ViTForImageClassification(
            transformers.ViTConfig(num_labels=2, hidden_dropout_prob=0.2, attention_probs_dropout_prob=0.2)),
        'timm_efficientnet-b4': lambda: timm.create_model('efficientnet_b4', pretrained=False, num_classes=2),
        'RETFound_mae': lambda: models_vit.RETFound_mae(img_size=224, num_classes=2, drop_path_rate=0.2,
                                                        global_pool=True),
    }


def tiny_sail(**overrides):
    kw = dict(seg_arch='Unet', encoder_name='resnet18', encoder_weights=None, in_channels=3, num_classes=2,
              seg_classes=9, seg_activation='softmax', mode='fuse', fuse_mode='weighted_sum', fusion_dim=9,
              align='pre', learnable_alpha=True, alpha=0.5, alpha_type='scalar', pretrained_seg_ckpt='na',
              dropout=0.0, size_match='decoder_to_encoder', use_mask=True, enc_idx=-2, dec_idx=-1,
              smp_classifier='conv')
    return SMPClassifier(**{**kw, **overrides})


def head_names(model):
    """The classifier's parameter names, read from the module (what --fix_extractor should leave trainable)."""
    for attr in ('get_classifier', 'classifier', 'head'):
        if hasattr(model, attr):
            head = getattr(model, attr)
            head = head() if attr == 'get_classifier' else head
            ids = {id(p) for p in head.parameters()}
            return {n for n, p in model.named_parameters() if id(p) in ids}
    raise AssertionError(f'no head attribute on {type(model).__name__}')


def old_main_finetune_rule(model_name, model):
    """main_finetune.py:866-876 as of 2026-12-04."""
    hf = ['vit_base_patch16_224', 'efficientnet_b0', 'efficientnet_b4', 'resnet_50', 'dinov3',
          'vit-base-patch16-224', 'resnet-50', 'efficientnet-b0', 'efficientnet-b4']
    kw = 'classifier' if model_name in hf else 'head'
    return {n for n, _ in model.named_parameters() if kw in n}


@pytest.mark.parametrize('name', ['resnet-50', 'vit-base-patch16-224', 'RETFound_mae'])
def test_A1_old_rule_correct_for_three_baselines(name):
    model = baseline_models()[name]()
    assert old_main_finetune_rule(name, model) == head_names(model)


def test_A1_old_rule_wrong_for_timm_efficientnet():
    model = baseline_models()['timm_efficientnet-b4']()
    trainable = old_main_finetune_rule('timm_efficientnet-b4', model)
    assert 'classifier.weight' not in trainable and 'conv_head.weight' in trainable   # documents the bug


def test_A3_smp_rule_is_the_fusion_head():
    model = tiny_sail()
    old = {n for n, _ in model.named_parameters() if 'head' in n and 'segmentation_head' not in n}
    assert old == head_names(model) and all(n.startswith('head.') for n in old)


def test_A5_sail_seg_head_ends_in_softmax():
    seg = tiny_sail().eval()(torch.randn(1, 3, 64, 64), return_seg=True)[1]   # return_seg: Task 3
    torch.testing.assert_close(seg.sum(1), torch.ones(1, 64, 64), atol=1e-4, rtol=0)


@pytest.mark.parametrize('overrides', [{}, {'use_mask': False}, {'mask_softmax': True, 'ignore_background': True}])
@pytest.mark.parametrize('mode_dict', [False, True])
def test_return_seg_leaves_default_output_unchanged(overrides, mode_dict):
    torch.manual_seed(0)
    model, x = tiny_sail(**overrides).eval(), torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        out, (out_seg, seg) = model(x, mode_dict=mode_dict), model(x, mode_dict=mode_dict, return_seg=True)
        full_seg = model.seg_model.segmentation_head(model.seg_model.decoder(model.seg_model.encoder(x)))
    torch.testing.assert_close(out_seg, out, rtol=0, atol=0)
    torch.testing.assert_close(seg, full_seg, rtol=0, atol=0)   # all 9 classes, before mask_softmax/ignore_background


@pytest.mark.parametrize('mode', ['enc', 'dec'])
def test_return_seg_needs_fuse_mode(mode):
    model = tiny_sail(mode=mode, enc_idx=-1).eval()   # enc mode always reads encoder[-1] (_get_enc_last)
    model(torch.randn(1, 3, 64, 64))
    with pytest.raises(NotImplementedError):
        model(torch.randn(1, 3, 64, 64), return_seg=True)


def test_return_seg_carries_grad_to_encoder_and_decoder():
    model = tiny_sail().train()
    _, seg = model(torch.randn(2, 3, 64, 64), return_seg=True)
    (seg * torch.randn_like(seg)).sum().backward()   # random weights: softmax makes seg.sum() constant
    for prefix in ('seg_model.encoder.', 'seg_model.decoder.'):
        assert any(p.grad is not None and p.grad.abs().sum() > 0
                   for n, p in model.named_parameters() if n.startswith(prefix))


# --- Task 2: head-based --fix_extractor and --frozen_eval (util/freeze.py) ---


@pytest.mark.parametrize('name', ['resnet-50', 'vit-base-patch16-224', 'RETFound_mae', 'timm_efficientnet-b4'])
def test_freeze_backbone_leaves_only_the_classifier(name):
    model = baseline_models()[name]()
    freeze_backbone(model)
    assert {n for n, p in model.named_parameters() if p.requires_grad} == head_names(model)


@pytest.mark.parametrize('name', ['resnet-50', 'vit-base-patch16-224', 'RETFound_mae'])
def test_freeze_backbone_matches_old_rule_where_it_was_correct(name):
    model = baseline_models()[name]()
    assert set(freeze_backbone(model)) == old_main_finetune_rule(name, model)


def test_freeze_backbone_sail():
    model = tiny_sail()
    old = {n for n, _ in model.named_parameters() if 'head' in n and 'segmentation_head' not in n}
    trainable = set(freeze_backbone(model))
    assert trainable == old == {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable and all(n.startswith('head.') for n in trainable)


@pytest.mark.parametrize('name', ['resnet-50', 'timm_efficientnet-b4', 'vit-base-patch16-224', 'RETFound_mae'])
def test_frozen_eval_fixes_bn_and_dropout(name):
    model = baseline_models()[name]()   # none of these heads has dropout (timm EfficientNet drop_rate defaults to 0)
    freeze_backbone(model)
    model.train()
    set_frozen_eval(model)
    frozen = [m for m in model.modules() if any(True for _ in m.parameters())
              and not any(p.requires_grad for p in m.parameters())]
    assert frozen and all(not m.training for m in frozen)
    assert classifier_module(model).training
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        torch.testing.assert_close(logits(model, x), logits(model, x))   # no dropout / drop-path in the frozen part


def logits(model, x):
    try:
        y = model(x)
    except TypeError as e:   # local timm >= 1.0 breaks models_vit RETFound's forward(); cluster timm 0.9 is fine
        if 'is_causal' not in str(e):
            raise
        return model.head(model.forward_features(x).flatten(1))   # every frozen module runs in forward_features
    return getattr(y, 'logits', y)


def test_frozen_eval_sail_bn_stats_unchanged():
    model = tiny_sail()
    freeze_backbone(model)
    model.train(); set_frozen_eval(model)
    bn = next(m for m in model.seg_model.modules() if isinstance(m, torch.nn.BatchNorm2d))
    before = bn.running_mean.clone()
    model(torch.randn(2, 3, 64, 64) * 5 + 3)
    torch.testing.assert_close(bn.running_mean, before)
    assert model.head.training


def test_frozen_eval_without_freeze_changes_nothing():
    model = tiny_sail()
    model.train(); set_frozen_eval(model)
    assert all(m.training for m in model.modules())
