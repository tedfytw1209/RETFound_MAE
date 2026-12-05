"""SAIL Stage-II segmentation loss (NCex E6, remedy 2): SMP/seg_distill.py and its engine_finetune wiring."""
import types

import pytest
import torch

smp = pytest.importorskip('segmentation_models_pytorch')
from SMP.seg_distill import SegDistillLoss, build_stage1_seg_loss, load_stage1_unet


def logit_unet():
    return smp.Unet(encoder_name='resnet18', encoder_weights=None, classes=9, activation=None).eval()


class RecordingLoss(torch.nn.Module):
    """Stands in for the Dice loss and records what SegDistillLoss hands it."""

    def forward(self, pred, target):
        self.pred, self.target = pred, target
        return (pred * torch.randn_like(pred)).sum()


def test_stage1_loss_is_the_smp_train_loss():
    loss = build_stage1_seg_loss()
    assert isinstance(loss, smp.losses.DiceLoss) and loss.mode == 'multiclass' and loss.from_logits


def test_distill_low_when_student_agrees_with_teacher():
    teacher = logit_unet()
    loss_fn = SegDistillLoss(teacher)
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        agree = torch.softmax(teacher(x) * 50, 1)       # student seg-head output (softmax head), ~one-hot on argmax
    disagree = torch.roll(agree, shifts=1, dims=1)
    assert loss_fn(agree, x) < loss_fn(disagree, x)
    assert not any(p.requires_grad for p in loss_fn.teacher.parameters())
    loss_fn.train()
    assert not loss_fn.teacher.training


def test_distill_target_is_teacher_argmax_and_student_reaches_loss_unchanged():
    teacher, rec = logit_unet(), RecordingLoss()
    loss_fn = SegDistillLoss(teacher, seg_loss=rec)
    x = torch.randn(2, 3, 64, 64)
    student = torch.softmax(torch.randn(2, 9, 64, 64), 1)
    loss_fn(student, x)
    with torch.no_grad():
        torch.testing.assert_close(rec.target, teacher(x).argmax(1), rtol=0, atol=0)
    assert rec.pred.dtype == torch.float32
    torch.testing.assert_close(rec.pred, student, rtol=0, atol=0)   # no extra softmax / rescale on the student side


def test_distill_backprops_and_resizes():
    student = torch.randn(2, 9, 32, 32, requires_grad=True)
    rec = RecordingLoss()
    loss = SegDistillLoss(logit_unet(), seg_loss=rec)(torch.softmax(student, 1), torch.randn(2, 3, 64, 64))
    loss.backward()
    assert rec.pred.shape == (2, 9, 64, 64) and rec.target.shape == (2, 64, 64)   # resized to the teacher's size
    assert student.grad is not None and student.grad.abs().sum() > 0

    student.grad = None
    loss = SegDistillLoss(logit_unet())(torch.softmax(student, 1), torch.randn(2, 3, 64, 64))   # real Dice
    loss.backward()
    assert torch.isfinite(loss) and student.grad.abs().sum() > 0


@pytest.mark.parametrize('wrapped', [True, False])
def test_load_stage1_unet_reads_smp_train_checkpoint(tmp_path, wrapped):
    """SMP/train.py saves {'epoch', 'model_state_dict', 'optimizer_state_dict', 'val_loss'}; a bare state_dict too."""
    src = smp.Unet(encoder_name='resnet18', encoder_weights=None, classes=9, activation='softmax')
    sd = src.state_dict()
    ckpt = {'epoch': 3, 'model_state_dict': sd, 'optimizer_state_dict': {}, 'val_loss': 0.1} if wrapped else sd
    path = tmp_path / 'stage1.pth'
    torch.save(ckpt, path)

    model = load_stage1_unet(str(path), encoder_name='resnet18', classes=9)
    assert not model.training
    loaded = model.state_dict()
    assert loaded.keys() == sd.keys() and all(torch.equal(loaded[k], sd[k]) for k in sd)
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        assert torch.equal(model(x).argmax(1), src.eval()(x).argmax(1))   # raw logits: same argmax as softmax head


def test_load_stage1_unet_seg_arch(tmp_path):
    src = smp.FPN(encoder_name='resnet18', encoder_weights=None, classes=9, activation='softmax')
    path = tmp_path / 'stage1_fpn.pth'
    torch.save({'model_state_dict': src.state_dict()}, path)
    assert isinstance(load_stage1_unet(str(path), encoder_name='resnet18', classes=9, seg_arch='FPN'), smp.FPN)
    with pytest.raises(RuntimeError):   # strict: a Unet cannot load an FPN checkpoint
        load_stage1_unet(str(path), encoder_name='resnet18', classes=9)


# --- Task 5: engine_finetune.train_one_epoch(seg_criterion=...) ---


def _one_step(monkeypatch, seg_criterion, criterion=None, seg_distill_weight=0.3, accum_iter=1):
    """One CPU step of the real engine loop on tiny_sail."""
    from engine_finetune import train_one_epoch
    from util.misc import NativeScalerWithGradNormCount   # the scaler main_finetune_smp.py passes
    from test_option_audit import tiny_sail   # tests/ is on sys.path; a site-packages `tests` shadows `tests.`

    monkeypatch.setattr(torch.cuda, 'synchronize', lambda *a, **k: None)
    torch.manual_seed(0)
    model = tiny_sail().train()
    loader = [(torch.randn(2, 3, 64, 64), torch.tensor([0, 1]))]
    args = types.SimpleNamespace(accum_iter=accum_iter, nb_classes=2, use_amp=False, lr=1e-3, min_lr=0,
                                 warmup_epochs=0, epochs=1, seg_distill_weight=seg_distill_weight)
    stats = train_one_epoch(model, criterion or torch.nn.CrossEntropyLoss(), loader,
                            torch.optim.AdamW(model.parameters()), torch.device('cpu'), 0,
                            NativeScalerWithGradNormCount(), None, None, None, args=args, seg_criterion=seg_criterion)
    return model, stats


@pytest.mark.parametrize('accum_iter', [1, 2])
def test_train_one_epoch_adds_weighted_seg_loss(monkeypatch, accum_iter):
    _, stats = _one_step(monkeypatch, SegDistillLoss(logit_unet()), accum_iter=accum_iter)
    assert stats['loss'] == pytest.approx(stats['loss_cls'] + 0.3 * stats['loss_seg'], rel=1e-4)
    assert 0 < stats['loss_seg'] <= 1


def test_train_one_epoch_seg_loss_reaches_the_encoder(monkeypatch):
    """Seg term only (CE zeroed): the shared encoder/decoder get a gradient. accum_iter=2 with one batch keeps the
    gradients (no optimizer step / zero_grad yet), so they can be read after the loop."""
    class ZeroCE(torch.nn.CrossEntropyLoss):
        def forward(self, input, target):
            return super().forward(input, target) * 0

    model, _ = _one_step(monkeypatch, SegDistillLoss(logit_unet()), criterion=ZeroCE(), seg_distill_weight=1.0,
                         accum_iter=2)
    for prefix in ('seg_model.encoder.', 'seg_model.decoder.'):
        assert any(p.grad is not None and p.grad.abs().sum() > 0
                   for n, p in model.named_parameters() if n.startswith(prefix))


def test_train_one_epoch_default_path_has_no_seg_stats(monkeypatch):
    _, stats = _one_step(monkeypatch, None)
    assert 'loss_seg' not in stats and 'loss_cls' not in stats
