"""SAIL Stage-II segmentation loss (NCex E6, remedy 2): SMP/seg_distill.py."""
import pytest
import torch

smp = pytest.importorskip('segmentation_models_pytorch')
from SMP.seg_distill import SegDistillLoss, build_stage1_seg_loss, load_stage1_unet


def softmax_unet():
    return smp.Unet(encoder_name='resnet18', encoder_weights=None, classes=9, activation=None).eval()


def test_stage1_loss_is_the_smp_train_loss():
    loss = build_stage1_seg_loss()
    assert isinstance(loss, smp.losses.DiceLoss) and loss.mode == 'multiclass' and loss.from_logits


def test_distill_low_when_student_agrees_with_teacher():
    teacher = softmax_unet()
    loss_fn = SegDistillLoss(teacher)
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        agree = torch.softmax(teacher(x) * 50, 1)       # student seg-head output (softmax head), ~one-hot on argmax
    disagree = torch.roll(agree, shifts=1, dims=1)
    assert loss_fn(agree, x) < loss_fn(disagree, x)
    assert not any(p.requires_grad for p in loss_fn.teacher.parameters())
    loss_fn.train()
    assert not loss_fn.teacher.training


def test_distill_backprops_and_resizes():
    student = torch.randn(2, 9, 32, 32, requires_grad=True)
    loss = SegDistillLoss(softmax_unet())(torch.softmax(student, 1), torch.randn(2, 3, 64, 64))
    loss.backward()
    assert torch.isfinite(loss) and student.grad is not None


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
