"""NCex E6 anatomy-retention eval (NCex_E6_eval.py): metrics, test geometry, run / merge / select / aggregate.

CPU only, offline: tiny resnet18 Unets stand in for Stage I and SAIL, wandb runs with WANDB_MODE=disabled.
"""
import argparse
import os
import re

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

smp = pytest.importorskip('segmentation_models_pytorch')
import NCex_E6_eval as e6
from NCex_E5_make_data import LayerLoader
from NCex_E6_eval import (dice, layer_dice, linear_cka, debiased_cka, select_lambda, gt_to_input_grid, batch_metrics,
                          aggregate_cka, aggregate_seeds, lambda_grid, RowDataset, CSV_COLUMNS, CKA_COLS, DCKA_COLS,
                          CKA_LAYERS)
from test_option_audit import tiny_sail
from util.datasets import build_transform
from util.multiseed import base_name

LAMBDA_RE = re.compile(r'^(0|[1-9][0-9]*)(\.[0-9]*[1-9])?$')   # NCex_sbatch_common.sh lambda_ok


# ----------------------------------------------------------------------------- metrics (plan, Task 8 step 1)

def test_dice_layer_dice():
    gt = np.array([[0, 1, 1], [2, 2, 0]])
    pred = np.array([[0, 1, 2], [2, 2, 0]])
    assert dice(gt > 0, gt > 0) == 1.0
    # by hand: class 1: pred {(0,1)}, gt {(0,1),(0,2)} -> 2*1/(1+2) = 2/3
    #          class 2: pred {(0,2),(1,0),(1,1)}, gt {(1,0),(1,1)} -> 2*2/(3+2) = 4/5   (the plan's value is right)
    assert layer_dice(pred, gt, classes=[1, 2]) == pytest.approx(np.mean([2 / 3, 4 / 5]))


def test_dice_edge_cases():
    empty = np.zeros((2, 2), dtype=bool)
    assert dice(empty, empty) == 1.0 and dice(empty, ~empty) == 0.0
    gt = np.array([[0, 1], [1, 0]])
    assert layer_dice(gt, gt, classes=[1, 2, 3]) == 1.0          # absent reference classes are skipped
    assert np.isnan(layer_dice(gt, np.zeros_like(gt), classes=[1, 2]))   # no reference class at all


def test_linear_cka():
    torch.manual_seed(0)
    x = torch.randn(200, 16)
    q, _ = torch.linalg.qr(torch.randn(16, 16))
    assert linear_cka(x, x @ q * 3.0) == pytest.approx(1.0, abs=1e-4)
    assert linear_cka(x, torch.randn(200, 16)) < 0.3
    assert linear_cka(x, torch.randn(200, 8)) < 0.3                       # different widths are fine
    assert linear_cka(x + 5.0, x) == pytest.approx(1.0, abs=1e-6)         # centred


def reference_debiased_cka(x, y):
    """Kornblith et al.'s cka(gram_linear(x), gram_linear(y), debiased=True): center_gram(unbiased=True), then the
    normalised Frobenius product. Written independently of NCex_E6_eval."""
    def center_gram(gram):
        gram, n = gram.copy(), gram.shape[0]
        np.fill_diagonal(gram, 0)
        means = gram.sum(0) / (n - 2)
        means -= means.sum() / (2 * (n - 1))
        gram -= means[:, None] + means[None, :]
        np.fill_diagonal(gram, 0)
        return gram
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    kc, lc = center_gram(x @ x.T), center_gram(y @ y.T)
    return float((kc * lc).sum() / (np.linalg.norm(kc) * np.linalg.norm(lc)))


def test_debiased_cka_matches_reference_on_non_zero_mean_features():
    """Post-ReLU GAP features have a non-zero mean, where every HSIC_u term matters."""
    torch.manual_seed(0)
    a = torch.relu(torch.randn(40, 16)) + 2
    b = a @ torch.randn(16, 12) + 0.5 * torch.randn(40, 12) + 1
    c = torch.relu(torch.randn(40, 24)) + 3                                # unrelated
    for x, y in [(a, b), (a, c), (b, c)]:
        assert debiased_cka(x, y) == pytest.approx(reference_debiased_cka(x, y), abs=1e-9)
    assert debiased_cka(a + 5, b - 3) == pytest.approx(debiased_cka(a, b), abs=1e-6)   # translation invariance


def test_debiased_cka():
    torch.manual_seed(0)
    x = torch.randn(200, 2048)
    y = torch.randn(200, 2048)                                            # independent, D >> N
    assert debiased_cka(x, x) == pytest.approx(1.0, abs=1e-6)
    assert linear_cka(x, y) > 0.5                                         # the bias dCKA removes
    assert abs(debiased_cka(x, y)) < 0.1
    a = torch.randn(50, 16)
    b = a @ torch.randn(16, 16) + torch.randn(50, 16)
    q, _ = torch.linalg.qr(torch.randn(16, 16))
    assert debiased_cka(a, a @ q * 3.0) == pytest.approx(1.0, abs=1e-6)
    assert debiased_cka(a, b @ q * 0.2) == pytest.approx(debiased_cka(a, b), abs=1e-6)  # float32 b @ q
    assert np.isnan(debiased_cka(a[:3], b[:3]))                           # n < 4
    assert np.isnan(debiased_cka(torch.zeros(10, 4), b[:10]))             # zero denominator


def test_cka_is_over_all_images_not_a_mean_of_batches():
    torch.manual_seed(0)
    x = torch.randn(30, 8) + torch.arange(30.)[:, None] * 0.3
    y = x @ torch.randn(8, 8) + 0.5 * torch.randn(30, 8)
    agg = aggregate_cka({k: list(x.split(4)) for k in CKA_LAYERS}, {k: list(y.split(4)) for k in CKA_LAYERS})
    for col, dcol in zip(CKA_COLS, DCKA_COLS):
        assert agg[col] == pytest.approx(linear_cka(x, y), abs=1e-12)
        assert agg[dcol] == pytest.approx(debiased_cka(x, y), abs=1e-12)
    per_batch = np.mean([linear_cka(a, b) for a, b in zip(x.split(5), y.split(5))])
    assert abs(agg[CKA_COLS[0]] - per_batch) > 0.05


def test_csv_column_order():
    assert CSV_COLUMNS == ['model', 'variant', 'dataset', 'split', 'split_seed', 'seed', 'run', 'auroc', 'acc',
                           'retina_dice_gt', 'layer_dice_gt', 'dice_vs_stage1', 'cka_enc-2', 'cka_enc-1',
                           'dcka_enc-2', 'dcka_enc-1', 'n_images', 'n_gt', 'resume']


def test_select_lambda():
    grid = pd.DataFrame({'variant': ['segloss0.1', 'segloss1', 'segloss10'], 'auroc': [0.90, 0.88, 0.80],
                         'dice_vs_stage1': [0.80, 0.96, 0.99]})
    assert select_lambda(grid, keep_dice=0.95) == ('1', False)
    assert select_lambda(grid, keep_dice=0.999) == ('10', True)   # fallback, alert


def test_select_lambda_ignores_other_variants_ties_and_nan():
    grid = pd.DataFrame({'variant': ['full', 'frozen', 'stage1', 'segloss0.3', 'segloss3', 'segloss1', 'segloss10'],
                         'auroc': [0.99, 0.70, np.nan, 0.85, 0.85, np.nan, 0.85],
                         'dice_vs_stage1': [0.5, 1.0, 1.0, 0.96, 0.97, 0.99, 0.97]})
    # full / frozen / stage1 never compete; segloss1 has NaN AUROC; 3 and 10 tie on AUROC and dice -> smaller λ
    assert select_lambda(grid, keep_dice=0.95) == ('3', False)
    grid.loc[grid['variant'] == 'segloss0.3', 'dice_vs_stage1'] = 0.98
    assert select_lambda(grid, keep_dice=0.95) == ('0.3', False)          # AUROC tie -> higher dice
    nan_dice = pd.DataFrame({'variant': ['segloss0.1', 'segloss1'], 'auroc': [0.9, 0.8],
                             'dice_vs_stage1': [np.nan, 0.5]})
    assert select_lambda(nan_dice, keep_dice=0.95) == ('1', True)          # NaN dice never wins the fallback
    with pytest.raises(ValueError):
        select_lambda(nan_dice.assign(dice_vs_stage1=np.nan), keep_dice=0.95)
    with pytest.raises(ValueError):
        select_lambda(grid[~grid['variant'].str.startswith('segloss')], keep_dice=0.95)


# ----------------------------------------------------------------------------- geometry and GT labels

@pytest.mark.parametrize('input_size', [512, 224])
@pytest.mark.parametrize('hw', [(300, 500), (600, 400), (496, 768), (301, 777)])
def test_gt_grid_matches_test_transform(input_size, hw):
    """Labels and an image of the same pattern land on the same input pixels (non-square raw sizes, both crop_pct
    branches of build_transform). Blocks of label 0 / 7 in both axes; the image is 0 / 200, so bicubic ringing never
    crosses the mid level and the image's foreground is exact up to the odd half-pixel tie."""
    h, w = hw
    yy, xx = np.mgrid[0:h, 0:w]
    labels = ((yy * 13 // h + xx * 17 // w) % 2 * 7).astype(np.uint8)
    rgb = np.repeat((labels > 0)[..., None] * 200, 3, axis=2).astype(np.uint8)
    x = build_transform('test', argparse.Namespace(input_size=input_size))(Image.fromarray(rgb))
    fg = (x[0] * 0.229 + 0.485).numpy() * 255.0 > 100        # undo Normalize (channel 0), threshold
    grid = gt_to_input_grid(labels, input_size)
    assert grid.shape == fg.shape == (input_size, input_size) and grid.dtype == np.uint8
    assert set(np.unique(grid)) == {0, 7}                    # NEAREST: label values kept, none invented
    miss = ((grid > 0) != fg).mean()
    assert miss < 0.002
    for axis in (0, 1):                                      # sensitivity: a 1-pixel shift is caught
        for shift in (1, -1):
            assert ((np.roll(grid, shift, axis=axis) > 0) != fg).mean() > 5 * max(miss, 0.002)


def test_gt_grid_keeps_multiclass_labels():
    labels = np.repeat(np.arange(11, dtype=np.uint8), 30)[:, None].repeat(500, axis=1)   # 330 x 500, labels 0..10
    grid = gt_to_input_grid(labels, 512)
    assert grid.shape == (512, 512) and sorted(np.unique(grid)) == list(range(11))
    assert (np.diff(grid[:, 256].astype(int)) >= 0).all()   # band order kept


def test_layer_loader_uf_labels(tmp_path):
    """UF GT: (H, W) uint8 at raw size, 0 = background, labels 1..L-1 between L interfaces, add_bound 0."""
    h, w, n_if, slices = 120, 200, 11, 5
    folder, surface = 'P001_OD', 'surf.npy'
    os.makedirs(tmp_path / folder)
    curves = np.stack([np.full((slices, 100), 20.0 + 8 * i) for i in range(n_if)])   # (interfaces, slices, Wm)
    np.save(tmp_path / folder / surface, curves)
    pd.DataFrame({'OCT': [folder], 'Surface Name': [surface]}).to_csv(tmp_path / 'th.csv', index=False)
    args = argparse.Namespace(thickness_dir=str(tmp_path), thickness_csv=str(tmp_path / 'th.csv'),
                              data_path='/x/IRB2024_v5_all/DME.csv')
    labels, reason = LayerLoader(args)(pd.Series({'folder': folder}), 'P001_OD_img_3', (w, h))
    assert reason == '' and labels.shape == (h, w) and labels.dtype == np.uint8
    assert sorted(np.unique(labels)) == list(range(n_if))   # 11 interfaces -> labels 0..10, not Stage I's 0..8
    assert (labels[:20] == 0).all() and (labels[20 + 8 * (n_if - 1):] == 0).all()
    assert (labels[20:28] == 1).all()


# ----------------------------------------------------------------------------- batch metrics

def logit_unet():
    return smp.Unet(encoder_name='resnet18', encoder_weights=None, classes=9, activation=None).eval()


def frozen_pair():
    """A SAIL classifier and a Stage-I net with the same seg weights (what --fix_extractor --frozen_eval keeps)."""
    torch.manual_seed(0)
    model = tiny_sail().eval()
    teacher = logit_unet()
    teacher.load_state_dict(model.seg_model.state_dict())
    return model, teacher


def test_stage1_against_itself_is_perfect():
    torch.manual_seed(0)
    teacher = logit_unet()
    x = torch.randn(6, 3, 64, 64)
    gts = [None] * 6
    out = batch_metrics(teacher, teacher, None, x, gts, 9)
    assert out['logits'] is None
    dices = [m['dice_vs_stage1'] for m in out['per_image']]
    assert not all(np.isnan(dices))
    assert all(d == 1.0 for d in dices if not np.isnan(d))
    cka = aggregate_cka({k: [out['feat_t'][k]] for k in CKA_LAYERS}, {k: [out['feat_s'][k]] for k in CKA_LAYERS})
    assert set(cka) == set(CKA_COLS + DCKA_COLS) and all(v == pytest.approx(1.0, abs=1e-6) for v in cka.values())


def test_sail_frozen_is_perfect_and_perturbed_is_not():
    model, teacher = frozen_pair()
    x = torch.randn(6, 3, 64, 64)
    out = batch_metrics(teacher, model.seg_model, model, x, [None] * 6, 9)
    assert out['logits'].shape == (6, 2)
    assert len(model.seg_model.encoder._forward_hooks) == 0 and len(teacher.encoder._forward_hooks) == 0
    torch.testing.assert_close(out['logits'], model(x))                     # same logits as a plain forward
    assert torch.equal(out['pred_s'], out['pred_t'])
    assert all(m['dice_vs_stage1'] == 1.0 for m in out['per_image'])
    for k in CKA_LAYERS:
        torch.testing.assert_close(out['feat_s'][k], out['feat_t'][k])
        assert out['feat_t'][k].shape[0] == 6 and out['feat_t'][k].dim() == 2
    with torch.no_grad():
        for p in model.seg_model.parameters():
            p.add_(torch.randn_like(p) * 0.5 * (p.std() if p.numel() > 1 else 1.0))
    out = batch_metrics(teacher, model.seg_model, model, x, [None] * 6, 9)
    assert np.nanmean([m['dice_vs_stage1'] for m in out['per_image']]) < 1.0
    cka = aggregate_cka({k: [out['feat_t'][k]] for k in CKA_LAYERS}, {k: [out['feat_s'][k]] for k in CKA_LAYERS})
    assert all(cka[c] < 0.999 for c in CKA_COLS)


def test_gt_metrics_and_baseline():
    teacher = logit_unet()
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        pred = teacher(x).argmax(1).numpy()
    gts = [pred[0].astype(np.uint8), None]
    out = batch_metrics(teacher, teacher, None, x, gts, 9)
    assert out['per_image'][0]['layer_dice_gt'] == 1.0 and out['per_image'][0]['retina_dice_gt'] == 1.0
    assert 'retina_dice_gt' not in out['per_image'][1]
    base = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(3, 2))
    out = batch_metrics(teacher, None, base, x, [None, None], 9)
    assert out['logits'].shape == (2, 2) and out['per_image'] == [{}, {}] and out['pred_s'] is None


def test_row_dataset_gt_lines_up_with_input(tmp_path):
    """RowDataset: the GT from LayerLoader (public layout, <stem>.npy) lands on the same pixels as the image."""
    h, w, size = 300, 500, 512
    yy, xx = np.mgrid[0:h, 0:w]
    labels = ((yy * 13 // h + xx * 17 // w) % 2 * 7).astype(np.uint8)
    Image.fromarray(np.repeat((labels > 0)[..., None] * 200, 3, axis=2).astype(np.uint8)).save(tmp_path / 'a.png')
    np.save(tmp_path / 'a.npy', labels)
    rows = pd.DataFrame({'OCT': ['a.png'], 'class_idx': [1]})
    loader = LayerLoader(argparse.Namespace(thickness_dir=str(tmp_path), thickness_csv='', data_path='public.csv'))
    ds = RowDataset(rows, 'OCT', str(tmp_path), build_transform('test', argparse.Namespace(input_size=size)),
                    loader, size)
    x, label, i, gt, has_gt = ds[0]
    assert has_gt and label == 1 and i == 0 and gt.shape == (size, size)
    fg = (x[0] * 0.229 + 0.485).numpy() * 255.0 > 100
    assert ((gt.numpy() > 0) != fg).mean() < 0.002


# ----------------------------------------------------------------------------- end-to-end run (synthetic data)

N_IMG, H, W = 6, 80, 120


@pytest.fixture
def e6_env(tmp_path, monkeypatch):
    monkeypatch.setenv('WANDB_MODE', 'disabled')
    monkeypatch.setenv('WANDB_SILENT', 'true')
    img_dir, th_dir = tmp_path / 'img', tmp_path / 'th'
    img_dir.mkdir()
    th_dir.mkdir()
    rng = np.random.RandomState(0)
    rows = []
    for i in range(N_IMG * 2):
        name = f'img_{i}'
        Image.fromarray(rng.randint(0, 255, (H, W, 3), dtype=np.uint8)).save(img_dir / f'{name}.jpg')
        rows.append({'OCT': name, 'label': i % 2, 'split': 'val' if i < N_IMG else 'test'})
    csv = tmp_path / 'data.csv'                              # public layout: <thickness_dir>/<stem>.npy (H, W)
    pd.DataFrame(rows).to_csv(csv, index=False)
    return tmp_path, csv, img_dir, th_dir


def write_masks(th_dir, top_label):
    labels = np.zeros((H, W), dtype=np.uint8)
    for k in range(1, top_label + 1):
        labels[10 + 5 * k:15 + 5 * k] = k
    for i in range(N_IMG * 2):
        np.save(th_dir / f'img_{i}.npy', labels)


def e6_argv(tmp, csv, img_dir, th_dir, model_tag, variant, split, *extra):
    return ['--mode', 'run', '--model_tag', model_tag, '--variant_tag', variant, '--split', split,
            '--dataset_tag', 'DME', '--data_path', str(csv), '--img_dir', str(img_dir), '--thickness_dir', str(th_dir),
            '--seg_ckpt_path', 'stage1.pth', '--run_id', 'R', '--results_root', str(tmp), '--nb_classes', '2',
            '--disease_class', '1', '--batch_size', '4', '--num_workers', '0', '--device', 'cpu',
            '--input_size', '64', *extra]


SAIL_FLAGS = ['--model', 'SMP', '--finetune', 'stage1.pth', '--SMPMode', 'fuse', '--target_module', 'head',
              '--select_index', '-1', '--resume', 'sail.pth']


def patch_models(monkeypatch, model, teacher):
    monkeypatch.setattr(e6, 'load_stage1_unet', lambda path, classes=9: teacher)
    monkeypatch.setattr(e6, 'build_model', lambda args: (model, None, None, build_transform('test', args)))


def read_part(tmp, name):
    df = pd.read_csv(tmp / 'NCex' / 'E6' / 'R' / 'parts' / f'{name}.csv')
    assert list(df.columns) == CSV_COLUMNS and len(df) == 1
    return df.iloc[0]


def test_run_stage1_and_sail_frozen(e6_env, monkeypatch):
    tmp, csv, img_dir, th_dir = e6_env
    write_masks(th_dir, 8)
    model, teacher = frozen_pair()
    patch_models(monkeypatch, model, teacher)
    e6.main(e6_argv(tmp, csv, img_dir, th_dir, 'SAIL', 'stage1', 'test', *SAIL_FLAGS[:-2]))
    r = read_part(tmp, 'NCex_E6-SAIL-stage1-DME-test')
    assert np.isnan(r['auroc']) and np.isnan(r['acc'])
    assert r['dice_vs_stage1'] == 1.0 and r['cka_enc-2'] == pytest.approx(1.0) and r['cka_enc-1'] == pytest.approx(1.0)
    assert r['n_images'] == N_IMG and r['n_gt'] == N_IMG and r['resume'] == 'stage1.pth'
    assert np.isfinite(r['retina_dice_gt']) and np.isfinite(r['layer_dice_gt'])
    assert r['run'] == 'NCex_E6-SAIL-stage1-DME' and r['split_seed'] == 42 and r['seed'] == 0
    out = tmp / 'NCex' / 'E6' / 'R'
    assert (out / 'examples' / 'NCex_E6-SAIL-stage1-DME-test.png').exists()
    assert (out / 'configs' / 'NCex_E6-SAIL-stage1-DME-test.yaml').exists()
    assert not list(out.glob('ALERT_*'))

    e6.main(e6_argv(tmp, csv, img_dir, th_dir, 'SAIL', 'frozen', 'val', *SAIL_FLAGS, '--split_seed', '1952'))
    r = read_part(tmp, 'NCex_E6-SAIL-frozen-DME-s1952-val')
    assert r['run'] == 'NCex_E6-SAIL-frozen-DME-s1952' and base_name(r['run']) == 'NCex_E6-SAIL-frozen-DME'
    assert np.isfinite(r['auroc']) and 0 <= r['acc'] <= 1
    assert r['dice_vs_stage1'] == 1.0 and r['cka_enc-2'] == pytest.approx(1.0) and r['resume'] == 'sail.pth'
    assert not (out / 'examples' / 'NCex_E6-SAIL-frozen-DME-s1952-val.png').exists()   # examples: test split only


def test_run_cka_spans_batches(e6_env, monkeypatch):
    """batch_size 4 over 6 images: the CSV CKA equals CKA on features of all images computed in one batch."""
    tmp, csv, img_dir, th_dir = e6_env
    write_masks(th_dir, 8)
    model, teacher = frozen_pair()
    with torch.no_grad():
        for p in model.seg_model.encoder.parameters():
            p.add_(torch.randn_like(p) * 0.3 * (p.std() if p.numel() > 1 else 1.0))
    patch_models(monkeypatch, model, teacher)
    e6.main(e6_argv(tmp, csv, img_dir, th_dir, 'SAIL', 'segloss1', 'test', *SAIL_FLAGS))
    r = read_part(tmp, 'NCex_E6-SAIL-segloss1-DME-test')
    tf = build_transform('test', argparse.Namespace(input_size=64))
    names = pd.read_csv(csv).query("split == 'test'")['OCT']
    xb = torch.stack([tf(Image.open(img_dir / f'{n}.jpg').convert('RGB')) for n in names])
    assert xb.shape[0] == N_IMG > 4
    out = batch_metrics(teacher, model.seg_model, model, xb, [None] * N_IMG, 9)
    for k, col, dcol in zip(CKA_LAYERS, CKA_COLS, DCKA_COLS):
        assert r[col] == pytest.approx(linear_cka(out['feat_t'][k], out['feat_s'][k]), abs=1e-6)
        assert r[dcol] == pytest.approx(debiased_cka(out['feat_t'][k], out['feat_s'][k]), abs=1e-6)
    assert r['cka_enc-1'] < 0.999


def test_run_gt_label_mismatch_alerts(e6_env, monkeypatch):
    tmp, csv, img_dir, th_dir = e6_env
    write_masks(th_dir, 10)                                  # OCTExplorer-like 0..10 vs Stage I 0..8
    model, teacher = frozen_pair()
    patch_models(monkeypatch, model, teacher)
    e6.main(e6_argv(tmp, csv, img_dir, th_dir, 'SAIL', 'full', 'test', *SAIL_FLAGS, '--max_images', '4'))
    r = read_part(tmp, 'NCex_E6-SAIL-full-DME-test')
    assert np.isnan(r['layer_dice_gt']) and np.isfinite(r['retina_dice_gt']) and r['n_images'] == 4
    assert list((tmp / 'NCex' / 'E6' / 'R').glob('ALERT_*gt_labels.txt'))


def test_run_baseline_auroc_only(e6_env, monkeypatch):
    """Baselines need no --seg_ckpt_path and never load Stage I."""
    tmp, csv, img_dir, th_dir = e6_env
    base = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(3, 2)).eval()
    patch_models(monkeypatch, base, None)

    def no_stage1(*a, **k):
        raise AssertionError('Stage I loaded for a baseline')
    monkeypatch.setattr(e6, 'load_stage1_unet', no_stage1)
    argv = e6_argv(tmp, csv, img_dir, th_dir, 'ResNet-50', 'frozen', 'test', '--model', 'resnet-50',
                   '--finetune', 'microsoft/resnet-50', '--resume', 'r.pth', '--seed', '7')
    i = argv.index('--seg_ckpt_path')
    del argv[i:i + 2]
    e6.main(argv)
    r = read_part(tmp, 'NCex_E6-ResNet-50-frozen-DME-seed7-test')
    assert np.isfinite(r['auroc']) and np.isfinite(r['acc']) and r['n_gt'] == 0
    assert all(np.isnan(r[c]) for c in ['retina_dice_gt', 'layer_dice_gt', 'dice_vs_stage1'] + CKA_COLS + DCKA_COLS)


def test_run_seg_variants_need_seg_ckpt(e6_env):
    tmp, csv, img_dir, th_dir = e6_env
    argv = e6_argv(tmp, csv, img_dir, th_dir, 'SAIL', 'stage1', 'test', *SAIL_FLAGS[:-2])
    i = argv.index('--seg_ckpt_path')
    del argv[i:i + 2]
    with pytest.raises(ValueError, match='seg_ckpt_path'):
        e6.main(argv)


def test_parser_accepts_task9_command():
    """The NCex_E6_eval.sh metrics command (Task 9) with the SAIL eval flags of NCex_sbatch_common.sh."""
    sail = ('--model SMP --finetune S.pth --input_size 512 --SMPMode fuse --smp_fuse_mode weighted_sum --smp_alpha 0.5 '
            '--smp_size_match decoder_to_encoder --fusion_dim 9 --align pre --enc_idx -2 --dec_idx -1 '
            '--smp_classifier conv --seg_mask --smp_learnable_alpha --target_module head --select_index -1').split()
    common = ('--run_id R --results_root /r --modality OCT --nb_classes 2 --disease_class 1 --batch_size 8 '
              '--num_workers 8 --img_dir /i --thickness_dir /t --thickness_csv /t.csv --seg_ckpt_path S.pth '
              '--split_seed 1952').split()
    args = e6.get_args_parser().parse_args(['--mode', 'run', '--model_tag', 'SAIL', '--variant_tag', 'segloss0.3',
                                            '--split', 'val', '--dataset_tag', 'D', '--data_path', 'd.csv', *sail,
                                            '--resume', 'c.pth', *common])
    assert args.split == 'val' and args.split_seed == 1952 and args.seg_mask and args.input_size == 512
    assert args.seg_ckpt_path == 'S.pth' and args.keep_dice == 0.95 and args.seg_classes == 9
    base = e6.get_args_parser().parse_args(['--mode', 'merge', '--model', 'resnet-50', '--finetune',
                                            'microsoft/resnet-50', '--input_size', '224', *common[:-2], '--seed', '7'])
    assert base.mode == 'merge' and base.seed == 7


# ----------------------------------------------------------------------------- merge / select / aggregate

def part_row(model, variant, split, auroc, dice_s1, suffix='', split_seed=42, seed=0, **kw):
    row = {c: np.nan for c in CSV_COLUMNS}
    row.update(model=model, variant=variant, dataset='DME', split=split, split_seed=split_seed, seed=seed,
               run=f'NCex_E6-{model}-{variant}-DME{suffix}', auroc=auroc, acc=0.8, dice_vs_stage1=dice_s1,
               n_images=10, n_gt=10, resume='c.pth', **kw)
    return row


def write_parts(tmp, rows):
    parts = tmp / 'NCex' / 'E6' / 'R' / 'parts'
    parts.mkdir(parents=True, exist_ok=True)
    for r in rows:
        pd.DataFrame([r], columns=CSV_COLUMNS).to_csv(parts / f'{r["run"]}-{r["split"]}.csv', index=False)
    return parts.parent


def common_argv(tmp, mode, *extra):
    return ['--mode', mode, '--run_id', 'R', '--results_root', str(tmp), *extra]


GRID = [part_row('SAIL', 'stage1', 'val', np.nan, 1.0), part_row('SAIL', 'full', 'val', 0.93, 0.6),
        part_row('SAIL', 'frozen', 'val', 0.85, 1.0), part_row('SAIL', 'segloss0.1', 'val', 0.92, 0.90),
        part_row('SAIL', 'segloss1', 'val', 0.90, 0.96), part_row('SAIL', 'segloss10', 'val', 0.86, 0.99),
        # not part of the grid: other seed, test split, baseline
        part_row('SAIL', 'segloss0.1', 'val', 0.99, 0.99, suffix='-s1952', split_seed=1952),
        part_row('SAIL', 'segloss1', 'test', 0.99, 0.99), part_row('ResNet-50', 'frozen', 'val', 0.99, np.nan)]


def test_merge_select(tmp_path, monkeypatch):
    monkeypatch.setenv('WANDB_MODE', 'disabled')
    out = write_parts(tmp_path, GRID)
    (out / 'configs').mkdir()
    (out / 'configs' / 'a.yaml').write_text('name: a\n')
    df = e6.main(common_argv(tmp_path, 'merge'))
    assert len(df) == len(GRID) and list(df.columns) == CSV_COLUMNS
    assert (out / 'anatomy.csv').exists() and (out / 'config.yaml').exists()

    lam, fallback = e6.main(common_argv(tmp_path, 'select'))
    assert (lam, fallback) == ('1', False)
    text = (out / 'selected_lambda.txt').read_text()
    assert text.strip() == '1' and LAMBDA_RE.match(text.strip()) and text.strip() != '0'
    grid = pd.read_csv(out / 'lambda_grid.csv', dtype={'lam': str})
    assert grid['variant'].tolist() == ['full', 'segloss0.1', 'segloss1', 'segloss10', 'frozen', 'stage1']
    assert grid['selected'].tolist() == [False, False, True, False, False, False]
    assert not list(out.glob('ALERT_*'))

    e6.main(common_argv(tmp_path, 'select', '--keep_dice', '0.995'))           # fallback path
    assert (out / 'selected_lambda.txt').read_text().strip() == '10'
    assert (out / 'ALERT_E6_lambda_fallback.txt').exists()


def test_select_tolerates_nan_rows(tmp_path, monkeypatch):
    monkeypatch.setenv('WANDB_MODE', 'disabled')
    rows = [part_row('SAIL', 'segloss0.3', 'val', np.nan, np.nan), part_row('SAIL', 'segloss3', 'val', 0.8, 0.97),
            part_row('SAIL', 'full', 'val', 0.9, np.nan)]
    write_parts(tmp_path, rows)
    e6.main(common_argv(tmp_path, 'merge'))
    assert e6.main(common_argv(tmp_path, 'select')) == ('3', False)


def test_select_requires_merge(tmp_path, monkeypatch):
    monkeypatch.setenv('WANDB_MODE', 'disabled')
    with pytest.raises(FileNotFoundError):
        e6.main(common_argv(tmp_path, 'select'))


def test_lambda_grid_original_seed_only():
    df = pd.DataFrame(GRID)
    grid = lambda_grid(df, 'SAIL')
    assert len(grid) == 6 and (grid['split_seed'] == 42).all() and (grid['split'] == 'val').all()
    assert grid.loc[grid['variant'] == 'segloss0.1', 'auroc'].item() == 0.92     # not the -s1952 replicate
    dup = pd.DataFrame(GRID + [part_row('SAIL', 'full', 'val', 0.5, 0.5)])
    with pytest.raises(ValueError):
        lambda_grid(dup, 'SAIL')


def test_aggregate(tmp_path, monkeypatch):
    monkeypatch.setenv('WANDB_MODE', 'disabled')
    rows = [part_row('SAIL', 'full', 'test', 0.90, 0.6), part_row('SAIL', 'full', 'test', 0.92, 0.7, '-s1952', 1952),
            part_row('SAIL', 'full', 'test', 0.94, 0.8, '-s5235', 5235),
            part_row('SAIL', 'stage1', 'test', np.nan, 1.0),
            part_row('SAIL', 'stage1', 'test', np.nan, 1.0, '-s1952', 1952),
            part_row('ViT-B16', 'frozen', 'test', 0.8, np.nan, '-seed7', seed=7),
            part_row('SAIL', 'full', 'val', 0.1, 0.1, '-s1952', 1952)]        # val: ignored
    out = write_parts(tmp_path, rows)
    e6.main(common_argv(tmp_path, 'merge'))
    s = e6.main(common_argv(tmp_path, 'aggregate')).set_index('group')
    assert (out / 'anatomy_multiseed.csv').exists()
    full = s.loc['NCex_E6-SAIL-full-DME']
    assert full['n'] == 3 and full['auroc_mean'] == pytest.approx(0.92) and full['auroc_sd'] == pytest.approx(0.02)
    assert full['dice_vs_stage1_mean'] == pytest.approx(0.7) and full['replicates'] == '1952/0 42/0 5235/0'
    assert full['auroc_n'] == 3 and full['cka_enc-1_n'] == 0
    st = s.loc['NCex_E6-SAIL-stage1-DME']
    assert st['n'] == 2 and np.isnan(st['auroc_mean']) and st['dice_vs_stage1_mean'] == 1.0
    assert st['auroc_n'] == 0 and st['dice_vs_stage1_n'] == 2                  # NaN replicates are visible
    cols = list(s.columns)
    assert cols[cols.index('auroc_sd') + 1] == 'auroc_n' and 'dcka_enc-1_mean' in cols
    vit = s.loc['NCex_E6-ViT-B16-frozen-DME']
    assert vit['n'] == 1 and np.isnan(vit['auroc_sd']) and vit['variant'] == 'frozen'
    pd.testing.assert_frame_equal(aggregate_seeds(pd.read_csv(out / 'anatomy.csv')).set_index('group'), s)
