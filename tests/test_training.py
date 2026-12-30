"""Regression checks for AdaMM graph layout, BBDM and the training protocol."""
from itertools import product
import numpy as np
import pytest
import torch

from data import Brats2018_divide, split_paths
from eval import MASKS, evaluate_with_graph_stats
from losses import gs_matrices, get_GS_loss, joint_loss
from models import build_AdaMMKD
from models.AdaGEM import GraphNet3D, ModifiedMutualModule
from models.discriminator import get_style_discriminator
from train_adamm_divide import train_step


def test_node_channels_preserve_anchor_identity():
    graph = GraphNet3D(3, 4)
    image = torch.randn(2, 4, 2, 2, 2)
    nodes, assignment = graph(image)
    residual = ((image.flatten(2).transpose(1, 2)[:, None] - graph.anchor[None, :, None])
                / graph.sigma.sigmoid()[None, :, None])
    pooled = (residual * assignment[..., None]).sum(2) / (assignment.sum(2, keepdim=True) + 1e-9)
    normal = torch.nn.functional.normalize(pooled, dim=2)
    expected = torch.nn.functional.normalize(normal.flatten(1), dim=1).reshape_as(normal)
    torch.testing.assert_close(nodes.transpose(1, 2), expected)


def test_gsme_preserves_cases_and_cross_layer_order():
    enc, mid, dec = [torch.randn(2, k, 2, 3, 4) for k in (4, 4, 2)]
    full = (enc, mid, dec)
    miss = (enc, mid, -dec)
    for matrix, (a, b) in zip(gs_matrices(full), ((enc, dec), (enc, mid), (dec, mid))):
        for i in (0, 1):
            torch.testing.assert_close(matrix[i], a[i].flatten(1) @ b[i].flatten(1).T / 24)
    loss = get_GS_loss(full, miss)
    assert loss > 0
    per_case = [get_GS_loss(tuple(x[i:i+1] for x in full), tuple(x[i:i+1] for x in miss))
                for i in (0, 1)]
    torch.testing.assert_close(loss, torch.stack(per_case).mean())
    with pytest.raises(ValueError):
        get_GS_loss(torch.cat(full, dim=1), miss)


def test_isolated_nodes_can_retain_a_gradient_without_new_cross_edges():
    block = ModifiedMutualModule(4)
    adj = torch.tensor([[[0., .5], [0., 0.]]])
    torch.testing.assert_close(block.attention_edges(adj), adj)
    block.isolated_node_policy = 'self'
    torch.testing.assert_close(block.attention_edges(adj), torch.tensor([[[0., .5], [0., 1.]]]))
    empty = torch.zeros_like(adj)
    out = block.gat(torch.randn(1, 4, 2), block.attention_edges(empty))
    out.square().sum().backward()
    assert block.gat.attn_layers[0].weight.grad.abs().sum() > 0


def test_data_ranges_and_disjoint_splits(tmp_path):
    ds = Brats2018_divide([], (8, 8, 8), [])
    grid = np.arange(512).reshape(1, 8, 8, 8)
    for crop in (ds.center_crop, ds.random_crop):
        a, b = crop(grid, grid)
        np.testing.assert_array_equal(a, grid)
        np.testing.assert_array_equal(a, b)
        a, b = crop(grid[..., :5], grid[..., :5])
        assert a.shape == grid.shape
        np.testing.assert_array_equal(a, b)
    assert (ds.normlize(np.ones_like(grid)) == 0).all()
    for split in ('val', 'test'):
        (tmp_path / split / 'BraTS-copy').mkdir(parents=True)
    with pytest.raises(ValueError, match='Overlapping'):
        split_paths(dict(path_to_data=tmp_path, dataset='brats'), 'val')


def test_distillation_receives_post_graph_and_first_decoder_projection():
    teacher, student = build_AdaMMKD((16, 16, 16))
    teacher.eval()
    student.eval()
    seen = {}
    def record(module, args, output):
        seen['graph'] = output
    h = student.adagem.register_forward_hook(record)
    x = torch.rand(1, 4, 16, 16, 16)
    try:
        with torch.no_grad():
            full = teacher(x, distill=True)
            miss = student(x * x.new_tensor([1,0,0,0]).view(1,4,1,1,1), [1,0,0,0], distill=True)
            assert miss[1] is seen['graph']
            torch.testing.assert_close(miss[3][2], student.up4conva(miss[1]))
            for weights in [(1,1,1), (.5,1,1), (1,.5,1), (1,1,.5)]:
                terms = joint_loss(full, miss, torch.ones_like(full[0]), torch.ones_like(full[5]),
                                   torch.tensor(.2), weights)
                expected = sum(w * terms[key] for w, key in zip(weights, ('mse','bbdm','lgrm')))
                torch.testing.assert_close(terms['total'], expected)
    finally:
        h.remove()


def test_actual_training_step_and_eval_mode():
    torch.manual_seed(7)
    teacher, student = build_AdaMMKD((16, 16, 16))
    disc = get_style_discriminator(128, ndf=4)
    opt = torch.optim.Adam([*teacher.parameters(), *student.parameters()], lr=.0001)
    opt_d = torch.optim.Adam(disc.parameters(), lr=.0001)
    student.set_isolated_node_policy('self')
    x = torch.rand(1, 4, 16, 16, 16)
    batch = (x, (x > .5).float(), torch.ones(1, 3))
    cfg = dict(loss_weights=[1,1,1], style_weight=1., adversarial_weight=.0002)
    stats = train_step(teacher, student, disc, opt, opt_d, batch, '1000', cfg)
    assert all(np.isfinite(v) for v in stats.values())
    assert stats['gsme'] > 0
    assert student.adagem.mdf.gat.attn_layers[0].weight.grad.abs().sum() > 0
    assert set(MASKS) == {''.join(c) for c in product('01', repeat=4)} - {'0000'}
    assert MASKS[13] == '0111'
    rows, diagnostics = evaluate_with_graph_stats(student, [batch], ['0111', '1111'], 'cpu',
                                                 ['flair', 't1', 't1ce', 't2'])
    assert not student.training and rows[0]['modalities'] == 't1+t1ce+t2'
    assert [s['graphs'] for s in diagnostics] == [1, 0]


def test_rotate_and_flip_preserve_alignment():
    grid = np.arange(512, dtype=np.float32).reshape(8, 8, 8)
    ds = Brats2018_divide([], (8, 8, 8), [], train=True)
    x, y = ds.aug_sample([grid] * 4, grid)
    np.testing.assert_array_equal(x[0], y[0])


def test_residual_paths_match_eq14_with_empty_graph():
    block = ModifiedMutualModule(4, out_dim=4).eval()
    block.graph_threshold = 1.0
    general, combo = torch.randn(2, 4, 3), torch.randn(2, 4, 3)
    assign = torch.ones(2, 3, 8) / 3
    g, c = torch.rand(2, 4, 2, 2, 2), torch.rand(2, 4, 2, 2, 2)
    actual = block(general, combo, assign, assign, g, c)
    expected = block.pred(block.conv1(torch.zeros_like(g)) + block.conv0(g + c))
    torch.testing.assert_close(actual, expected)


def test_configuration_shapes_and_modality_labels():
    from eval import load_config
    from inspect import signature
    from pathlib import Path
    configs = Path(__file__).resolve().parents[1] / 'configs'
    assert signature(build_AdaMMKD).parameters['inp_shape'].default == (160, 192, 128)
    for filename in ('brats', 'brats2018', 'fets', 'ft'):
        cfg = load_config(configs / (filename + '.yml'))
        assert cfg['inputshape'] == [160, 192, 128]
        assert cfg['loss_weights'] == [1., 1., 1.]
        assert cfg['graph_threshold'] == .8
