"""Regression checks for the two graph attention stages (section 3.2.4)."""
import pytest
import torch

from models.AdaGEM import GATLayer, ModifiedMutualModule
from models.AdaMMKD import AdaMMKD


def test_directed_threshold_and_symmetric_blocks():
    sim = torch.tensor([[[0.8, 0.9, 0.2], [0.1, 1., 0.9], [0.1, 1., 0.0]]])
    adj = ModifiedMutualModule.generate_adjacency(sim, 0.8)
    expected = torch.tensor([[[0., 1., 0.], [0., 1., 1.], [0., 1., 0.]]])
    torch.testing.assert_close(adj, expected)
    joint = ModifiedMutualModule.generate_unified_adjacency(adj)
    # Symmetrizing the paper's block matrix gives A' in all four blocks.
    torch.testing.assert_close(joint, ((expected + expected.mT) / 2).repeat(1, 2, 2))


def test_attention_excludes_non_neighbors_and_has_finite_gradients():
    gat = GATLayer(1, 1, num_heads=1)
    with torch.no_grad():
        for layer in (gat.attn_layers[0], gat.output_proj):
            layer.weight.fill_(1)
            layer.bias.zero_()
        gat.output_proj.bias.fill_(1)
    x = torch.tensor([[[0., 3., 99.]]], requires_grad=True)
    adj = torch.tensor([[[1., .5, 0.], [1., 0., 0.], [0., 0., 0.]]])
    result = gat(x, adj)
    # Row 0 has equal logits, with prior weights 1 and 1/2. Row 2 is isolated.
    torch.testing.assert_close(result, torch.tensor([[[2., 1., 0.]]]))
    result.sum().backward()
    assert x.grad[0, 0, 2] == 0
    assert x.grad[0, 0, 1] > 0
    assert all(torch.isfinite(p.grad).all() for p in gat.parameters())
    torch.testing.assert_close(gat(x, torch.zeros_like(adj)), torch.zeros_like(result))


def test_two_stage_graph_order():
    block = ModifiedMutualModule(3, out_dim=3).eval()
    general = torch.eye(3).unsqueeze(0)
    combination = general.roll(1, dims=2)
    assignment = torch.ones(1, 3, 1) / 3
    features = torch.ones(1, 3, 1, 1, 1)
    seen = []
    handle = block.gat.register_forward_pre_hook(lambda _, args: seen.append(args))
    try:
        block(general, combination, assignment, assignment, features, features)
    finally:
        handle.remove()
    assert len(seen) == 3
    torch.testing.assert_close(seen[0][0], general)
    torch.testing.assert_close(seen[1][0], combination)
    expected = (general.mT @ combination > .8).float()
    for _, adj in seen[:2]:
        torch.testing.assert_close(adj, expected)
    torch.testing.assert_close(seen[2][1], block.generate_unified_adjacency(expected))


@torch.no_grad()
def test_threshold_sweep_on_controlled_node_features():
    # A synthetic fixture supplies known cosines. The production similarity,
    # graph construction, attention, reprojection and decoder are unmodified.
    torch.manual_seed(7)
    net = AdaMMKD((16, 16, 16), in_channels=4, out_channels=4, init_channels=16).eval()
    x = torch.randn(1, 4, 16, 16, 16)
    x[:, 1:] = 0
    assert net.adagem.mdf.graph_threshold == 0.8
    with pytest.raises(ValueError):
        net.set_graph_threshold(float("nan"))

    def fixture(module, args):
        basis = torch.eye(128)
        cos = torch.tensor([.2, .35, .45, .55, .65, .75, .85, .95])[:, None]
        g = basis[:8]
        c = cos * g + (1 - cos.square()).sqrt() * basis[8:16]
        return g.T.unsqueeze(0), c.T.unsqueeze(0), *args[2:]

    handle = net.adagem.mdf.register_forward_pre_hook(fixture)
    missing, full = [], []
    try:
        for tau in (.3, .5, .7, .8, .9):
            net.set_graph_threshold(tau)
            missing.append(net(x, [1, 0, 0, 0])[0])
            full.append(net(x, [1, 1, 1, 1])[0])
    finally:
        handle.remove()
    for i, value in enumerate(missing):
        assert torch.isfinite(value).all()
        assert all(not torch.equal(value, other) for other in missing[:i])
        assert torch.equal(full[0], full[i])
