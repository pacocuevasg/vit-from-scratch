import numpy as np
import pytest

import gradcheck
from vit import Adam, ViT, cross_entropy


def tiny(**kw):
    return ViT(img=14, patch=7, dim=16, depth=2, n_heads=2, mlp_hidden=24,
               n_classes=5, seed=1, dtype=np.float64, **kw)


def test_all_gradients_match_finite_differences():
    gradcheck.main()  # raises SystemExit if any gradient is wrong


def test_output_shape():
    assert tiny().forward(np.zeros((3, 14, 14))).shape == (3, 5)


def test_default_parameter_count_matches_readme():
    assert ViT().n_params() == 105_546


@pytest.mark.parametrize("mode", ["learned", "uniform"])
def test_attention_rows_sum_to_one(mode):
    model = tiny(attn_mode=mode)
    model.forward(np.random.default_rng(0).normal(size=(2, 14, 14)))
    for block in model.blocks:
        np.testing.assert_allclose(block.attn.attention().sum(axis=-1), 1.0)


def test_patchify_keeps_each_patch_together():
    x = np.arange(14 * 14, dtype=float).reshape(1, 14, 14)
    np.testing.assert_array_equal(tiny().patchify(x)[0, 1], x[0, :7, 7:].ravel())


def test_can_overfit_a_small_batch():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=(8, 14, 14)), rng.integers(0, 5, 8)
    model = tiny()
    opt = Adam(model.params(), lr=3e-3)
    for _ in range(150):
        opt.zero_grad()
        _, d = cross_entropy(model.forward(x), y)
        model.backward(d)
        opt.step()
    assert model.accuracy(x, y) == 1.0
