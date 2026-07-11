"""Numerical verification of every hand-written gradient in vit.py.

For a tiny float64 ViT, compare the analytic gradient of the loss with
central finite differences, parameter by parameter. If any relative
error exceeds 1e-5, the backward pass is wrong and nothing should train.

This is the contract that separates 'I wrote backprop' from 'I wrote
backprop and can prove it'.
"""

import numpy as np

from vit import ViT, cross_entropy

EPS = 1e-6
TOL = 1e-5
SAMPLES_PER_PARAM = 12          # random entries checked per tensor


def loss_of(model, x, y):
    logits = model.forward(x)
    loss, _ = cross_entropy(logits, y)
    return loss


def main():
    rng = np.random.default_rng(0)
    model = ViT(img=14, patch=7, dim=16, depth=2, n_heads=2, mlp_hidden=24,
                n_classes=5, seed=1, dtype=np.float64)
    x = rng.normal(0, 1, (3, 14, 14))
    y = np.array([0, 3, 4])

    # analytic gradients
    logits = model.forward(x)
    _, dlogits = cross_entropy(logits, y)
    model.backward(dlogits)

    names = ["embed.W", "embed.b", "cls", "pos"]
    for i in range(len(model.blocks)):
        names += [f"blk{i}.{n}" for n in
                  ["ln1.g", "ln1.b", "qkv.W", "qkv.b", "proj.W", "proj.b",
                   "ln2.g", "ln2.b", "fc1.W", "fc1.b", "fc2.W", "fc2.b"]]
    names += ["ln_f.g", "ln_f.b", "head.W", "head.b"]

    # Pass criterion per entry: |num - ana| < 1e-8 (absolute) OR the
    # relative error < TOL. The absolute floor matters because some true
    # gradients are exactly ~0 — notably the K bias: adding a constant c
    # to every key shifts row i's logits by the constant q_i·c, and
    # softmax is invariant to row-constant shifts, so dL/d(k_bias) ≡ 0.
    # There, finite differences return pure cancellation noise (~1e-10)
    # and any purely relative comparison is meaningless. The gradient
    # check surfaced that property, not a bug.
    print(f"{'parameter':<12}{'shape':>14}{'max |Δ|':>12}{'max rel err':>13}   verdict")
    failed = False
    for name, p in zip(names, model.params()):
        flat_idx = rng.choice(p.v.size, size=min(SAMPLES_PER_PARAM, p.v.size),
                              replace=False)
        max_diff, max_rel, ok = 0.0, 0.0, True
        for fi in flat_idx:
            idx = np.unravel_index(fi, p.v.shape)
            orig = p.v[idx]
            p.v[idx] = orig + EPS
            lp = loss_of(model, x, y)
            p.v[idx] = orig - EPS
            lm = loss_of(model, x, y)
            p.v[idx] = orig
            num = (lp - lm) / (2 * EPS)
            ana = p.g[idx]
            diff = abs(num - ana)
            rel = diff / max(abs(num), abs(ana), 1e-12)
            max_diff = max(max_diff, diff)
            max_rel = max(max_rel, rel)
            if diff >= 1e-8 and rel >= TOL:
                ok = False
        failed |= not ok
        print(f"{name:<12}{str(p.v.shape):>14}{max_diff:>12.1e}{max_rel:>13.1e}   "
              f"{'ok' if ok else 'FAIL'}")

    print("-" * 56)
    if not failed:
        print(f"ALL GRADIENTS VERIFIED (|Δ| < 1e-8 or rel err < {TOL})")
    else:
        raise SystemExit("GRADIENT CHECK FAILED")


if __name__ == "__main__":
    main()
