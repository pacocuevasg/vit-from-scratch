"""Attention rollout: what does the trained ViT actually look at?

Loads the weights saved by train.py (or trains briefly if absent),
computes attention rollout (Abnar & Zuidema, 2020) from the CLS token
through all blocks, and overlays the resulting patch relevances on the
input digits.
"""

import os

import numpy as np

from data import load_mnist
from vit import ViT


def load_or_train():
    model = ViT(seed=0)
    if os.path.exists("vit_weights.npz"):
        saved = np.load("vit_weights.npz")
        for p, key in zip(model.params(), saved.files):
            p.v[...] = saved[key]
        print("loaded vit_weights.npz")
    else:
        from train import train
        print("no saved weights; training a quick model (a few minutes)...")
        Xtr, ytr, Xte, yte = load_mnist()
        train(model, Xtr, ytr, Xte, yte, seed=0)
    return model


def attention_rollout(model, x):
    """Returns (B, n_patches) relevance of each patch for the CLS token."""
    model.forward(x)
    rollout = None
    for blk in model.blocks:
        A = blk.attn.attention().mean(axis=1)          # (B, T, T) — head-avg
        T = A.shape[-1]
        A = 0.5 * A + 0.5 * np.eye(T)                  # residual connection
        A = A / A.sum(axis=-1, keepdims=True)
        rollout = A if rollout is None else A @ rollout
    return rollout[:, 0, 1:]                           # CLS row, patch tokens


def main():
    model = load_or_train()
    _, _, Xte, yte = load_mnist()
    picks = []
    for digit in range(8):                             # one sample per digit 0-7
        picks.append(np.flatnonzero(yte == digit)[0])
    x = Xte[picks]

    rel = attention_rollout(model, x)                  # (8, 16)
    preds = model.predict(x)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_side = model.img // model.patch
    fig, axes = plt.subplots(2, 8, figsize=(13, 3.6))
    for i in range(8):
        axes[0, i].imshow(x[i], cmap="gray")
        axes[0, i].set_title(f"pred: {preds[i]}", fontsize=9)
        heat = rel[i].reshape(n_side, n_side)
        heat = np.kron(heat, np.ones((model.patch, model.patch)))
        axes[1, i].imshow(x[i], cmap="gray")
        axes[1, i].imshow(heat, cmap="inferno", alpha=0.55)
        for ax_ in (axes[0, i], axes[1, i]):
            ax_.set_xticks([])
            ax_.set_yticks([])
    axes[0, 0].set_ylabel("input", fontsize=9)
    axes[1, 0].set_ylabel("attention\nrollout", fontsize=9)
    fig.suptitle("Where the CLS token looks (attention rollout through all blocks)")
    fig.tight_layout()
    fig.savefig("attention.png", dpi=150)
    print("wrote attention.png")


if __name__ == "__main__":
    main()
