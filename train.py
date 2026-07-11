"""Training loop + the comparison experiment.

Three models, three seeds each, identical data and budget:
  - ViT (learned attention)
  - ViT (uniform attention) — ablation: every token attends equally to
    every token; is *learned* attention doing work, or is generic token
    mixing enough?
  - MLP baseline with a comparable parameter count

Usage:
    python train.py            # full comparison (3 models x 3 seeds)
    python train.py --quick    # 1 seed each, fast smoke test
"""

import argparse
import json
import time

import numpy as np

from data import load_mnist
from vit import Adam, Linear, ViT, cross_entropy, gelu, gelu_grad

EPOCHS = 20
BATCH = 128
LR = 1e-3


class MLPBaseline:
    """784 -> 128 -> 10 with GELU: ~102K params, comparable to the ViT."""

    def __init__(self, seed=0, hidden=128, n_classes=10):
        rng = np.random.default_rng(seed)
        self.fc1 = Linear(784, hidden, rng)
        self.fc2 = Linear(hidden, n_classes, rng)

    def forward(self, x):
        self._h = self.fc1.forward(x.reshape(x.shape[0], -1).astype(np.float32))
        a, self._t = gelu(self._h)
        return self.fc2.forward(a)

    def backward(self, dlogits):
        da = self.fc2.backward(dlogits)
        self.fc1.backward(da * gelu_grad(self._h, self._t))

    def params(self):
        return self.fc1.params() + self.fc2.params()

    def n_params(self):
        return sum(p.v.size for p in self.params())

    def predict(self, x, batch=512):
        return np.concatenate([self.forward(x[i:i + batch]).argmax(axis=1)
                               for i in range(0, len(x), batch)])

    def accuracy(self, x, y):
        return float((self.predict(x) == y).mean())


def train(model, Xtr, ytr, Xte, yte, epochs=EPOCHS, batch=BATCH, lr=LR, seed=0,
          verbose=False):
    rng = np.random.default_rng(seed)
    opt = Adam(model.params(), lr=lr)
    curve = []
    for epoch in range(epochs):
        idx = rng.permutation(len(Xtr))
        for start in range(0, len(Xtr), batch):
            sl = idx[start:start + batch]
            logits = model.forward(Xtr[sl])
            _, dlogits = cross_entropy(logits, ytr[sl])
            opt.zero_grad()
            model.backward(dlogits)
            opt.step()
        curve.append(model.accuracy(Xte, yte))
        if verbose:
            print(f"    epoch {epoch + 1:>2}: test acc {curve[-1]:.4f}")
    return curve


def build(kind, seed):
    if kind == "vit":
        return ViT(seed=seed, attn_mode="learned")
    if kind == "vit-uniform":
        return ViT(seed=seed, attn_mode="uniform")
    return MLPBaseline(seed=seed)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    seeds = [0] if args.quick else [0, 1, 2]

    Xtr, ytr, Xte, yte = load_mnist()
    print(f"data: {len(Xtr)} train / {len(Xte)} test\n")

    results = {}
    for kind in ("vit", "vit-uniform", "mlp"):
        accs, curves = [], []
        for seed in seeds:
            model = build(kind, seed)
            t0 = time.time()
            curve = train(model, Xtr, ytr, Xte, yte, seed=seed)
            accs.append(curve[-1])
            curves.append(curve)
            print(f"{kind:<12} seed {seed}: acc {curve[-1]:.4f} "
                  f"({model.n_params():,} params, {time.time() - t0:.0f}s)")
            if kind == "vit" and seed == 0:
                np.savez("vit_weights.npz",
                         *[p.v for p in model.params()])
        results[kind] = {"accs": accs, "curves": curves,
                         "n_params": model.n_params()}

    print(f"\n{'model':<14}{'params':>10}{'test acc (mean ± std over ' + str(len(seeds)) + ' seeds)':>40}")
    for kind, r in results.items():
        a = np.array(r["accs"])
        print(f"{kind:<14}{r['n_params']:>10,}{a.mean():>32.4f} ± {a.std():.4f}")

    # --- data-scaling mini-study: does the ViT-MLP gap narrow with data? ---
    scaling = {}
    if not args.quick:
        print("\ndata scaling (seed 0):")
        for n in (2000, 6000, 12000):
            row = {}
            for kind in ("vit", "mlp"):
                model = build(kind, 0)
                curve = train(model, Xtr[:n], ytr[:n], Xte, yte, seed=0)
                row[kind] = curve[-1]
            row["gap"] = row["mlp"] - row["vit"]
            scaling[n] = row
            print(f"  n={n:>6}: vit {row['vit']:.4f}  mlp {row['mlp']:.4f}  gap {row['gap']:+.4f}")

    with open("results.json", "w") as f:
        json.dump({"main": results, "scaling": scaling}, f)

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        colors = {"vit": "#2e74b5", "vit-uniform": "#e08214", "mlp": "#999999"}
        fig, ax = plt.subplots(figsize=(6.5, 4))
        for kind, r in results.items():
            cs = np.array(r["curves"])
            x = np.arange(1, cs.shape[1] + 1)
            ax.plot(x, cs.mean(axis=0), label=f"{kind} ({r['n_params']:,} params)",
                    color=colors[kind])
            ax.fill_between(x, cs.min(axis=0), cs.max(axis=0),
                            color=colors[kind], alpha=0.15)
        ax.set_xlabel("epoch")
        ax.set_ylabel("test accuracy")
        ax.set_title(f"MNIST ({len(Xtr):,} train samples), "
                     f"{len(seeds)} seed(s), shaded = min-max")
        ax.legend(loc="lower right")
        ax.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig("curves.png", dpi=150)
        print("\nwrote curves.png, results.json, vit_weights.npz")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
