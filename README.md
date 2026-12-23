# ViT from Scratch

[![tests](https://github.com/pacocuevasg/vit-from-scratch/actions/workflows/tests.yml/badge.svg)](https://github.com/pacocuevasg/vit-from-scratch/actions/workflows/tests.yml)

**A complete Vision Transformer in NumPy — every gradient hand-written and numerically verified — plus an honest study of when attention earns its keep.**

No PyTorch, no autograd. Patch embedding, CLS token, learned positional embeddings, pre-norm multi-head self-attention, GELU MLPs, LayerNorm, and Adam: all implemented explicitly in [`vit.py`](vit.py), with the backward pass of every module written by hand. Which raises the obvious question — *how do you know hand-written backprop is right?* You prove it.

## 1. Verified gradients, not vibes

[`gradcheck.py`](gradcheck.py) compares every analytic gradient against central finite differences on a float64 model, parameter tensor by parameter tensor:

```
parameter            shape     max |Δ|  max rel err   verdict
embed.W           (49, 16)     3.1e-10      2.9e-08   ok
cls             (1, 1, 16)     6.7e-09      7.5e-09   ok
blk0.qkv.W        (16, 48)     5.8e-10      9.6e-07   ok
blk0.qkv.b           (48,)     4.9e-10      1.0e+00   ok   <- see below
...                                                   ok
ALL GRADIENTS VERIFIED (|Δ| < 1e-8 or rel err < 1e-05)
```

The check needs a combined absolute/relative criterion — and the reason is a real property of attention it surfaced: **the K bias is a null direction.** Adding a constant `c` to every key shifts row *i*'s attention logits by the constant `q_i·c`, and softmax is invariant to row-constant shifts, so `dL/d(k_bias) ≡ 0`. Finite differences there return pure cancellation noise, and a purely relative comparison would flag a "bug" that is actually theory. (This is one reason production implementations often set `bias=False` on QK projections.)

## 2. Does attention earn its keep? An honest comparison

Three models, identical data (MNIST subset) and training budget, 3 seeds each — plus a uniform-attention ablation (every token attends equally: is *learned* attention doing work, or is any token mixing enough?):

```
model             params      test acc (mean ± std over 3 seeds)
vit              105,546                          0.9257 ± 0.0049
vit-uniform      105,546                          0.8992 ± 0.0062
mlp              101,770                          0.9637 ± 0.0036
```

![curves](curves.png)

**Honest reading:**

1. **Learned attention beats uniform mixing by +2.7 points** at identical parameter count — the attention mechanism is genuinely doing work, not just benefiting from depth or token mixing.
2. **And yet a plain MLP beats both.** A tiny ViT trained from scratch on 12K samples loses to the dumbest reasonable baseline by ~4 points. Transformers trade away the inductive biases (locality, translation invariance) that small-data vision needs, and buy a flexibility whose bill is paid in data.

## 3. Data scaling — why nobody trains ViTs from scratch on small data

```
train size     vit      mlp     gap (mlp − vit)
  2,000      0.7885   0.9270      +13.9 pts
  6,000      0.8660   0.9480      + 8.2 pts
 12,000      0.9325   0.9685      + 3.6 pts
```

The gap shrinks monotonically — from 13.9 points at 2K samples to 3.6 at 12K — pointing straight at the crossover regime where attention starts winning. This is precisely why practical computer-vision work fine-tunes *pretrained* vision transformers (DINOv2-class backbones, often with LoRA) instead of training from scratch: the attention machinery is worth it, but only once someone has paid its data bill.

## 4. What the model looks at

Attention rollout (Abnar & Zuidema, 2020) from the CLS token through all blocks, overlaid on the inputs:

![attention](attention.png)

## Run it

```bash
pip install numpy matplotlib          # scikit-learn only for the offline fallback
python gradcheck.py                   # ~10 s — verify all gradients first
python train.py                       # full study, ~15 min on CPU
python visualize.py                   # attention maps from the trained model
```

MNIST (~11 MB) downloads once and is cached. Everything is seeded.

## Files

| file | contents |
| --- | --- |
| [`vit.py`](vit.py) | the model: modules with explicit forward/backward, loss, Adam |
| [`gradcheck.py`](gradcheck.py) | finite-difference verification of every parameter tensor |
| [`train.py`](train.py) | 3-model × 3-seed comparison + data-scaling study |
| [`visualize.py`](visualize.py) | attention rollout maps |
| [`data.py`](data.py) | MNIST loader with cache and offline fallback |

## Related

- [`lora-from-scratch`](https://github.com/pacocuevasg/lora-from-scratch) — the same from-scratch discipline applied to parameter-efficient fine-tuning
- [`domain-gap-pseudo-labeling`](https://github.com/pacocuevasg/domain-gap-pseudo-labeling) — the evaluation protocol used across this series

## License

MIT
