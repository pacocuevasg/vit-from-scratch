"""A Vision Transformer implemented from scratch in NumPy.

Every module carries its own hand-written backward pass: patch
embedding, learned positional embeddings, a CLS token, pre-norm
multi-head self-attention, GELU MLPs, LayerNorm, and Adam. No autograd
anywhere — which is why gradcheck.py exists: every gradient in this file
is verified against finite differences before anything trains.

Shapes follow (batch B, tokens T, dim D); attention uses (B, heads, T, head_dim).
"""

import numpy as np


# ---------------------------------------------------------------- parameters

class Param:
    def __init__(self, value):
        self.v = value
        self.g = np.zeros_like(value)


def he(rng, shape, fan_in, dtype):
    return rng.normal(0.0, np.sqrt(2.0 / fan_in), shape).astype(dtype)


# ------------------------------------------------------------------- modules

class Linear:
    def __init__(self, n_in, n_out, rng, dtype=np.float32):
        self.W = Param(he(rng, (n_in, n_out), n_in, dtype))
        self.b = Param(np.zeros(n_out, dtype=dtype))

    def forward(self, x):
        self._x = x
        return x @ self.W.v + self.b.v

    def backward(self, dout):
        x2 = self._x.reshape(-1, self._x.shape[-1])
        d2 = dout.reshape(-1, dout.shape[-1])
        self.W.g += x2.T @ d2
        self.b.g += d2.sum(axis=0)
        return dout @ self.W.v.T

    def params(self):
        return [self.W, self.b]


class LayerNorm:
    def __init__(self, dim, dtype=np.float32, eps=1e-5):
        self.gamma = Param(np.ones(dim, dtype=dtype))
        self.beta = Param(np.zeros(dim, dtype=dtype))
        self.eps = eps

    def forward(self, x):
        self._mu = x.mean(axis=-1, keepdims=True)
        var = x.var(axis=-1, keepdims=True)
        self._inv = 1.0 / np.sqrt(var + self.eps)
        self._xhat = (x - self._mu) * self._inv
        return self.gamma.v * self._xhat + self.beta.v

    def backward(self, dout):
        axes = tuple(range(dout.ndim - 1))
        self.gamma.g += (dout * self._xhat).sum(axis=axes)
        self.beta.g += dout.sum(axis=axes)
        g = dout * self.gamma.v
        m1 = g.mean(axis=-1, keepdims=True)
        m2 = (g * self._xhat).mean(axis=-1, keepdims=True)
        return self._inv * (g - m1 - self._xhat * m2)

    def params(self):
        return [self.gamma, self.beta]


def gelu(x):
    c = np.sqrt(2.0 / np.pi)
    t = np.tanh(c * (x + 0.044715 * x**3))
    return 0.5 * x * (1.0 + t), t


def gelu_grad(x, t):
    c = np.sqrt(2.0 / np.pi)
    return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t**2) * c * (1.0 + 3 * 0.044715 * x**2)


class MLPBlock:
    def __init__(self, dim, hidden, rng, dtype=np.float32):
        self.fc1 = Linear(dim, hidden, rng, dtype)
        self.fc2 = Linear(hidden, dim, rng, dtype)

    def forward(self, x):
        self._h = self.fc1.forward(x)
        a, self._t = gelu(self._h)
        return self.fc2.forward(a)

    def backward(self, dout):
        da = self.fc2.backward(dout)
        dh = da * gelu_grad(self._h, self._t)
        return self.fc1.backward(dh)

    def params(self):
        return self.fc1.params() + self.fc2.params()


def softmax(s):
    s = s - s.max(axis=-1, keepdims=True)
    e = np.exp(s)
    return e / e.sum(axis=-1, keepdims=True)


class MultiHeadSelfAttention:
    """attn_mode: 'learned' (standard) or 'uniform' (ablation: every token
    attends equally to every token — is *learned* attention doing work?)."""

    def __init__(self, dim, n_heads, rng, dtype=np.float32, attn_mode="learned"):
        assert dim % n_heads == 0
        self.h, self.dh = n_heads, dim // n_heads
        self.qkv = Linear(dim, 3 * dim, rng, dtype)
        self.proj = Linear(dim, dim, rng, dtype)
        self.mode = attn_mode

    def _split(self, x, B, T):
        # (B, T, D) -> (B, H, T, dh)
        return x.reshape(B, T, self.h, self.dh).transpose(0, 2, 1, 3)

    def forward(self, x):
        B, T, D = x.shape
        qkv = self.qkv.forward(x)
        q, k, v = np.split(qkv, 3, axis=-1)
        self._q, self._k, self._v = (self._split(a, B, T) for a in (q, k, v))
        if self.mode == "uniform":
            self._p = np.full((B, self.h, T, T), 1.0 / T, dtype=x.dtype)
        else:
            s = self._q @ self._k.transpose(0, 1, 3, 2) / np.sqrt(self.dh)
            self._p = softmax(s)
        o = self._p @ self._v                     # (B, H, T, dh)
        o = o.transpose(0, 2, 1, 3).reshape(B, T, D)
        return self.proj.forward(o)

    def backward(self, dout):
        B, T = dout.shape[0], dout.shape[1]
        do = self.proj.backward(dout)
        do = self._split(do, B, T)                # (B, H, T, dh)
        dv = self._p.transpose(0, 1, 3, 2) @ do
        if self.mode == "uniform":
            dq = np.zeros_like(self._q)
            dk = np.zeros_like(self._k)
        else:
            dp = do @ self._v.transpose(0, 1, 3, 2)
            ds = self._p * (dp - (dp * self._p).sum(axis=-1, keepdims=True))
            ds = ds / np.sqrt(self.dh)
            dq = ds @ self._k
            dk = ds.transpose(0, 1, 3, 2) @ self._q
        merge = lambda a: a.transpose(0, 2, 1, 3).reshape(B, T, self.h * self.dh)
        dqkv = np.concatenate([merge(dq), merge(dk), merge(dv)], axis=-1)
        return self.qkv.backward(dqkv)

    def params(self):
        return self.qkv.params() + self.proj.params()

    def attention(self):
        """Last forward's attention maps, (B, H, T, T) — for visualization."""
        return self._p


class Block:
    """Pre-norm transformer block: x + attn(ln(x)), then x + mlp(ln(x))."""

    def __init__(self, dim, n_heads, mlp_hidden, rng, dtype=np.float32, attn_mode="learned"):
        self.ln1 = LayerNorm(dim, dtype)
        self.attn = MultiHeadSelfAttention(dim, n_heads, rng, dtype, attn_mode)
        self.ln2 = LayerNorm(dim, dtype)
        self.mlp = MLPBlock(dim, mlp_hidden, rng, dtype)

    def forward(self, x):
        x = x + self.attn.forward(self.ln1.forward(x))
        return x + self.mlp.forward(self.ln2.forward(x))

    def backward(self, dout):
        dx2 = dout + self.ln2.backward(self.mlp.backward(dout))
        return dx2 + self.ln1.backward(self.attn.backward(dx2))

    def params(self):
        return self.ln1.params() + self.attn.params() + self.ln2.params() + self.mlp.params()


# ----------------------------------------------------------------------- ViT

class ViT:
    def __init__(self, img=28, patch=7, dim=64, depth=3, n_heads=4,
                 mlp_hidden=128, n_classes=10, seed=0, dtype=np.float32,
                 attn_mode="learned"):
        rng = np.random.default_rng(seed)
        self.patch, self.img = patch, img
        self.n_patches = (img // patch) ** 2
        self.dtype = dtype

        self.embed = Linear(patch * patch, dim, rng, dtype)
        self.cls = Param(rng.normal(0, 0.02, (1, 1, dim)).astype(dtype))
        self.pos = Param(rng.normal(0, 0.02, (1, self.n_patches + 1, dim)).astype(dtype))
        self.blocks = [Block(dim, n_heads, mlp_hidden, rng, dtype, attn_mode)
                       for _ in range(depth)]
        self.ln_f = LayerNorm(dim, dtype)
        self.head = Linear(dim, n_classes, rng, dtype)

    def patchify(self, x):
        B = x.shape[0]
        p, n = self.patch, self.img // self.patch
        x = x.reshape(B, n, p, n, p).transpose(0, 1, 3, 2, 4)
        return x.reshape(B, n * n, p * p)

    def forward(self, x):
        B = x.shape[0]
        tok = self.embed.forward(self.patchify(x.astype(self.dtype)))
        cls = np.broadcast_to(self.cls.v, (B, 1, tok.shape[-1])).astype(self.dtype)
        z = np.concatenate([cls, tok], axis=1) + self.pos.v
        for blk in self.blocks:
            z = blk.forward(z)
        z = self.ln_f.forward(z)
        self._ncls = z.shape[1]
        return self.head.forward(z[:, 0])

    def backward(self, dlogits):
        B = dlogits.shape[0]
        dcls_out = self.head.backward(dlogits)
        dz = np.zeros((B, self._ncls, dcls_out.shape[-1]), dtype=self.dtype)
        dz[:, 0] = dcls_out
        dz = self.ln_f.backward(dz)
        for blk in reversed(self.blocks):
            dz = blk.backward(dz)
        self.pos.g += dz.sum(axis=0, keepdims=True)
        self.cls.g += dz[:, :1].sum(axis=0, keepdims=True)
        self.embed.backward(dz[:, 1:])

    def params(self):
        ps = self.embed.params() + [self.cls, self.pos]
        for blk in self.blocks:
            ps += blk.params()
        return ps + self.ln_f.params() + self.head.params()

    def n_params(self):
        return sum(p.v.size for p in self.params())

    def predict(self, x, batch=256):
        outs = [self.forward(x[i:i + batch]).argmax(axis=1)
                for i in range(0, len(x), batch)]
        return np.concatenate(outs)

    def accuracy(self, x, y):
        return float((self.predict(x) == y).mean())


# ------------------------------------------------------------ loss and Adam

def cross_entropy(logits, y):
    """Returns (loss, dlogits). dlogits already divided by batch size."""
    p = softmax(logits)
    n = logits.shape[0]
    loss = -np.log(p[np.arange(n), y] + 1e-12).mean()
    d = p.copy()
    d[np.arange(n), y] -= 1.0
    return loss, d / n


class Adam:
    def __init__(self, params, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.ps = params
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = [np.zeros_like(p.v) for p in params]
        self.s = [np.zeros_like(p.v) for p in params]
        self.t = 0

    def step(self):
        self.t += 1
        for p, m, s in zip(self.ps, self.m, self.s):
            m *= self.b1
            m += (1 - self.b1) * p.g
            s *= self.b2
            s += (1 - self.b2) * p.g**2
            mhat = m / (1 - self.b1**self.t)
            shat = s / (1 - self.b2**self.t)
            p.v -= self.lr * mhat / (np.sqrt(shat) + self.eps)

    def zero_grad(self):
        for p in self.ps:
            p.g[...] = 0.0
