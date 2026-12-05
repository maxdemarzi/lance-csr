"""TrainableHD (Kim, Lee, Imani, Kim, DATE 2023), as restated in the HDC Labs review, on ISOLET and UCI-HAR.

Why: the review calls it the strongest HDC classifier they cover (+3.6 points over a fixed encoder at D=10,000, +21 on HACT), and
our low-power comparison (low_power.py) used a weaker fixed ID-level encoder. ApproxHDC's table (ISOLET 0.87 at D=2,048, 0.82 at
D=256) also suggested that encoder was weak, so this re-runs the accuracy / energy comparison with the strongest HDC variants.

Algorithm 1 (per minibatch of 32; lr lambda = 0.01; 50 epochs):
  h_pre = x B;  h = sign(h_pre);  p = softmax(h K');  e = onehot - p
  K <- K + lambda e' h            (class hypervectors first)
  h_err = e K;  g = 1 - tanh(h_pre)^2;  B <- B + lambda x' (h_err * g)
Our choices (not specified in the review): x standardised on the training split, B ~ N(0, 1/f) so h_pre is O(1) and the gate is
not saturated, gradients averaged over the minibatch. Encoder Interval Training (re-encode every 10 steps) is a speed device and is
not used (we re-encode every step, the exact version). Quantisation-aware training is not reproduced; int8 inference is simulated by
quantising B and K after training (post-training quantisation, which can only be worse than QAT).
Baselines on the same split (80/20 stratified, seed 0, 3 seeds for HDC): fixed encoder (same B, only K trained with the same rule),
multinomial logistic regression, MLP (1 hidden layer of 128). Analytic edge energy uses low_power.py's cost table.
"""
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

import low_power as lp

dev = "cuda" if torch.cuda.is_available() else "cpu"


def run_hd(Xtr, ytr, Xte, yte, k, D, trainable, seed, epochs=50, lr=0.01, bs=32):
    g = torch.Generator(device="cpu").manual_seed(seed)
    f = Xtr.shape[1]
    B = (torch.randn(f, D, generator=g) / np.sqrt(f)).to(dev)
    K = torch.zeros(k, D, device=dev)
    X = torch.tensor(Xtr, dtype=torch.float32, device=dev)
    Y = torch.nn.functional.one_hot(torch.tensor(ytr, device=dev), k).float()
    for ep in range(epochs):
        order = torch.randperm(len(X), generator=g).to(dev)
        for j in range(0, len(X), bs):
            idx = order[j : j + bs]
            x, o = X[idx], Y[idx]
            hp = x @ B
            h = torch.sign(hp)
            p = torch.softmax(h @ K.T, 1)
            e = o - p
            K += lr * (e.T @ h) / len(idx)
            if trainable:
                herr = e @ K
                gate = 1 - torch.tanh(hp) ** 2
                B += lr * (x.T @ (herr * gate)) / len(idx)
    Xt = torch.tensor(Xte, dtype=torch.float32, device=dev)
    acc = ((torch.sign(Xt @ B) @ K.T).argmax(1).cpu().numpy() == yte).mean()
    # post-training int8 quantisation of B and K (per-tensor symmetric); x quantised per batch
    def q8(T):
        s = T.abs().max() / 127
        return torch.clamp(torch.round(T / s), -127, 127), s

    Bq, _ = q8(B)
    Kq, _ = q8(K)
    xq, _ = q8(Xt)
    acc8 = ((torch.sign(xq @ Bq) @ Kq.T).argmax(1).cpu().numpy() == yte).mean()
    return acc, acc8


def analytic_nj(f, D, k):
    # encoder: f x D int8 MACs + D sign ops; classes: D x k int8 x binary adds (sign input): k*D int8 adds
    macs = f * D * (lp.PJ["i8mul"] + lp.PJ["i32add"]) + k * D * lp.PJ["i32add"]
    mem = (f * D + k * D) * lp.PJ["sram_byte"]
    return (macs + mem) / 1000


def main():
    print("dataset | model | D | test acc fp32 (mean of 3 seeds) | int8 (PTQ) | analytic edge nJ / inference", flush=True)
    for name in ("isolet", "har"):
        X, y, k = lp.load(name)
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8
        Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
        f = X.shape[1]
        for D in (256, 1024, 3000, 10000):
            for trainable in (False, True):
                r = np.array([run_hd(Xtr, ytr, Xte, yte, k, D, trainable, s) for s in (0, 1, 2)])
                label = "TrainableHD" if trainable else "fixed encoder, trained classes"
                print(f"{name} | {label} | {D} | {r[:, 0].mean():.4f} +- {r[:, 0].std():.4f} | {r[:, 1].mean():.4f} | {analytic_nj(f, D, k):.0f}", flush=True)
        lr = LogisticRegression(max_iter=3000).fit(Xtr, ytr)
        print(f"{name} | logistic | - | {(lr.predict(Xte) == yte).mean():.4f} | - | {(f * k * (lp.PJ['i8mul'] + lp.PJ['i32add']) + f * k * lp.PJ['sram_byte']) / 1000:.0f}", flush=True)
        mlp = MLPClassifier(hidden_layer_sizes=(128,), early_stopping=True, random_state=0, max_iter=500).fit(Xtr, ytr)
        macs = f * 128 + 128 * k
        print(f"{name} | MLP 128 | - | {(mlp.predict(Xte) == yte).mean():.4f} | - | {(macs * (lp.PJ['i8mul'] + lp.PJ['i32add']) + macs * lp.PJ['sram_byte']) / 1000:.0f}", flush=True)


if __name__ == "__main__":
    main()
