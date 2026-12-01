"""Why is my MLP on YelpChi/Amazon (own features) far above GADBench's published MLP (Yelp 47.7, Amazon 87.3 AUPRC)?
Ablate one choice at a time on own features, 70/10/20 split, 3 seeds, AUPRC test at best-validation-AUPRC epoch:
  mine: standardised inputs, pos_weight, 128-128, 150 ep, lr 3e-3 | raw inputs | no pos_weight | 64-unit 2-layer, 100 ep, lr 1e-2 (GADBench-like) | combinations
Usage: python gad_mlp_check.py"""
import os, time
import numpy as np, scipy.io as sio, torch, torch.nn as nn
from sklearn.metrics import average_precision_score as ap
from sklearn.model_selection import train_test_split
import gad_fraud as g
torch.set_num_threads(2)

def run(Xa, y, tr, va, te, seed, std, pw, hid, layers, ep, lr):
    if std:
        mu, sd = Xa[tr].mean(0), Xa[tr].std(0) + 1e-6
        Xa = (Xa - mu) / sd
    torch.manual_seed(seed)
    mods, d = [], Xa.shape[1]
    for _ in range(layers):
        mods += [nn.Linear(d, hid), nn.ReLU()]; d = hid
    net = nn.Sequential(*mods, nn.Linear(d, 1))
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    Xt = torch.from_numpy(Xa.astype(np.float32)); yt = torch.from_numpy(y.astype(np.float32))
    w = torch.tensor((1 - y[tr].mean()) / y[tr].mean()) if pw else None
    best = (-1, 0)
    for _ in range(ep):
        net.train()
        for idx in torch.from_numpy(tr)[torch.randperm(len(tr))].split(512):
            opt.zero_grad(); nn.functional.binary_cross_entropy_with_logits(net(Xt[idx]).squeeze(1), yt[idx], pos_weight=w).backward(); opt.step()
        net.eval()
        with torch.no_grad():
            s = net(Xt).squeeze(1).numpy()
        v = ap(y[va], s[va])
        if v > best[0]: best = (v, ap(y[te], s[te]))
    return best[1]

CFG = {
 "mine (std, pos_weight, 128x2, 150ep, lr3e-3)": dict(std=True, pw=True, hid=128, layers=2, ep=150, lr=3e-3),
 "raw inputs (no standardisation)": dict(std=False, pw=True, hid=128, layers=2, ep=150, lr=3e-3),
 "no pos_weight": dict(std=True, pw=False, hid=128, layers=2, ep=150, lr=3e-3),
 "raw + no pos_weight": dict(std=False, pw=False, hid=128, layers=2, ep=150, lr=3e-3),
 "GADBench-like (raw, no pw, 64x2, 100ep, lr1e-2)": dict(std=False, pw=False, hid=64, layers=2, ep=100, lr=1e-2),
 "GADBench-like but standardised": dict(std=True, pw=False, hid=64, layers=2, ep=100, lr=1e-2),
}
t0 = time.perf_counter()
for name, (path, rels) in g.SETS.items():
    m = sio.loadmat(os.path.join(g.D, path))
    X = m["features"].toarray() if hasattr(m["features"], "toarray") else m["features"]
    X = X.astype(np.float32); y = m["label"].ravel().astype(int)
    lab = np.arange(3305, len(y)) if name == "Amazon" else np.arange(len(y))
    print(f"{name}: feature range {X.min():.2f}..{X.max():.2f}, mean abs {np.abs(X).mean():.3f}, max column sd {X.std(0).max():.2f}, min {X.std(0).min():.4f}", flush=True)
    for cn, c in CFG.items():
        r = []
        for seed in range(3):
            tr, rest = train_test_split(lab, train_size=0.7, stratify=y[lab], random_state=seed)
            va, te = train_test_split(rest, train_size=1 / 3, stratify=y[rest], random_state=seed)
            r.append(run(X, y, tr, va, te, seed, **c))
        print(f"  {name:<8} {cn:<48} AUPRC {100*np.mean(r):.1f} ± {100*np.std(r):.1f} ({time.perf_counter()-t0:.0f}s)", flush=True)
