"""Hypothesis for the Yelp/Amazon MLP gap: GADBench trains full-batch (ONE Adam step per epoch, from its detector.py), h_feats 16-64, lr 0.01-ish, class-weighted CE; with few epochs that is far less training than my minibatch MLP (many steps per epoch).
Official masks (mask 0), raw features, AUPRC test at best-validation-AUPRC epoch. Sweep: epochs (steps) 100/200/500/2000, h 16/64, layers 2."""
import numpy as np, torch, torch.nn as nn, time
from sklearn.metrics import average_precision_score as ap
torch.set_num_threads(4)
t0 = time.perf_counter()
for name in ("yelp", "amazon"):
    d = np.load(f"data/gadbench/npz/{name}.npz"); X = torch.tensor(d["feature"], dtype=torch.float32); y = d["label"].astype(int)
    tr, va, te = [np.where(d[k][:, 0] > 0)[0] for k in ("train_masks", "val_masks", "test_masks")]
    w = torch.tensor([1.0, float((1 - y[tr].mean()) / y[tr].mean())], dtype=torch.float32)
    for h in (16, 64):
        for lr in (0.01,):
            for steps in (100, 200, 500, 2000):
                r = []
                for seed in range(3):
                    torch.manual_seed(seed)
                    net = nn.Sequential(nn.Linear(X.shape[1], h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 2))
                    opt = torch.optim.Adam(net.parameters(), lr=lr); best = (-1, 0); yt = torch.tensor(y)
                    for e in range(steps):
                        net.train(); opt.zero_grad(); nn.functional.cross_entropy(net(X[tr]), yt[tr], weight=w).backward(); opt.step()
                        with torch.no_grad(): p = net(X).softmax(1)[:, 1].numpy()
                        v = ap(y[va], p[va])
                        if v > best[0]: best = (v, ap(y[te], p[te]))
                    r.append(best[1])
                print(f"{name} h={h} lr={lr} steps={steps}: test AUPRC {100*np.mean(r):.1f} ({time.perf_counter()-t0:.0f}s)", flush=True)
