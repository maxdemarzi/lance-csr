"""GNN baselines on Elliptic (plain PyTorch, CPU; internal use only, see DATASETS.md): GCN and GraphSAGE on the SAME inputs and the SAME
temporal protocol as our hypervector and boosting results (train steps 1-29, validate 30-34, test 35-49).

Inputs: the 93 local features after the quantile-normal transform fitted on training nodes. Graph: payment edges (undirected for GCN
and GraphSAGE, as in the original GCN study), transductive (the whole graph is visible, only training labels are used). Loss:
cross-entropy with a positive-class weight equal to the training negative/positive ratio. Model selection: the epoch with the best
validation average precision (200 epochs, hidden 128, 2 layers, dropout 0.3, Adam lr 0.01). Thresholds: validation-F1 and the
iso+EM+expected-F1 rule from elliptic_calib.py. 3 seeds. Argument `gin` adds GIN (sum aggregation, eps 0). Compare with the hypervector and boosting numbers in HYPERVECTOR_PLAN.md.
"""
import os
import sys
import time

import numpy as np
import polars as pl
import torch
import torch.nn as nn
from scipy import sparse
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import QuantileTransformer

import elliptic_eval as ee

torch.set_num_threads(8)
D = ee.D


def f1_pred(pred, yt):
    tp = int((pred & (yt == 1)).sum())
    p, r = tp / max(int(pred.sum()), 1), tp / max(int(yt.sum()), 1)
    return 2 * p * r / max(p + r, 1e-12)


def exp_f1_threshold(q):
    order = np.argsort(-q)
    cs = np.cumsum(q[order])
    ef1 = 2 * cs / (np.arange(1, len(q) + 1) + q.sum())
    return q[order][int(np.argmax(ef1))]


def saerens(p, ref, iters=100):
    pi = ref
    for _ in range(iters):
        a, b = p * pi / ref, (1 - p) * (1 - pi) / (1 - ref)
        pa = a / np.maximum(a + b, 1e-12)
        new = pa.mean()
        if abs(new - pi) < 1e-6:
            break
        pi = new
    return pa


def to_torch_sparse(M):
    M = M.tocoo()
    return torch.sparse_coo_tensor(np.vstack([M.row, M.col]), M.data.astype(np.float32), M.shape).coalesce()


class Net(nn.Module):
    def __init__(self, kind, nin, hid=128, drop=0.3):
        super().__init__()
        self.kind = kind
        mult = 2 if kind == "sage" else 1
        self.l1, self.l2 = nn.Linear(nin * mult, hid), nn.Linear(hid * mult, 2)
        self.drop = nn.Dropout(drop)

    def prop(self, A, x):
        h = torch.sparse.mm(A, x)
        if self.kind == "gin":  # sum aggregation, (1 + eps) x + sum of neighbours, eps = 0 (A is the unnormalised adjacency)
            return x + h
        return torch.cat([x, h], dim=1) if self.kind == "sage" else h

    def forward(self, A, x):
        h = torch.relu(self.l1(self.prop(A, self.drop(x))))
        return self.l2(self.prop(A, self.drop(h)))


def main():
    t0 = time.perf_counter()
    feats = pl.read_csv(D / "elliptic_txs_features.csv", has_header=False)
    ids, step = feats[:, 0].to_numpy(), feats[:, 1].to_numpy()
    X = feats[:, 2:].to_numpy().astype(np.float32)
    cls = pl.read_csv(D / "elliptic_txs_classes.csv", schema_overrides={"txId": pl.Int64})
    lab = dict(zip(cls["txId"].to_list(), cls["class"].to_list()))
    y = np.array([{"1": 1, "2": 0}.get(str(lab.get(int(i), "unknown")), -1) for i in ids])
    idx = {int(i): k for k, i in enumerate(ids)}
    ed = pl.read_csv(D / "elliptic_txs_edgelist.csv").to_numpy()
    e = np.array([(idx[int(a)], idx[int(b)]) for a, b in ed if int(a) in idx and int(b) in idx])
    n = len(ids)
    tr, va, te = (step <= 29) & (y >= 0), (step >= 30) & (step <= 34) & (y >= 0), (step >= 35) & (y >= 0)
    qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=200000, random_state=0).fit(X[:, :93][tr])
    Z = torch.tensor(np.clip(qt.transform(X[:, :93]), -4, 4).astype(np.float32))
    A_sym = sparse.csr_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    A_sym = ((A_sym + A_sym.T) > 0).astype(np.float32)
    ahat = A_sym + sparse.eye(n, dtype=np.float32)
    dinv = sparse.diags(1.0 / np.sqrt(np.asarray(ahat.sum(axis=1)).ravel()))
    A_gcn = to_torch_sparse(dinv @ ahat @ dinv)
    deg = np.asarray(A_sym.sum(axis=1)).ravel()
    deg[deg == 0] = 1
    A_mean = to_torch_sparse(sparse.diags(1.0 / deg) @ A_sym)
    yt_all = torch.tensor(np.where(y >= 0, y, 0))
    w = torch.tensor([1.0, float((y[tr] == 0).sum() / max((y[tr] == 1).sum(), 1))])
    trm = torch.tensor(tr)
    print(f"{n:,} nodes; train {tr.sum():,}, val {va.sum():,}, test {te.sum():,}; positive-class weight {w[1]:.2f}", flush=True)

    A_sum = to_torch_sparse(A_sym)
    kinds = {"gcn": A_gcn, "sage": A_mean, "gin": A_sum}
    for kind, A in [(k, kinds[k]) for k in os.environ.get("GNN_KINDS", "gcn,sage").split(",")]:
        rows = []
        for seed in (0, 1, 2):
            torch.manual_seed(seed)
            net = Net(kind, Z.shape[1])
            opt = torch.optim.Adam(net.parameters(), lr=0.01, weight_decay=5e-4)
            best, best_state = -1, None
            for ep in range(200):
                net.train()
                opt.zero_grad()
                out = net(A, Z)
                loss = nn.functional.cross_entropy(out[trm], yt_all[trm], weight=w)
                loss.backward()
                opt.step()
                if ep % 5 == 4:
                    net.eval()
                    with torch.no_grad():
                        s = torch.softmax(net(A, Z), dim=1)[:, 1].numpy()
                    ap = average_precision_score(y[va], s[va])
                    if ap > best:
                        best, best_state = ap, {k: v.clone() for k, v in net.state_dict().items()}
            net.load_state_dict(best_state)
            net.eval()
            with torch.no_grad():
                s = torch.softmax(net(A, Z), dim=1)[:, 1].numpy()
            yt = y[te]
            thr = ee.best_thr(s[va], y[va])
            f_val = f1_pred(s[te] >= thr, yt)
            iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(s[va], y[va])
            pt = np.clip(iso.predict(s[te]), 1e-6, 1 - 1e-6)
            pa = saerens(pt, float(y[va].mean()))
            f_em = f1_pred(pa >= exp_f1_threshold(pa), yt)
            order = np.argsort(-s[te])
            tps = np.cumsum(yt[order])
            prec, rec = tps / np.arange(1, len(yt) + 1), tps / yt.sum()
            oracle = float((2 * prec * rec / np.maximum(prec + rec, 1e-12)).max())
            rows.append((average_precision_score(yt, s[te]), f_val, f_em, oracle, best))
            print(f"  {kind} seed {seed}: test AP {rows[-1][0]:.3f}, F1 val-thr {f_val:.3f}, F1 iso+EM {f_em:.3f}, oracle F1 {oracle:.3f}, best val AP {best:.3f} ({time.perf_counter()-t0:.0f}s)", flush=True)
        a = np.array(rows)
        print(f"{kind.upper()} mean over 3 seeds: test AP {a[:,0].mean():.3f}  F1 (val threshold) {a[:,1].mean():.3f}  F1 (iso+EM+expF1) {a[:,2].mean():.3f}  oracle F1 {a[:,3].mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
