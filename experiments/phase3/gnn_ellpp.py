"""Directed GraphSAGE on the dated Elliptic++ actor graph (internal use only, see DATASETS.md): does a learned GNN beat an MLP on pre-aggregated neighbour features?

Graph and features from ellpp_graphfeat.py (SKIP_GROUPS=1 run): all 920,691 distinct (address, step) rows are nodes, links are the dated same-step links (so the graph is block-diagonal by step and test rows never influence training rows),
node input = the 51 own features plus log in and out degree. Layer: h' = ReLU(W_self h + W_out mean_out(h) + W_in mean_in(h)) with dropout 0.2, 2 or 3 layers, hidden 128, linear readout; full-batch Adam (lr 1e-3, weight decay 1e-4), loss
(weighted BCE) on labelled rows of steps <= 29 only, up to 60 epochs, epoch picked by validation AP (steps 30-34), 3 seeds. Test AP over labelled rows of steps >= 35, all rows and rows whose address is new (not seen in steps <= 34).
Reference (deduplicated rows, own+nb inputs, MLP on pre-aggregated features): see ellpp_graphfeat_eval.py. Usage: python gnn_ellpp.py   (env EPOCHS, LR, HID, LAYERS, SEEDS, THREADS; defaults reproduce the first run: 60 epochs, lr 1e-3, hidden 128, layers 2,3, 3 seeds)
"""
import os
import time

import numpy as np
import torch
from scipy import sparse
from sklearn.metrics import average_precision_score

CACHE = os.path.join(os.path.dirname(__file__), "data", "ellpp_cache")
EPOCHS = int(os.environ.get("EPOCHS", 60))
LR = float(os.environ.get("LR", 1e-3))
HID = int(os.environ.get("HID", 128))
LAYER_LIST = [int(x) for x in os.environ.get("LAYERS", "2,3").split(",")]
SEEDS = int(os.environ.get("SEEDS", 3))
torch.set_num_threads(int(os.environ.get("THREADS", 8)))


def to_t(M):
    M = M.tocoo()
    return torch.sparse_coo_tensor(np.vstack([M.row, M.col]), M.data.astype(np.float32), M.shape).coalesce()


class Net(torch.nn.Module):
    def __init__(self, d_in, hid, layers):
        super().__init__()
        dims = [d_in] + [hid] * layers
        self.ws = torch.nn.ModuleList([torch.nn.Linear(dims[i], hid) for i in range(layers)])
        self.wo = torch.nn.ModuleList([torch.nn.Linear(dims[i], hid, bias=False) for i in range(layers)])
        self.wi = torch.nn.ModuleList([torch.nn.Linear(dims[i], hid, bias=False) for i in range(layers)])
        self.out = torch.nn.Linear(hid, 1)
        self.drop = torch.nn.Dropout(0.2)

    def forward(self, x, Ao, Ai):
        h = x
        for ws, wo, wi in zip(self.ws, self.wo, self.wi):
            h = torch.relu(ws(h) + wo(torch.sparse.mm(Ao, h)) + wi(torch.sparse.mm(Ai, h)))
            h = self.drop(h)
        return self.out(h).squeeze(1)


def main():
    t0 = time.perf_counter()
    A = sparse.load_npz(os.path.join(CACHE, "A.npz")).tocsr()
    Z = np.load(os.path.join(CACHE, "Zall.npy"))
    m = np.load(os.path.join(CACHE, "graph_meta.npz"), allow_pickle=True)
    lab, y_all, step_all, addr_all = m["lab"], m["y"], m["step"], m["addr"]
    n = A.shape[0]
    d_out, d_in = np.asarray(A.sum(axis=1)).ravel(), np.asarray(A.sum(axis=0)).ravel()
    inv = lambda d: sparse.diags(1.0 / np.maximum(d, 1.0))
    Ao, Ai = to_t(inv(d_out) @ A), to_t(inv(d_in) @ A.T.tocsr())
    X = torch.from_numpy(np.hstack([Z, np.log1p(np.stack([d_out, d_in], axis=1))]).astype(np.float32))
    y, step, addr = y_all[lab], step_all[lab], addr_all[lab]
    tr, va, te = step <= 29, (step >= 30) & (step <= 34), step >= 35
    seen = set(addr[tr | va].tolist())
    new = np.array([a not in seen for a in addr[te]])
    lab_t = torch.from_numpy(lab)
    ytr = torch.from_numpy(y[tr].astype(np.float32))
    pw = torch.tensor((len(ytr) - ytr.sum()) / ytr.sum())
    print(f"{n:,} nodes, {A.nnz:,} links, {len(lab):,} labelled; train {tr.sum():,}, test {te.sum():,} ({time.perf_counter()-t0:.0f}s)", flush=True)
    for layers in LAYER_LIST:
        res, res_new = [], []
        for seed in range(SEEDS):
            torch.manual_seed(seed)
            net = Net(X.shape[1], HID, layers)
            opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=1e-4)
            lossf = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
            tri = lab_t[torch.from_numpy(np.where(tr)[0])]
            best = (-1.0, None)
            for ep in range(EPOCHS):
                net.train()
                opt.zero_grad()
                logits = net(X, Ao, Ai)
                lossf(logits[tri], ytr).backward()
                opt.step()
                net.eval()
                with torch.no_grad():
                    s = net(X, Ao, Ai)[lab_t].numpy()
                v = average_precision_score(y[va], s[va])
                if v > best[0]:
                    best = (v, s[te].copy(), ep)
            res.append(average_precision_score(y[te], best[1]))
            res_new.append(average_precision_score(y[te][new], best[1][new]))
            print(f"    layers {layers} seed {seed}: best epoch {best[2]}, val AP {best[0]:.3f}, test AP {res[-1]:.3f} ({time.perf_counter()-t0:.0f}s)", flush=True)
        print(f"  GraphSAGE-directed {layers} layers: test AP {np.mean(res):.3f} (sd {np.std(res):.3f}; new addresses {np.mean(res_new):.3f})", flush=True)
    print(f"total {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    main()
