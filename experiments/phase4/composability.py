"""Composability with unknown structure: what earlier phases did not test (they always knew the roles).

Part A, resonator factorisation (Frady, Kent, Olshausen, Sommer 2020). A composite s = x1 * x2 * x3 (MAP bipolar, elementwise
product) with each factor drawn from its own codebook of M random vectors. Nothing says which codewords were used. The resonator
iterates x_f <- sign(X_f X_f' (s * prod_{g != f} x_g)) from a superposition start. Report: fraction of trials with every factor
right, mean iterations, and the number of codebook dot products used vs exhaustive search over M^3 combinations. Also with
10% and 25% of s's bits flipped (noise). GPU (torch), 200 trials per cell.

Part B, analogy without a schema (Kanerva 2010, "What's the dollar of Mexico?"). N records each bind R role vectors to R
filler vectors and bundle them (sign of the sum, ties broken by a fixed random vector). Query: given filler a of record A and
record B, answer = cleanup(A * B * a) against the filler codebook. The roles are never used in the query. Report accuracy vs R
and D, over 2,000 random queries. A symbolic table answers this exactly when the schema of both records is aligned; the HDC point
is that it needs no alignment step. Also: records whose role sets only partly overlap (half the roles shared).

Part C, sequences by permutation on a real task: language identification from character trigrams, public dataset
papluca/language-identification (20 languages; train / test splits as published). HDC: trigram hv = rho^2(c1) * rho(c2) * c3,
text hv = sum of trigram hvs, class memory = sum of training text hvs (single pass), cosine readout (Joshi, Halseth, Kanerva 2016;
Rahimi et al. 2016). Baselines on the same trigrams: multinomial naive Bayes and logistic regression on hashed trigram counts
(2^18 buckets). Then the same models on test text with characters randomly replaced at rate p (messiness).
"""
import sys
import time

import numpy as np
import torch

MAX_IT = 300
dev = "cuda" if torch.cuda.is_available() else "cpu"


def rand_bip(n, d, g):
    return (torch.randint(0, 2, (n, d), generator=g, device="cpu") * 2 - 1).to(dev, torch.float32)


def part_a():
    print("## A. Resonator factorisation, F=3 factors, M codewords each", flush=True)
    print("D | M | search space | noise | all-factors acc | mean iters | dot products per decode | exhaustive dot products", flush=True)
    g = torch.Generator().manual_seed(0)
    trials = 200
    for D in (1000, 2000, 4000, 8000):
        for M in (10, 25, 50, 100, 200):
            for noise in (0.0, 0.10, 0.25):
                books = [rand_bip(M, D, g) for _ in range(3)]
                idx = torch.randint(0, M, (trials, 3), generator=g)
                s = books[0][idx[:, 0]] * books[1][idx[:, 1]] * books[2][idx[:, 2]]
                if noise > 0:
                    flip = (torch.rand(trials, D, generator=g) < noise).to(dev)
                    s = torch.where(flip, -s, s)
                est = [torch.sign(b.sum(0, keepdim=True).expand(trials, D) + 1e-3) for b in books]
                done = torch.zeros(trials, dtype=torch.bool, device=dev)
                iters = torch.zeros(trials, device=dev)
                max_it = MAX_IT
                for it in range(max_it):
                    prev = [e.clone() for e in est]
                    for f in range(3):
                        others = est[(f + 1) % 3] * est[(f + 2) % 3]
                        u = s * others
                        a = u @ books[f].T
                        new = torch.sign(a @ books[f] + 1e-3)
                        est[f] = torch.where(done[:, None], est[f], new)
                    stable = torch.stack([(est[f] == prev[f]).all(1) for f in range(3)]).all(0)
                    newly = stable & ~done
                    iters[newly] = it + 1
                    done |= stable
                    if done.all():
                        break
                iters[~done] = max_it
                dec = [(est[f] @ books[f].T).abs().argmax(1).cpu() for f in range(3)]  # sign ambiguity: (-x1)(-x2)x3 = s
                ok = torch.stack([dec[f] == idx[:, f] for f in range(3)]).all(0).float().mean().item()
                mi = iters.mean().item()
                print(f"{D} | {M} | {M**3:,} | {noise:.2f} | {ok:.3f} | {mi:.1f} | {int(mi * 3 * 2 * M):,} | {M**3:,}", flush=True)


def cleanup(q, book):
    return (q @ book.T).argmax(1)


def part_b():
    print("\n## B. Analogy without a schema: answer = cleanup(A * B * a)", flush=True)
    print("D | roles per record | role overlap | accuracy (2,000 queries) | chance", flush=True)
    g = torch.Generator().manual_seed(1)
    for D in (1000, 4000, 10000):
        for R in (3, 5, 10, 20, 40):
            for overlap in ("full", "half"):
                n_roles = R if overlap == "full" else 2 * R
                roles = rand_bip(n_roles, D, g)
                n_rec, n_fill = 200, 200 * R
                fillers = rand_bip(n_fill, D, g)
                ties = rand_bip(200, D, g)  # one tie-breaker per record; a shared one cancels in A*B and leaks a
                # record i uses roles: all R (full) or R shared out of the first R/2 + a random R/2 from the rest (half)
                rec_roles = []
                for i in range(n_rec):
                    if overlap == "full":
                        rec_roles.append(np.arange(R))
                    else:
                        shared = np.arange(R // 2)
                        rest = R // 2 + np.random.default_rng(i).choice(n_roles - R // 2, R - R // 2, replace=False)
                        rec_roles.append(np.concatenate([shared, rest]))
                rec_fill = torch.arange(n_rec * R).reshape(n_rec, R)
                recs = torch.empty(n_rec, D, device=dev)
                for i in range(n_rec):
                    sm = (roles[rec_roles[i]] * fillers[rec_fill[i]]).sum(0)
                    recs[i] = torch.sign(sm + 0.5 * ties[i])
                rng = np.random.default_rng(2)
                ok, n = 0, 0
                qs = []
                for _ in range(2000):
                    A, B = rng.choice(n_rec, 2, replace=False)
                    common = np.intersect1d(rec_roles[A], rec_roles[B])
                    r = rng.choice(common)
                    ia = int(np.where(rec_roles[A] == r)[0][0])
                    ib = int(np.where(rec_roles[B] == r)[0][0])
                    qs.append((A, B, rec_fill[A, ia].item(), rec_fill[B, ib].item()))
                qs = np.array(qs)
                q = recs[qs[:, 0]] * recs[qs[:, 1]] * fillers[qs[:, 2]]
                ans = cleanup(q, fillers).cpu().numpy()
                acc = (ans == qs[:, 3]).mean()
                print(f"{D} | {R} | {overlap} | {acc:.3f} | {1 / n_fill:.5f}", flush=True)


def trigrams(text):
    return [text[i : i + 3] for i in range(len(text) - 2)]


def part_c():
    from datasets import load_dataset
    from sklearn.feature_extraction.text import HashingVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.naive_bayes import MultinomialNB

    print("\n## C. Language identification from character trigrams (papluca/language-identification)", flush=True)
    ds = load_dataset("papluca/language-identification")
    tr, te = ds["train"], ds["test"]
    langs = sorted(set(tr["labels"]))
    li = {l: i for i, l in enumerate(langs)}
    Xtr = [t.lower() for t in tr["text"]]
    ytr = np.array([li[l] for l in tr["labels"]])
    Xte = [t.lower() for t in te["text"]]
    yte = np.array([li[l] for l in te["labels"]])
    print(f"train {len(Xtr)}, test {len(Xte)}, {len(langs)} languages", flush=True)
    alphabet = sorted(set("".join(Xtr)))
    rng = np.random.default_rng(0)

    def corrupt(texts, p, seed):
        r = np.random.default_rng(seed)
        out = []
        for t in texts:
            a = np.array(list(t))
            m = r.random(len(a)) < p
            a[m] = r.choice(alphabet, m.sum())
            out.append("".join(a))
        return out

    hv_results = {}
    for D in (1000, 10000):
        g = torch.Generator().manual_seed(0)
        item = {c: i for i, c in enumerate(alphabet)}
        base = rand_bip(len(alphabet) + 1, D, g)  # last row: unknown character
        r1 = torch.roll(base, 1, dims=1)
        r2 = torch.roll(base, 2, dims=1)

        def encode(texts):
            out = torch.empty(len(texts), D, device=dev)
            for j, t in enumerate(texts):
                ids = torch.tensor([item.get(c, len(alphabet)) for c in t], device=dev)
                if len(ids) < 3:
                    out[j] = 0
                    continue
                tri = r2[ids[:-2]] * r1[ids[1:-1]] * base[ids[2:]]
                out[j] = tri.sum(0)
            return out

        t0 = time.perf_counter()
        H = encode(Xtr)
        mem = torch.zeros(len(langs), D, device=dev)
        mem.index_add_(0, torch.tensor(ytr, device=dev), H)
        fit_s = time.perf_counter() - t0
        memn = mem / mem.norm(dim=1, keepdim=True)
        bmem = torch.sign(mem)
        for p in (0.0, 0.1, 0.2, 0.3):
            Xq = Xte if p == 0 else corrupt(Xte, p, 7)
            Q = encode(Xq)
            pred = (Q @ memn.T).argmax(1).cpu().numpy()
            pred_b = (torch.sign(Q) @ bmem.T).argmax(1).cpu().numpy()
            hv_results[(D, p)] = ((pred == yte).mean(), (pred_b == yte).mean())
        print(f"HDC D={D}: single-pass fit {fit_s:.1f} s (GPU encode)", flush=True)

    hv = HashingVectorizer(analyzer="char", ngram_range=(3, 3), n_features=2**18, alternate_sign=False, norm=None, lowercase=False)
    Ftr = hv.transform(Xtr)
    t0 = time.perf_counter()
    nb = MultinomialNB(alpha=0.1).fit(Ftr, ytr)
    nb_s = time.perf_counter() - t0
    hvl = HashingVectorizer(analyzer="char", ngram_range=(3, 3), n_features=2**18, alternate_sign=False, norm="l2", lowercase=False)
    t0 = time.perf_counter()
    lr = LogisticRegression(C=10, max_iter=300).fit(hvl.transform(Xtr), ytr)
    lr_s = time.perf_counter() - t0
    print(f"NB fit {nb_s:.1f} s, logistic fit {lr_s:.1f} s", flush=True)
    # control: the same single-pass centroid + cosine readout, on plain hashed trigram counts (no hypervectors)
    from sklearn.preprocessing import normalize as _nz
    import scipy.sparse as sp
    onehot = sp.csr_matrix((np.ones(len(ytr)), (ytr, np.arange(len(ytr)))), shape=(len(langs), len(ytr)))
    cent = _nz(np.asarray((onehot @ Ftr).todense()))
    print("corruption p | HDC D=1000 (float / binary memory) | HDC D=10000 (float / binary) | trigram NB | trigram logistic | trigram centroid (no HDC)", flush=True)
    for p in (0.0, 0.1, 0.2, 0.3):
        Xq = Xte if p == 0 else corrupt(Xte, p, 7)
        a_nb = (nb.predict(hv.transform(Xq)) == yte).mean()
        a_lr = (lr.predict(hvl.transform(Xq)) == yte).mean()
        a_ce = (np.asarray((hv.transform(Xq) @ cent.T)).argmax(1) == yte).mean()
        h1, h2 = hv_results[(1000, p)], hv_results[(10000, p)]
        print(f"{p:.1f} | {h1[0]:.4f} / {h1[1]:.4f} | {h2[0]:.4f} / {h2[1]:.4f} | {a_nb:.4f} | {a_lr:.4f} | {a_ce:.4f}", flush=True)


if __name__ == "__main__":
    parts = sys.argv[1] if len(sys.argv) > 1 else "abc"
    if "a" in parts:
        part_a()
    if "b" in parts:
        part_b()
    if "c" in parts:
        part_c()
