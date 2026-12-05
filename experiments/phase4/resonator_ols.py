"""Resonator factorisation, outer-product (OP) vs ordinary-least-squares (OLS) weights (Kent et al. 2020, part 2).
OP:  x_f <- sign(X_f X_f' u);  OLS: x_f <- sign(X_f (X_f' X_f)^-1 X_f' u). F = 3, bipolar MAP, 200 trials, cap 1,000 iterations.
Also: accuracy among converged trials, to separate spurious fixed points from non-convergence."""
import torch
import composability as c

g = torch.Generator().manual_seed(0)
trials = 200
print("weights | D | M | search space | noise | all-factors acc | converged | acc among converged | mean iters")
for D in (1000, 2000, 4000, 8000):
    for M in (25, 50, 100, 200, 400):
        if M > D // 4:
            continue
        for noise in (0.0, 0.10, 0.25):
            books = [c.rand_bip(M, D, g) for _ in range(3)]
            idx = torch.randint(0, M, (trials, 3), generator=g)
            s = books[0][idx[:, 0]] * books[1][idx[:, 1]] * books[2][idx[:, 2]]
            if noise:
                s = torch.where((torch.rand(trials, D, generator=g) < noise).to(c.dev), -s, s)
            for kind in ("OP", "OLS"):
                if kind == "OP":
                    proj = [b.T for b in books]  # u @ X' then @ X
                else:
                    proj = [torch.linalg.pinv(b) for b in books]  # (D x M): u @ pinv(X)  = coefficients
                est = [torch.sign(b.sum(0, keepdim=True).expand(trials, D) + 1e-3) for b in books]
                done = torch.zeros(trials, dtype=torch.bool, device=c.dev)
                iters = torch.full((trials,), 1000.0, device=c.dev)
                for it in range(1000):
                    prev = [e.clone() for e in est]
                    for f in range(3):
                        u = s * est[(f + 1) % 3] * est[(f + 2) % 3]
                        new = torch.sign((u @ proj[f]) @ books[f] + 1e-6)
                        est[f] = torch.where(done[:, None], est[f], new)
                    st = torch.stack([(est[f] == prev[f]).all(1) for f in range(3)]).all(0)
                    iters[st & ~done] = it + 1
                    done |= st
                    if done.all():
                        break
                dec = [(est[f] @ books[f].T).abs().argmax(1).cpu() for f in range(3)]  # sign ambiguity: (-x1)(-x2)x3 = s
                ok = torch.stack([dec[f] == idx[:, f] for f in range(3)]).all(0)
                conv = done.cpu()
                acc_c = ok[conv].float().mean().item() if conv.any() else float("nan")
                print(f"{kind} | {D} | {M} | {M**3:,} | {noise:.2f} | {ok.float().mean().item():.3f} | {conv.float().mean().item():.2f} | {acc_c:.3f} | {iters.mean().item():.0f}", flush=True)
