"""How many role-bound facts can a bundle hold before role-probe + cleanup stops recovering the right value?

Record = sum of m facts bind(role_i, value_i); values drawn from a codebook of V symbols.
Probe with role_i, clean up against the full value codebook (nearest by dot). Report exact-recovery rate.
No resonator is needed because roles are known; this is the faithful-explanation capacity of the plain encoding.
"""
import numpy as np

rng = np.random.default_rng(0)
V, trials = 1000, 300
print(f"codebook V={V}, {trials} random records per cell; recovery = fraction of facts whose value is the top-1 cleanup")
print(f"{'D':>6} " + " ".join(f"m={m:<4}" for m in (5, 10, 20, 40, 80, 160)))
for D in (1024, 2048, 4096, 10000):
    values = rng.choice([-1, 1], size=(V, D)).astype(np.float32)
    row = []
    for m in (5, 10, 20, 40, 80, 160):
        ok = tot = 0
        for _ in range(trials // 10):
            roles = rng.choice([-1, 1], size=(m, D)).astype(np.float32)
            idx = rng.integers(0, V, size=m)
            rec = (roles * values[idx]).sum(axis=0)
            probes = roles * rec  # unbind each role
            pred = (probes @ values.T).argmax(axis=1)
            ok += (pred == idx).sum()
            tot += m
        row.append(ok / tot)
    print(f"{D:>6} " + " ".join(f"{x:<6.3f}" for x in row))
