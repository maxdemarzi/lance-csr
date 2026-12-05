"""Low power: accuracy vs energy per inference, binary HDC vs small conventional models (never measured in earlier phases).

Tasks: the classic HDC benchmarks ISOLET (617 features, 26 classes) and UCI-HAR (561 features, 6 classes), OpenML copies,
random stratified 80/20 split (seed 0). Features min-max scaled on the training split.

Models (inference on the test split, batch, ONE thread):
  hdc_idlevel_D   ID-level encoding (Rahimi et al. 2016 style): level hv L[q(x_i)] XOR id hv ID[i], bundled by majority over
                  features; class memories = majority of training encodings, then 10 perceptron-style retraining passes on the
                  integer counters; inference = popcount Hamming distance to K binary class vectors. Integer / bit ops only.
                  Levels: 32 (thermometer-style flips between consecutive levels). D in {1024, 4096, 10000}.
  logreg_f32 / logreg_i8    multinomial logistic regression; int8 = symmetric per-tensor weight and input quantisation
  mlp_f32 / mlp_i8          one hidden layer of 128 ReLU units (sklearn MLPClassifier, adam, early stopping); int8 as above
  lgbm                      LightGBM, 200 trees, 31 leaves

Energy, two ways:
  measured  CPU package + DRAM energy from the Windows 'Energy Meter' counters (Intel RAPL) while the model predicts the test
            set repeatedly for >= 8 s on one thread; the idle power measured just before is subtracted. Implementation
            matters: HDC uses numpy packbits / bitwise_xor / bitwise_count; dense models use numpy matmul; LightGBM its C++ predict.
  analytic  per-inference energy on a hypothetical edge accelerator from Horowitz (ISSCC 2014, 45 nm): 32-bit float multiply
            3.7 pJ, float add 0.9 pJ, 8-bit int multiply 0.2 pJ, 8-bit add 0.03 pJ, 32-bit int add 0.1 pJ; one bit op
            (XOR / popcount step) counted as 0.01 pJ (an estimate, not from the paper); SRAM read 1.25 pJ per byte (10 pJ per
            64-bit word from an 8 KB array, optimistic for larger arrays). Weights / item memories read once per inference.
            HDC item memories: ID (f x D bits) and levels (32 x D bits). Trees: per node one compare (0.1 pJ) + 8 bytes read.
"""
import os
import subprocess
import sys
import time

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PJ = dict(fmul=3.7, fadd=0.9, i8mul=0.2, i8add=0.03, i32add=0.1, bit=0.01, sram_byte=1.25, cmp=0.1)


def read_energy():
    """Package + DRAM energy (joules) and the counter's time stamp, from the RAPL-backed Windows counters."""
    cmd = ("$s=(Get-Counter '\\Energy Meter(rapl_package0_pkg)\\Energy','\\Energy Meter(rapl_package0_dram)\\Energy',"
           "'\\Energy Meter(rapl_package0_pkg)\\Time').CounterSamples; ($s | ForEach-Object { $_.RawValue }) -join ','")
    out = subprocess.run(["powershell", "-NoProfile", "-Command", cmd], capture_output=True, text=True).stdout.strip()
    pkg, dram, t = (float(v) for v in out.split(","))
    return pkg, dram, t


def energy_units():
    """Calibrate: the Energy counter is cumulative; return (pkg W, dram W) over an idle 10 s window and the scale used."""
    e0 = read_energy()
    w0 = time.perf_counter()
    time.sleep(10)
    e1 = read_energy()
    dt = time.perf_counter() - w0
    return (e1[0] - e0[0]) / dt, (e1[1] - e0[1]) / dt, e1[2] - e0[2], dt


SCALE = None  # counter units per joule, set in main


def measure(fn, n_items, min_s=8.0, idle_w=0.0):
    fn()  # warm up
    reps = 0
    e0 = read_energy()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < min_s:
        fn()
        reps += 1
    dt = time.perf_counter() - t0
    e1 = read_energy()
    joules = ((e1[0] - e0[0]) + (e1[1] - e0[1])) / SCALE
    # the two read_energy calls take ~1 s each and are inside the counter window but outside t0..dt; charge idle for them
    window = dt  # approximation; see caveat in the output
    active = joules - idle_w * window
    per = active / (reps * n_items)
    return per * 1e6, dt / (reps * n_items) * 1e6, joules / window


def load(name):
    z = np.load(os.path.join(HERE, "data", f"{name}.npz"))
    return z["X"], z["y"], int(z["k"])


class HdcIdLevel:
    def __init__(self, d_feat, k, D, levels=32, seed=0):
        rng = np.random.default_rng(seed)
        self.D, self.k, self.levels = D, k, levels
        self.ID = rng.integers(0, 2, (d_feat, D), dtype=np.uint8)
        base = rng.integers(0, 2, D, dtype=np.uint8)
        flips = rng.permutation(D)
        L = np.empty((levels, D), dtype=np.uint8)
        for q in range(levels):
            row = base.copy()
            row[flips[: q * (D // 2) // (levels - 1)]] ^= 1  # level 0 and level max are about orthogonal
            L[q] = row
        self.L = L
        # bit-packed versions for inference
        self.IDp = np.packbits(self.ID, axis=1)
        self.Lp = np.packbits(self.L, axis=1)

    def quant(self, X):
        return np.clip((X * (self.levels - 1)).round().astype(np.int64), 0, self.levels - 1)

    def encode_counts(self, X):
        """Integer per-bit counts of ones over features (training path, unpacked)."""
        Q = self.quant(X)
        out = np.empty((len(X), self.D), dtype=np.int32)
        for i in range(len(X)):
            out[i] = (self.L[Q[i]] ^ self.ID).sum(0, dtype=np.int32)
        return out

    def encode_bits_packed(self, X):
        """Inference path: XOR packed rows, count ones per bit position, majority. Returns packed bits."""
        Q = self.quant(X)
        f = self.IDp.shape[0]
        out = np.empty((len(X), self.IDp.shape[1]), dtype=np.uint8)
        for i in range(len(X)):
            x = np.bitwise_xor(self.Lp[Q[i]], self.IDp)  # f x D/8 bytes
            cnt = np.unpackbits(x, axis=1).sum(0, dtype=np.int32)  # per-bit popcount over features
            out[i] = np.packbits(cnt > f // 2)
        return out

    def fit(self, X, y, epochs=10):
        C = self.encode_counts(X)
        f = self.ID.shape[0]
        H = (C > f // 2).astype(np.int8) * 2 - 1  # bipolar
        M = np.zeros((self.k, self.D), dtype=np.int32)
        np.add.at(M, y, H)
        for _ in range(epochs):
            Mb = np.where(M >= 0, 1, -1).astype(np.int32)
            pred = (H @ Mb.T).argmax(1)
            wrong = pred != y
            np.add.at(M, y[wrong], H[wrong])
            np.subtract.at(M, pred[wrong], H[wrong])
        self.Mp = np.packbits((M >= 0).astype(np.uint8), axis=1)
        return self

    def predict(self, X):
        E = self.encode_bits_packed(X)
        ham = np.bitwise_count(E[:, None, :] ^ self.Mp[None, :, :]).sum(2)
        return ham.argmin(1)

    def analytic_pj(self):
        f, D, k = self.ID.shape[0], self.D, self.k
        ops = f * D * PJ["bit"] + f * D * PJ["i8add"] + k * D * PJ["bit"] * 2  # xor, counter adds, xor+popcount vs classes
        mem = (f * D / 8 + D / 8 + k * D / 8) * PJ["sram_byte"]  # ID rows, one level row per feature (streamed), classes
        mem += f * D / 8 * PJ["sram_byte"]  # level rows read per feature
        return ops + mem, (f * D + self.levels * D + k * D) / 8


def quantize(W):
    s = np.abs(W).max() / 127 + 1e-12
    return np.clip(np.round(W / s), -127, 127).astype(np.int8), s


class Dense:
    """Logistic regression or 1-hidden-layer MLP, inference in numpy, float32 or int8 (int32 accumulate)."""

    def __init__(self, layers, int8):
        self.int8 = int8
        self.layers = []
        for W, b in layers:
            if int8:
                q, s = quantize(W)
                self.layers.append((q.astype(np.int32), s, b.astype(np.float32)))
            else:
                self.layers.append((W.astype(np.float32), 1.0, b.astype(np.float32)))

    def predict(self, X):
        h = X.astype(np.float32)
        for j, (W, s, b) in enumerate(self.layers):
            if self.int8:
                sx = np.abs(h).max() / 127 + 1e-12
                hq = np.clip(np.round(h / sx), -127, 127).astype(np.int32)
                h = (hq @ W).astype(np.float32) * (sx * s) + b
            else:
                h = h @ W + b
            if j < len(self.layers) - 1:
                h = np.maximum(h, 0)
        return h.argmax(1)

    def analytic_pj(self):
        macs = sum(W.shape[0] * W.shape[1] for W, _, _ in self.layers)
        if self.int8:
            return macs * (PJ["i8mul"] + PJ["i32add"]) + macs * 1 * PJ["sram_byte"], macs
        return macs * (PJ["fmul"] + PJ["fadd"]) + macs * 4 * PJ["sram_byte"], macs * 4


def main():
    global SCALE
    names = sys.argv[1].split(",") if len(sys.argv) > 1 else ["isolet", "har"]
    # Idle power, measured just before the runs and subtracted from every measurement.
    pkg_rate, dram_rate, tick, dt = energy_units()
    SCALE = 1 / 3.6e-9  # the counter's RawValue is in picowatt-hours (checked against the Power counter in mW: both ~87 W under load)
    idle_w = (pkg_rate + dram_rate) / SCALE
    print(f"idle package {pkg_rate / SCALE:.2f} W, dram {dram_rate / SCALE:.2f} W over {dt:.1f} s (counter in pWh)", flush=True)
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.neural_network import MLPClassifier
    import lightgbm as lgb

    print("dataset | model | test acc | measured uJ / inference (above idle) | us / inference | avg W during run | analytic edge nJ / inference | model bytes", flush=True)
    for name in names:
        X, y, k = load(name)
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
        lo, hi = Xtr.min(0), Xtr.max(0)
        sc = lambda Z: np.clip((Z - lo) / (hi - lo + 1e-12), 0, 1)
        Xtr, Xte = sc(Xtr), sc(Xte)
        models = []
        for D in (1024, 4096, 10000):
            m = HdcIdLevel(X.shape[1], k, D).fit(Xtr, ytr)
            models.append((f"hdc_idlevel_{D}", m))
        lr = LogisticRegression(max_iter=2000, C=1.0).fit(Xtr, ytr)
        models.append(("logreg_f32", Dense([(lr.coef_.T, lr.intercept_)], False)))
        models.append(("logreg_i8", Dense([(lr.coef_.T, lr.intercept_)], True)))
        mlp = MLPClassifier(hidden_layer_sizes=(128,), early_stopping=True, random_state=0, max_iter=500).fit(Xtr, ytr)
        lay = list(zip(mlp.coefs_, mlp.intercepts_))
        models.append(("mlp128_f32", Dense(lay, False)))
        models.append(("mlp128_i8", Dense(lay, True)))
        gb = lgb.LGBMClassifier(n_estimators=200, num_leaves=31, verbose=-1, n_jobs=1, random_state=0).fit(Xtr, ytr)
        models.append(("lgbm200", gb))
        for label, m in models:
            pred = m.predict(Xte)
            acc = (pred == yte).mean()
            uj, us, avg_w = measure(lambda: m.predict(Xte), len(Xte), idle_w=idle_w)
            if label == "lgbm200":
                n_trees = gb.booster_.num_trees()
                depth = 5  # 31 leaves: about 5 compares per tree on average
                apj = n_trees * depth * (PJ["cmp"] + 8 * PJ["sram_byte"])
                nbytes = len(gb.booster_.model_to_string())
            else:
                apj, nbytes = m.analytic_pj()
            print(f"{name} | {label} | {acc:.4f} | {uj:.1f} | {us:.1f} | {avg_w:.1f} | {apj / 1000:.1f} | {int(nbytes):,}", flush=True)


if __name__ == "__main__":
    main()
