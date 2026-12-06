"""Entity-resolution head-to-head, step 1 of 2: build records, field matrices, HDC vectors and dense embeddings (system Python + GPU).

Datasets (each: a query side and a reference side; ground truth = published matches):
  abt-buy, amazon-google, dblp-acm, dblp-scholar   Leipzig benchmarks (CC BY 4.0), one query per left record that has a match
  synthetic-1m                                     1,000,000 Faker (en_US, seed 0) people; 10,000 queries = corrupted copies
  synthetic-1m-heavy                               the same references and query sources, with every field of every query corrupted
  multiscript-1m                                   the same 1M Faker population with Wikidata people (English label) placed in random
                                                   slots; queries give the native-script label romanized by unidecode, plus date of
                                                   birth and gender each blank half the time, every other field blank
  numeric-cover                                    Covertype (581,012 map cells; 10 numeric fields scaled to [0, 1], wilderness area
                                                   and soil type); 10,000 noisy queries: every number gets Gaussian noise (sd 0.5%, NUM_NOISE, of
                                                   the field's 1-99% range), is blanked with probability 0.15 or replaced by another
                                                   record's value with probability 0.05; each category wrong or blank 10% each

Fields: strings -> character trigrams of the normalised value (lower case, alphanumerics, single spaces, padded with spaces);
numbers (year, price) -> one of 32 levels (quantiles of the reference side); categorical (state, gender) -> exact value.
Everything downstream is built from one representation per field:
  TF[f]   sparse trigram count matrix per string field (rows L2-normalised) -> exact field-match score = sum_f cos + level terms
  HDC     value hv = sign(TF[f] @ ITEM) for strings, level hv for numbers, random hv for categories; record = sum_f ROLE[f] * value
          (raw sums, |entry| <= number of fields, so int8 would hold them; stored as float16 for the Lance index); D = 1024 and 4096
  sign    sign(record) bits (ties to +1), for a Hamming index
  dense   bge-small-en-v1.5 (cached locally) embedding of "field: value; ..." text, L2-normalised (384-d)
  tokens  word tokens of every field (for token blocking), as a sparse binary matrix

Synthetic corruption (per query, 2 to 4 operations drawn at random): a typo in a string field (insert / delete / substitute /
transpose one character, up to twice), a missing field, first and last name swapped, day and month of birth swapped, birth year
off by one, one digit of zip or phone changed.
Heavy corruption (synthetic-1m-heavy; every field of every query): each word of first, last, street and city gets a typo with
probability 0.5 (at least one word per field); zip and phone always get one digit changed, plus an adjacent-digit swap half
the time; date of birth always gets one of day/month swap, year +-1 or one digit changed; state is replaced by a random state
or blanked half the time, gender blanked half the time; then first and last are swapped in 30% of queries and every field is
blanked with probability 0.1.
"""
import os
import re
import sys
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
LEIPZIG = os.path.join(HERE, "..", "phase1", "data")
OUT = os.path.join(HERE, "data", "er")
LEVELS = 32
dev = "cuda"


def norm(s):
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    s = str(s).lower()
    s = re.sub(r"[^0-9a-z]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def to_float(v):
    try:
        x = float(str(v).replace("$", "").replace(",", "").split()[0])
        return x if np.isfinite(x) and x > 0 else np.nan
    except Exception:
        return np.nan


def load_leipzig(name):
    rd = lambda p: pd.read_csv(os.path.join(LEIPZIG, p), encoding="latin1")
    if name == "abt-buy":
        L, R, M = rd("Abt-Buy/Abt.csv"), rd("Abt-Buy/Buy.csv"), rd("Abt-Buy/abt_buy_perfectMapping.csv")
        lk, rk = "idAbt", "idBuy"
        Lf = {"name": L["name"], "description": L["description"], "price": L["price"]}
        Rf = {"name": R["name"], "description": R["description"], "price": R["price"]}
        schema = {"name": "str", "description": "str", "price": "num"}
    elif name == "amazon-google":
        base = "Amazon-GoogleProducts/"
        L, R, M = rd(base + "Amazon.csv"), rd(base + "GoogleProducts.csv"), rd(base + "Amzon_GoogleProducts_perfectMapping.csv")
        lk, rk = "idAmazon", "idGoogleBase"
        Lf = {"name": L["title"], "description": L["description"], "manufacturer": L["manufacturer"], "price": L["price"]}
        Rf = {"name": R["name"], "description": R["description"], "manufacturer": R["manufacturer"], "price": R["price"]}
        schema = {"name": "str", "description": "str", "manufacturer": "str", "price": "num"}
    else:
        if name == "dblp-acm":
            L, R, M = rd("DBLP-ACM/DBLP2.csv"), rd("DBLP-ACM/ACM.csv"), rd("DBLP-ACM/DBLP-ACM_perfectMapping.csv")
            lk, rk = "idDBLP", "idACM"
        else:
            L, R, M = rd("DBLP-Scholar/DBLP1.csv"), rd("DBLP-Scholar/Scholar.csv"), rd("DBLP-Scholar/DBLP-Scholar_perfectMapping.csv")
            lk, rk = "idDBLP", "idScholar"
            R.columns = ["id"] + list(R.columns[1:])
        Lf = {c: L[c] for c in ("title", "authors", "venue", "year")}
        Rf = {c: R[c] for c in ("title", "authors", "venue", "year")}
        schema = {"title": "str", "authors": "str", "venue": "str", "year": "num"}
    lid = {v: i for i, v in enumerate(L["id"].astype(str))}
    rid = {v: i for i, v in enumerate(R["id"].astype(str))}
    truth = {}
    for a, b in zip(M[lk].astype(str), M[rk].astype(str)):
        if a in lid and b in rid:
            truth.setdefault(lid[a], set()).add(rid[b])
    qidx = np.array(sorted(truth))
    Lf = {k: [v for v in pd.Series(col).iloc[qidx]] for k, col in Lf.items()}
    Rf = {k: list(col) for k, col in Rf.items()}
    truth_list = [sorted(truth[i]) for i in qidx]
    return Lf, Rf, schema, truth_list


def typo(s, r):
    if len(s) < 2:
        return s
    s = list(s)
    for _ in range(r.integers(1, 3)):
        op, i = r.integers(4), r.integers(len(s))
        alpha = "abcdefghijklmnopqrstuvwxyz"
        if op == 0:
            s.insert(i, alpha[r.integers(26)])
        elif op == 1 and len(s) > 2:
            del s[i]
        elif op == 2:
            s[i] = alpha[r.integers(26)]
        elif i + 1 < len(s):
            s[i], s[i + 1] = s[i + 1], s[i]
    return "".join(s)


def heavy_corrupt(Q, j, r, states):
    for f in ("first", "last", "street", "city"):
        w = str(Q[f][j]).lower().split()
        if not w:
            continue
        hit = r.random(len(w)) < 0.5
        hit[r.integers(len(w))] = True
        Q[f][j] = " ".join(typo(x, r) if h and len(x) >= 2 else x for x, h in zip(w, hit))
    for f in ("zip", "phone"):
        d = list(str(Q[f][j]))
        if d:
            k = r.integers(len(d))
            d[k] = str((int(d[k]) + r.integers(1, 10)) % 10) if d[k].isdigit() else str(r.integers(10))
            if r.random() < 0.5 and len(d) > 1:
                k = r.integers(len(d) - 1)
                d[k], d[k + 1] = d[k + 1], d[k]
            Q[f][j] = "".join(d)
    y, m, d = Q["dob"][j].split("-")
    op = r.integers(3)
    if op == 0 and int(d) <= 12 and d != m:
        Q["dob"][j] = f"{y}-{d}-{m}"
    elif op <= 1:
        Q["dob"][j] = f"{int(y) + (1 if r.random() < 0.5 else -1)}-{m}-{d}"
    else:
        s = list(Q["dob"][j])
        k = [i for i, c in enumerate(s) if c.isdigit()][r.integers(8)]
        s[k] = str((int(s[k]) + r.integers(1, 10)) % 10)
        Q["dob"][j] = "".join(s)
    if r.random() < 0.5:
        Q["state"][j] = states[r.integers(len(states))] if r.random() < 0.5 else ""
    if r.random() < 0.5:
        Q["gender"][j] = ""
    if r.random() < 0.3:
        Q["first"][j], Q["last"][j] = Q["last"][j], Q["first"][j]
    for f in Q:
        if r.random() < 0.1:
            Q[f][j] = ""


def population(n):
    from faker import Faker

    fk = Faker("en_US")
    Faker.seed(0)
    t0 = time.time()
    cols = {k: [] for k in ("first", "last", "street", "city", "state", "zip", "dob", "phone", "gender")}
    for i in range(n):
        g = "f" if i % 2 else "m"
        cols["first"].append(fk.first_name_female() if g == "f" else fk.first_name_male())
        cols["last"].append(fk.last_name())
        cols["street"].append(fk.street_address())
        cols["city"].append(fk.city())
        cols["state"].append(fk.state_abbr())
        cols["zip"].append(fk.zipcode())
        cols["dob"].append(fk.date_of_birth(minimum_age=18, maximum_age=90).isoformat())
        cols["phone"].append(re.sub(r"\D", "", fk.phone_number())[-10:])
        cols["gender"].append(g)
    print(f"generated {n} people in {time.time() - t0:.0f} s", flush=True)
    return cols


LATIN = re.compile(r"^[A-Za-z][A-Za-z .'-]*$")


def native_ok(s):
    letters = [c for c in s if c.isalpha()]
    return (len(letters) >= 2 and sum(not c.isascii() for c in letters) >= 0.8 * len(letters)
            and not re.search(r"[0-9()\[\],]", s))


def multiscript(n=1_000_000, per_lang=1000):
    from unidecode import unidecode

    W = pd.read_csv(os.path.join(HERE, "data", "er_src", "wikidata_names.tsv"), sep="\t", dtype=str, keep_default_na=False, quoting=3)
    W = W[W["en"].map(lambda s: bool(LATIN.match(s)) and 2 <= len(s.split()) <= 4) & W["native"].map(native_ok)]
    W = W.assign(key=W["en"].str.lower()).drop_duplicates("key", keep=False)  # names shared by two people are ambiguous: dropped
    print("usable name pairs per language:", W.groupby("lang").size().to_dict(), flush=True)
    cols = population(n)
    r = np.random.default_rng(2)
    slots = r.choice(n, len(W), replace=False)
    for k, (en, slot) in enumerate(zip(W["en"], slots)):
        parts = en.split()
        cols["first"][slot], cols["last"][slot] = " ".join(parts[:-1]), parts[-1]
    R = {"name": [f"{a} {b}" for a, b in zip(cols["first"], cols["last"])]}
    for f in ("street", "city", "state", "zip", "dob", "phone", "gender"):
        R[f] = cols[f]
    W = W.assign(slot=slots).reset_index(drop=True)
    pick = np.concatenate([r.permutation(np.flatnonzero(W["lang"].values == l))[:per_lang] for l in sorted(W["lang"].unique())])
    pick = r.permutation(pick)  # languages mixed, so any prefix of the queries covers all of them
    Q = {f: [""] * len(pick) for f in R}
    native, lang = [], []
    for j, w in enumerate(pick):
        slot = int(W["slot"][w])
        Q["name"][j] = unidecode(W["native"][w])
        if r.random() < 0.5:
            Q["dob"][j] = R["dob"][slot]
        if r.random() < 0.5:
            Q["gender"][j] = R["gender"][slot]
        native.append(W["native"][w])
        lang.append(W["lang"][w])
    schema = {"name": "str", "street": "str", "city": "str", "state": "cat", "zip": "str", "dob": "str", "phone": "str", "gender": "cat"}
    truth = [[int(W["slot"][w])] for w in pick]
    return Q, R, schema, truth, {"native": native, "lang": lang}


NOISE = float(os.environ.get("NUM_NOISE", "0.005"))  # Gaussian noise sd as a fraction of the 1-99% range
NUM_FIELDS = ["elevation", "aspect", "slope", "h_hydro", "v_hydro", "h_road", "hill_9am", "hill_noon", "hill_3pm", "h_fire"]


def numeric_cover(nq=10_000):
    X = np.load(os.path.join(HERE, "data", "covertype.npz"), allow_pickle=True)["X"].astype(np.float64)
    n = len(X)
    R = {f: X[:, k].copy() for k, f in enumerate(NUM_FIELDS)}
    R["wilderness"] = [str(v) for v in X[:, 10:14].argmax(1)]
    R["soil"] = [str(v) for v in X[:, 14:54].argmax(1)]
    r = np.random.default_rng(3)
    src = r.choice(n, nq, replace=False)
    Q = {}
    for f in NUM_FIELDS:
        x = R[f][src].copy()
        lo, hi = np.quantile(R[f], [0.01, 0.99])
        x = np.clip(x + r.normal(0, NOISE * (hi - lo), nq), 0, 1)
        gross = r.random(nq) < 0.05
        x[gross] = R[f][r.integers(0, n, gross.sum())]
        x[r.random(nq) < 0.15] = np.nan
        Q[f] = x
    for f, k in (("wilderness", 4), ("soil", 40)):
        v = [R[f][i] for i in src]
        u = r.random(nq)
        Q[f] = [str(r.integers(k)) if a < 0.1 else ("" if a < 0.2 else b) for a, b in zip(u, v)]
    schema = {f: "num" for f in NUM_FIELDS}
    schema.update(wilderness="cat", soil="cat")
    truth = [[int(i)] for i in src]
    return Q, R, schema, truth, {"numeric": True, "no_dense": True}


def synthetic(n=1_000_000, nq=10_000, heavy=False):
    cols = population(n)
    r = np.random.default_rng(1)
    qsrc = r.choice(n, nq, replace=False)
    Q = {k: [v[i] for i in qsrc] for k, v in cols.items()}
    string_fields = ["first", "last", "street", "city", "zip", "phone"]
    states = sorted(set(cols["state"]))
    for j in range(nq):
        if heavy:
            heavy_corrupt(Q, j, r, states)
            continue
        for _ in range(r.integers(2, 5)):
            op = r.integers(6)
            if op == 0:
                f = string_fields[r.integers(len(string_fields))]
                Q[f][j] = typo(str(Q[f][j]).lower(), r)
            elif op == 1:
                f = list(Q)[r.integers(len(Q))]
                Q[f][j] = ""
            elif op == 2:
                Q["first"][j], Q["last"][j] = Q["last"][j], Q["first"][j]
            elif op == 3 and Q["dob"][j]:
                y, m, d = Q["dob"][j].split("-")
                if int(d) <= 12:
                    Q["dob"][j] = f"{y}-{d}-{m}"
            elif op == 4 and Q["dob"][j]:
                y, m, d = Q["dob"][j].split("-")
                Q["dob"][j] = f"{int(y) + (1 if r.random() < 0.5 else -1)}-{m}-{d}"
            else:
                f = "zip" if r.random() < 0.5 else "phone"
                s = list(str(Q[f][j]))
                if s:
                    s[r.integers(len(s))] = str(r.integers(10))
                    Q[f][j] = "".join(s)
    schema = {"first": "str", "last": "str", "street": "str", "city": "str", "state": "cat", "zip": "str", "dob": "str",
              "phone": "str", "gender": "cat"}
    truth = [[int(i)] for i in qsrc]
    return Q, cols, schema, truth


def trigram_matrix(values, vocab, grow):
    rows, cols_, data = [], [], []
    for i, v in enumerate(values):
        s = norm(v)
        if not s:
            continue
        s = f" {s} "
        cnt = {}
        for k in range(len(s) - 2):
            t = s[k : k + 3]
            if t not in vocab:
                if not grow:
                    continue
                vocab[t] = len(vocab)
            cnt[vocab[t]] = cnt.get(vocab[t], 0) + 1
        for c, x in cnt.items():
            rows.append(i)
            cols_.append(c)
            data.append(x)
    return rows, cols_, data


def build(name):
    t0 = time.time()
    extra = None
    if name == "multiscript-1m":
        Qf, Rf, schema, truth, extra = multiscript()
    elif name == "numeric-cover":
        Qf, Rf, schema, truth, extra = numeric_cover()
    elif name.startswith("synthetic-1m"):
        Qf, Rf, schema, truth = synthetic(heavy=name.endswith("heavy"))
    else:
        Qf, Rf, schema, truth = load_leipzig(name)
    nq, nr = len(truth), len(next(iter(Rf.values())))
    out = os.path.join(OUT, name)
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(7)
    fields = list(schema)
    np.save(os.path.join(out, "truth.npy"), np.array([np.array(t + [-1] * (60 - len(t)))[:60] for t in truth]))
    if extra and "lang" in extra:
        np.save(os.path.join(out, "lang_q.npy"), np.array(extra["lang"]))
    vocab = {}
    tf = {}
    for f in fields:
        if schema[f] == "str":
            rR = trigram_matrix(Rf[f], vocab, True)
            rQ = trigram_matrix(Qf[f], vocab, True)
            tf[f] = (rQ, rR)
    V = len(vocab)
    for f, (rQ, rR) in tf.items():
        for side, (r_, c_, d_), n in (("q", rQ, nq), ("r", rR, nr)):
            M = sp.csr_matrix((np.array(d_, np.float32), (r_, c_)), shape=(n, V))
            nrm = np.sqrt(np.asarray(M.multiply(M).sum(1)).ravel()) + 1e-12
            M = sp.diags(1 / nrm) @ M
            sp.save_npz(os.path.join(out, f"tf_{f}_{side}.npz"), M.tocsr())
    lev = {}
    for f in fields:
        if schema[f] == "num":
            raw = isinstance(Rf[f], np.ndarray)  # already numbers (numeric-cover): no parsing, no log transform
            tr = (lambda x: x) if raw else np.log1p
            xr = Rf[f].astype(float) if raw else np.array([to_float(v) for v in Rf[f]])
            xq = np.asarray(Qf[f], dtype=float) if raw else np.array([to_float(v) for v in Qf[f]])
            if raw:
                np.save(os.path.join(out, f"num_{f}_q.npy"), xq)
                np.save(os.path.join(out, f"num_{f}_r.npy"), xr)
            xs = tr(xr[~np.isnan(xr)])
            edges = np.unique(np.quantile(xs, np.linspace(0, 1, LEVELS + 1)[1:-1]))
            spread = (LEVELS - 1) / max(len(edges), 1)
            to_lv = lambda x: np.where(np.isnan(x), -1, np.round(np.searchsorted(edges, tr(np.nan_to_num(x)), side="right") * spread)).astype(np.int64)
            lev[f] = (to_lv(xq), to_lv(xr))
            np.save(os.path.join(out, f"lev_{f}_q.npy"), lev[f][0])
            np.save(os.path.join(out, f"lev_{f}_r.npy"), lev[f][1])
        elif schema[f] == "cat":
            vals = sorted(set(map(str, Rf[f])) | set(map(str, Qf[f])))
            vi = {v: i for i, v in enumerate(vals)}
            cq = np.array([vi[str(v)] if str(v) else -1 for v in Qf[f]])
            cr = np.array([vi[str(v)] if str(v) else -1 for v in Rf[f]])
            cq[[not str(v) for v in Qf[f]]] = -1
            np.save(os.path.join(out, f"cat_{f}_q.npy"), cq)
            np.save(os.path.join(out, f"cat_{f}_r.npy"), cr)
            lev[f] = (cq, cr, len(vals))
    if extra and extra.get("numeric"):  # plain-numbers baseline: z-scores (missing -> 0, the mean) + one-hot categories
        for side, F, n in (("q", Qf, nq), ("r", Rf, nr)):
            cols = []
            for f in fields:
                if schema[f] == "num":
                    x = np.asarray(F[f], dtype=float)
                    mu, sd = np.nanmean(Rf[f]), np.nanstd(Rf[f]) + 1e-12
                    cols.append(np.nan_to_num((x - mu) / sd)[:, None])
                else:
                    k = lev[f][2]
                    v = lev[f][0 if side == "q" else 1]
                    oh = np.zeros((n, k))
                    oh[np.arange(n)[v >= 0], v[v >= 0]] = 1
                    cols.append(oh)
            np.save(os.path.join(out, f"zs_{side}.npy"), np.hstack(cols).astype(np.float32))
    print(f"{name}: {nq} queries, {nr} references, {V} trigrams, fields {fields}; built in {time.time() - t0:.0f} s", flush=True)

    # HDC records
    for D in (1024, 4096):
        g = torch.Generator(device="cpu").manual_seed(11)
        item = (torch.randint(0, 2, (V, D), generator=g) * 2 - 1).to(dev, torch.float16)
        roles = {f: (torch.randint(0, 2, (D,), generator=g) * 2 - 1).to(dev, torch.float16) for f in fields}
        base = (torch.randint(0, 2, (D,), generator=g) * 2 - 1).to(dev)
        flips = torch.randperm(D, generator=g).to(dev)
        level_hv = torch.empty(LEVELS, D, device=dev)
        for q in range(LEVELS):
            row = base.clone().float()
            row[flips[: q * (D // 2) // (LEVELS - 1)]] *= -1
            level_hv[q] = row
        level_hv = level_hv.half()
        cat_hv = {f: (torch.randint(0, 2, (lev[f][2], D), generator=g) * 2 - 1).to(dev, torch.float16) for f in fields if schema[f] == "cat"}
        for side, n in (("q", nq), ("r", nr)):
            rec = np.zeros((n, D), dtype=np.int8)
            chunk = 50_000
            for a in range(0, n, chunk):
                b = min(n, a + chunk)
                acc = torch.zeros(b - a, D, device=dev, dtype=torch.float16)
                for f in fields:
                    if schema[f] == "str":
                        M = sp.load_npz(os.path.join(out, f"tf_{f}_{side}.npz"))[a:b].tocoo()
                        T = torch.sparse_coo_tensor(np.vstack([M.row, M.col]), M.data, (b - a, V)).to(dev).float()
                        hv = torch.sign(torch.sparse.mm(T, item.float()))
                    elif schema[f] == "num":
                        lv = torch.tensor(lev[f][0 if side == "q" else 1][a:b], device=dev)
                        hv = level_hv[lv.clamp(min=0)].float() * (lv >= 0)[:, None]
                    else:
                        cv = torch.tensor(lev[f][0 if side == "q" else 1][a:b], device=dev)
                        hv = cat_hv[f][cv.clamp(min=0)].float() * (cv >= 0)[:, None]
                    acc += (hv * roles[f].float()).half()
                rec[a:b] = acc.cpu().numpy().astype(np.int8)
            np.save(os.path.join(out, f"hdc{D}_{side}.npy"), rec)
        print(f"  HDC D={D} done ({time.time() - t0:.0f} s)", flush=True)

    if not (extra and extra.get("no_dense")):
        # dense embeddings
        from transformers import AutoModel, AutoTokenizer

        tok = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5")
        model = AutoModel.from_pretrained("BAAI/bge-small-en-v1.5").to(dev).half().eval()

        def text(F, i):
            return "; ".join(f"{f}: {F[f][i]}" for f in fields if norm(F[f][i]))

        for side, F, n in (("q", Qf, nq), ("r", Rf, nr)):
            E = np.empty((n, 384), dtype=np.float16)
            bs = 512
            with torch.no_grad():
                for a in range(0, n, bs):
                    b = min(n, a + bs)
                    enc = tok([text(F, i) for i in range(a, b)], padding=True, truncation=True, max_length=128, return_tensors="pt").to(dev)
                    o = model(**enc).last_hidden_state[:, 0]
                    E[a:b] = torch.nn.functional.normalize(o.float(), dim=1).cpu().numpy()
            np.save(os.path.join(out, f"dense_{side}.npy"), E)
        print(f"  dense done ({time.time() - t0:.0f} s)", flush=True)
        if extra and "native" in extra:  # multilingual model, query side reads the native-script name (no romanization)
            tok = AutoTokenizer.from_pretrained("intfloat/multilingual-e5-small")
            model = AutoModel.from_pretrained("intfloat/multilingual-e5-small").to(dev).half().eval()
            Qn = dict(Qf, name=extra["native"])
            for side, F, n in (("q", Qn, nq), ("r", Rf, nr)):
                E = np.empty((n, 384), dtype=np.float16)
                with torch.no_grad():
                    for a in range(0, n, 512):
                        b = min(n, a + 512)
                        texts = ["query: " + "; ".join(f"{f}: {F[f][i]}" for f in fields if str(F[f][i]).strip()) for i in range(a, b)]
                        enc = tok(texts, padding=True, truncation=True, max_length=128, return_tensors="pt").to(dev)
                        h = model(**enc).last_hidden_state.float()
                        m = enc["attention_mask"][..., None].float()
                        E[a:b] = torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=1).cpu().numpy()
                np.save(os.path.join(out, f"dense_ml_{side}.npy"), E)
            print(f"  multilingual dense done ({time.time() - t0:.0f} s)", flush=True)

    # word tokens for blocking (all fields)
    tv = {}
    for side, F, n in (("r", Rf, nr), ("q", Qf, nq)):
        rows, cols_ = [], []
        for i in range(n):
            toks = set()
            for f in fields:
                s = norm(F[f][i])
                for w in s.split():
                    if len(w) >= 2:
                        toks.add(f"{w}")
            for w in toks:
                if w not in tv:
                    if side == "q":
                        continue
                    tv[w] = len(tv)
                rows.append(i)
                cols_.append(tv[w])
        sp.save_npz(os.path.join(out, f"tok_{side}.npz"), sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols_)), shape=(n, max(len(tv), 1))))
    import json

    json.dump({"schema": schema, "nq": nq, "nr": nr, "V": V}, open(os.path.join(out, "meta.json"), "w"))
    print(f"  tokens done ({time.time() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    for name in sys.argv[1].split(","):
        build(name)
