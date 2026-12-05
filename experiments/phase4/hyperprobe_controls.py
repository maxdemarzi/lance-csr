"""Hyperdimensional Probe (Bronzini et al., TMLR 2026, arXiv 2509.25045): small reproduction plus the controls its reviewers asked for.

Interpretability claim under test: a VSA probe decodes what an LLM "has in mind". Earlier phases here only asked whether HDC models
explain THEMSELVES; this asks whether HDC helps explain ANOTHER model.

Pipeline, following the authors' code (github.com/Ipazia-AI/hyperprobe; data is CC BY-NC-SA 4.0 and is read from a local clone,
not copied into this repository):
  * docs "A : B = C : D" from their splitted_data.json (train / test splits as published); keep docs whose four words are in
    their features.json codebook. 60,000 training docs sampled from train, 5,000 test docs from test.
  * LLM state: hidden states from the middle layer to the last at the last token; k-means with K=5 over those layer vectors;
    sum of the 5 centroids (their ingest_embeddings + generate_vsa). Training uses the FULL doc (last token = D), probing the
    PARTIAL doc "A : B = C :" (their probe_doc).
  * Target hypervector: MAP bipolar codebook (D=4096, random), target = bundle(A*B, C*D) with ties set to -1 (torchhd's
    behaviour that the HDC Labs review flagged).
  * Probe: their NetworkModel (4096-wide input layer, 2 residual blocks, LayerNorm, tanh output; about 50M parameters for a
    2048-wide LLM), loss BCEWithLogits(pred, (t+1)/2) + 0.1 MSE(pred, t), AdamW. Epochs chosen by validation loss.
  * Decoding: sign(probe(state)) * C (unbind the key), cosine against the whole codebook; precision@1 and @5 for D.
    (The authors search several unbinding combinations and pick the best; one fixed query is the stricter, simpler reading.)

Controls:
  1. LLM correctness: probe precision split by whether the LLM's own top-1 next token is D's first token.
  2. Seen vs unseen pairs: is the {C, D} pair present in any training doc? A probe that memorises pairs fails on unseen ones.
  3. Random LLM: the same pipeline on a randomly initialised copy of the same architecture (Hewitt & Liang style control).
     Whatever a probe recovers from a random network comes from the probe, not from the LLM's knowledge.
  4. Lookup baseline: answer = the word seen most often with C in training docs (no LLM at all).
  5. Plain probe: the same trunk with a softmax over the codebook words, trained to output D on the full-doc state; no VSA.
  6. The LLM's own answer (top-1 next token), i.e. what direct logit reading gives at the final layer.
"""
import json
import os
import re
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

DATA = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser(
    "~/AppData/Local/Temp/claude/s/426765805619/scratchpad/ext/hyperprobe/data")
MODEL = os.environ.get("HP_MODEL", "unsloth/Llama-3.2-1B-Instruct")
N_TRAIN, N_TEST, VSA_D = 60_000, 5_000, 4096
dev = "cuda"
torch.manual_seed(0)
rng = np.random.default_rng(0)

PAT = re.compile(r"^\s*(.+?)\s:\s(.+?)\s=\s(.+?)\s:\s(.+?)\s*$")


def load_docs():
    split = json.load(open(os.path.join(DATA, "splitted_data.json"), encoding="utf-8"))
    feats = {k.lower() for k in json.load(open(os.path.join(DATA, "features.json"), encoding="utf-8"))}
    out = {}
    for name in ("train", "test"):
        rows = []
        for d in split[name]:
            m = PAT.match(d)
            if not m:
                continue
            w = [x.strip() for x in m.groups()]
            if all(x.lower() in feats for x in w) and len({x.lower() for x in w}) == 4:
                rows.append((d, w))
        out[name] = rows
    vocab = sorted(feats)
    return out, vocab


def kmeans_sum(H, K=5, iters=100, seed=101):
    """Batched version of their kmeans_cuda: H [B, L, h]; random K of the L layer vectors as start; returns sum of centroids."""
    B, L, h = H.shape
    g = torch.Generator(device=H.device).manual_seed(seed)
    start = torch.stack([torch.randperm(L, generator=g, device=H.device)[:K] for _ in range(B)])
    C = torch.gather(H, 1, start[:, :, None].expand(B, K, h)).clone()
    for _ in range(iters):
        a = torch.cdist(H, C).argmin(2)  # [B, L]
        oh = torch.nn.functional.one_hot(a, K).float()  # [B, L, K]
        cnt = oh.sum(1)  # [B, K]
        newC = torch.einsum("blk,blh->bkh", oh, H) / cnt.clamp(min=1)[:, :, None]
        newC = torch.where(cnt[:, :, None] > 0, newC, C)  # empty cluster keeps its centroid (theirs would give NaN)
        if torch.allclose(newC, C):
            break
        C = newC
    return C.sum(1)


@torch.no_grad()
def states(model, tok, texts, targets_first_id=None, bs=128):
    """Per text: k-means-summed state over layers mid..L at the last token; also the LLM's top-1 next-token id."""
    L = model.config.num_hidden_layers
    mid = L // 2
    outs, top1 = [], []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i : i + bs], return_tensors="pt", padding=True).to(dev)
        o = model(**enc, output_hidden_states=True)
        hs = torch.stack(o.hidden_states[mid:], 1)[:, :, -1].float()  # left padding: -1 is the last real token
        outs.append(kmeans_sum(hs).cpu())
        top1.append(o.logits[:, -1].argmax(-1).cpu())
    return torch.cat(outs), torch.cat(top1)


class Probe(nn.Module):
    def __init__(self, din, dout, width=4096):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(din, width), nn.LayerNorm(width), nn.GELU())
        self.blocks = nn.ModuleList([nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.LayerNorm(width)) for _ in range(2)])
        self.scales = nn.ParameterList([nn.Parameter(torch.tensor(0.1)) for _ in range(2)])
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, dout))

    def forward(self, x):
        x = self.inp(x)
        for b, s in zip(self.blocks, self.scales):
            x = b(x) + x * s
        return self.out(x)


def train(X, Y, kind, epochs=40, bs=256, lr=1e-4):
    """kind 'vsa': Y = bipolar targets, tanh output, their BCE + 0.1 MSE loss. kind 'cls': Y = class ids, cross-entropy."""
    n = len(X)
    perm = torch.randperm(n)
    va, tr = perm[: n // 10], perm[n // 10 :]
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    Xn = ((X - mu) / sd).to(dev)
    Yd = Y.to(dev)
    dout = Y.shape[1] if kind == "vsa" else int(Y.max()) + 1
    net = Probe(X.shape[1], dout if kind == "vsa" else NCLS).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2)
    bce, mse, ce = nn.BCEWithLogitsLoss(), nn.MSELoss(), nn.CrossEntropyLoss()

    def loss_of(idx):
        p = net(Xn[idx])
        if kind == "vsa":
            p = torch.tanh(p)
            t = Yd[idx].float()
            return bce(p, (t + 1) / 2) + 0.1 * mse(p, t)
        return ce(p, Yd[idx])

    best, best_state, bad = 1e9, None, 0
    for ep in range(epochs):
        net.train()
        for j in range(0, len(tr), bs):
            idx = tr[j : j + bs]
            opt.zero_grad()
            loss_of(idx).backward()
            opt.step()
        tr = tr[torch.randperm(len(tr))]
        net.eval()
        with torch.no_grad():
            v = np.mean([loss_of(va[j : j + 1024]).item() for j in range(0, len(va), 1024)])
        if v < best - 1e-4:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 4:
                break
    net.load_state_dict(best_state)
    net.eval()
    return lambda Z: net(((Z - mu) / sd).to(dev)), ep + 1


def main():
    global NCLS
    t0 = time.time()
    docs, vocab = load_docs()
    vidx = {w: i for i, w in enumerate(vocab)}
    NCLS = len(vocab)
    tr = [docs["train"][i] for i in rng.choice(len(docs["train"]), min(N_TRAIN, len(docs["train"])), replace=False)]
    te = [docs["test"][i] for i in rng.choice(len(docs["test"]), min(N_TEST, len(docs["test"])), replace=False)]
    print(f"usable docs: train {len(docs['train'])}, test {len(docs['test'])}; using {len(tr)} / {len(te)}; codebook {len(vocab)}", flush=True)

    g = torch.Generator().manual_seed(101)
    book = (torch.randint(0, 2, (len(vocab), VSA_D), generator=g) * 2 - 1).float()

    def target(w):
        a, b, c, d = (book[vidx[x.lower()]] for x in w)
        s = a * b + c * d
        return torch.where(s > 0, 1.0, -1.0)  # ties -> -1, as torchhd's MAP normalize

    Ytr = torch.stack([target(w) for _, w in tr])
    Yte_full = torch.stack([target(w) for _, w in te])
    Dcls = torch.tensor([vidx[w[3].lower()] for _, w in tr])

    # pair memory: which unordered pairs appear in training docs, and the lookup baseline
    seen_pairs = set()
    partner = {}
    for _, w in tr:
        for x, y in ((w[0], w[1]), (w[2], w[3])):
            x, y = x.lower(), y.lower()
            seen_pairs.add(frozenset((x, y)))
            partner.setdefault(x, {}).setdefault(y, 0)
            partner[x][y] += 1
    seen = np.array([frozenset((w[2].lower(), w[3].lower())) in seen_pairs for _, w in te])
    lookup = np.array([max(partner[w[2].lower()].items(), key=lambda kv: kv[1])[0] == w[3].lower() if w[2].lower() in partner else False for _, w in te])

    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    partial = [d[: list(re.finditer(r"\s:", d))[-1].end()] for d, _ in te]
    first_id = torch.tensor([tok(" " + w[3], add_special_tokens=False).input_ids[0] for _, w in te])

    print(f"seen pairs among test docs: {seen.mean():.3f}; lookup baseline P@1 {lookup.mean():.3f} (seen {lookup[seen].mean():.3f}, unseen {lookup[~seen].mean() if (~seen).any() else float('nan'):.3f})", flush=True)
    print("\nLLM | probe | P@1 all | P@5 all | P@1 LLM right | P@1 LLM wrong | P@1 seen pair | P@1 unseen pair | LLM top-1 acc | sign acc (full doc) | epochs", flush=True)

    for variant in ("trained", "random-init"):
        if variant == "trained":
            model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16).to(dev).eval()
        else:
            torch.manual_seed(0)
            cfg = AutoConfig.from_pretrained(MODEL)
            model = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.bfloat16).to(dev).eval()
        Xtr, _ = states(model, tok, [d for d, _ in tr])
        Xte_full, _ = states(model, tok, [d for d, _ in te])
        Xte, top1 = states(model, tok, partial)
        llm_right = (top1 == first_id).numpy()
        del model
        torch.cuda.empty_cache()

        f_vsa, ep_v = train(Xtr, Ytr, "vsa")
        f_cls, ep_c = train(Xtr, Dcls, "cls")
        with torch.no_grad():
            V = torch.sign(torch.tanh(f_vsa(Xte))).cpu()
            sign_acc = (torch.sign(torch.tanh(f_vsa(Xte_full))).cpu() == Yte_full).float().mean().item()
            q = V * torch.stack([book[vidx[w[2].lower()]] for _, w in te])
            sims = (q @ book.T) / VSA_D
            rank = sims.argsort(1, descending=True)
            dtrue = torch.tensor([vidx[w[3].lower()] for _, w in te])
            p1 = (rank[:, 0] == dtrue).numpy()
            p5 = (rank[:, :5] == dtrue[:, None]).any(1).numpy()
            c1 = (f_cls(Xte).argmax(1).cpu() == dtrue).numpy()

        def row(name, p1, p5, ep):
            fmt = lambda m: f"{p1[m].mean():.3f}" if m.any() else "n/a"
            print(f"{variant} | {name} | {p1.mean():.3f} | {p5.mean() if p5 is not None else float('nan'):.3f} | {fmt(llm_right)} | {fmt(~llm_right)} | {fmt(seen)} | {fmt(~seen)} | {llm_right.mean():.3f} | {sign_acc if name == 'VSA probe' else float('nan'):.3f} | {ep}", flush=True)

        row("VSA probe", p1, p5, ep_v)
        row("plain softmax probe", c1, None, ep_c)
    rand_sign = (torch.where(torch.rand_like(Yte_full) > 0.5, 1.0, -1.0) == Yte_full).float().mean().item()
    all_neg = (Yte_full == -1).float().mean().item()
    print(f"\nreference sign accuracy: random signs {rand_sign:.3f}; constant -1 {all_neg:.3f}", flush=True)
    print(f"elapsed {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
