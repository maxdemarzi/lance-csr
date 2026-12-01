"""Run inside WSL: convert GADBench DGL graph files to npz (features, labels, masks, edges) so Windows Python can read them.
Usage (WSL): python3 gad_convert.py <name> ...   Output: data/gadbench/npz/<name>.npz"""
import sys, types, os
sys.modules["dgl.graphbolt"] = types.ModuleType("dgl.graphbolt")  # PyPI dgl 2.1.0 has no graphbolt build for torch 2.2.2; not needed to read graphs
import numpy as np, dgl
base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "gadbench")
os.makedirs(os.path.join(base, "npz"), exist_ok=True)
for name in sys.argv[1:]:
    g = dgl.load_graphs(os.path.join(base, "datasets", name))[0][0]
    nd = g.ndata
    out = {"src": g.edges()[0].numpy().astype(np.int32), "dst": g.edges()[1].numpy().astype(np.int32)}
    for k in nd.keys():
        out[k] = nd[k].numpy()
    np.savez_compressed(os.path.join(base, "npz", name + ".npz"), **out)
    print(name, g.num_nodes(), g.num_edges(), {k: (v.shape, str(v.dtype)) for k, v in out.items() if k not in ("src", "dst")}, flush=True)
