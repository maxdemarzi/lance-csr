import numpy as np
import pytest

from lance_csr_hv import HvIndex, encode_weighted, fact

DIM = 2048
SEED = 3


def node(props):
    return encode_weighted(SEED, DIM, [(r, v, 1) for r, v in props])


def make_index(n=400):
    idx = HvIndex(DIM)
    rows = []
    for i in range(n):
        rows.append(node([("name", f"n{i}"), ("city", f"c{i % 13}"), ("kind", f"k{i % 7}")]))
    first = idx.add_many(b"".join(rows))
    assert first == 0
    return idx


def test_len_dim_and_roundtrip_of_a_stored_bundle():
    idx = make_index(50)
    assert len(idx) == 50 and idx.dim == DIM
    b = node([("name", "n7"), ("city", "c7"), ("kind", "k0")])
    assert idx.get(7) == b


def test_search_finds_a_partially_specified_record():
    idx = make_index()
    q = node([("name", "n123"), ("city", "c6")])  # 123 % 13 == 6
    hits = idx.search(q, 50, 3)
    assert hits[0][0] == 123
    assert hits[0][1] > hits[1][1]


def test_full_candidate_set_equals_exact_scan():
    idx = make_index(300)
    q = node([("city", "c3"), ("kind", "k4")])
    got = idx.search(q, len(idx), 10)
    qa = np.frombuffer(q, dtype="<i4").astype(np.float64)
    scores = []
    for i in range(len(idx)):
        v = np.frombuffer(idx.get(i), dtype="<i4").astype(np.float64)
        scores.append(qa @ v / (np.linalg.norm(qa) * np.linalg.norm(v)))
    order = sorted(range(len(idx)), key=lambda i: (-scores[i], i))[:10]
    assert [g[0] for g in got] == order
    assert np.allclose([g[1] for g in got], [scores[i] for i in order])


def test_attribution_sums_to_the_dot_product_and_ranks_shared_facts_first():
    idx = make_index(100)
    target = 42
    labelled = [
        ("name=n42", fact(SEED, DIM, "name", "n42")),
        ("city=c3", fact(SEED, DIM, "city", "c3")),  # 42 % 13 == 3 -> shared
        ("kind=zzz", fact(SEED, DIM, "kind", "zzz")),  # not shared
    ]
    attr = idx.attribute(target, labelled)
    q = sum(np.frombuffer(b, dtype="<i4").astype(np.int64) for _, b in labelled)
    rec = np.frombuffer(idx.get(target), dtype="<i4").astype(np.int64)
    assert sum(c for _, c in attr) == int(q @ rec)
    assert {attr[0][0], attr[1][0]} == {"name=n42", "city=c3"}
    assert attr[0][1] > DIM // 2 and attr[1][1] > DIM // 2
    assert abs(attr[2][1]) < DIM // 4


def test_weighted_encoding_scales_linearly():
    a = np.frombuffer(encode_weighted(SEED, 256, [("r", "v", 1)]), dtype="<i4")
    b = np.frombuffer(encode_weighted(SEED, 256, [("r", "v", 5)]), dtype="<i4")
    assert (b == 5 * a).all()


def test_input_validation():
    with pytest.raises(ValueError):
        HvIndex(100)  # not a multiple of 64
    idx = HvIndex(128)
    with pytest.raises(ValueError):
        idx.add(b"\x00" * 10)
    with pytest.raises(ValueError):
        idx.add_many(b"")
    with pytest.raises(ValueError):
        idx.get(0)
    with pytest.raises(ValueError):
        idx.attribute(0, [])
