import numpy as np
import pytest

from lance_csr_hv import (
    ComplexIndex,
    HvIndex,
    QuantileScaler,
    encode_weighted,
    fact,
    fit_center,
    fpe_joint,
)

DIM = 2048
SEED = 3


def node(props):
    return encode_weighted(SEED, DIM, [(r, v, 1) for r, v in props])


def make_index(n):
    idx = HvIndex(DIM)
    idx.add_many(b"".join(node([("name", f"n{i}"), ("city", f"c{i % 13}"), ("kind", f"k{i % 7}")]) for i in range(n)))
    return idx


def test_incremental_updates_remove_and_compact():
    idx = make_index(60)
    original = idx.get(9)
    extra = fact(SEED, DIM, "badge", "gold")
    idx.add_fact(9, extra, 1)
    assert idx.get(9) != original
    assert idx.search(node([("badge", "gold")]), 30, 1)[0][0] == 9
    idx.add_fact(9, extra, -1)
    assert idx.get(9) == original  # exact restoration

    new = node([("name", "brand-new"), ("city", "nowhere")])
    idx.update(5, new)
    assert idx.get(5) == new and idx.search(new, 30, 1)[0][0] == 5

    idx.remove(30)
    assert idx.is_deleted(30) and idx.live_len() == 59
    assert all(h[0] != 30 for h in idx.search(node([("name", "n30"), ("city", "c4")]), len(idx), 60))
    c = idx.compact()
    assert len(c) == 59 and c.live_len() == 59
    assert c.get(30) == idx.get(31)
    for bad in (
        lambda: idx.update(999, new),
        lambda: idx.remove(999),
        lambda: idx.add_fact(999, extra, 1),
        lambda: idx.is_deleted(999),
    ):
        with pytest.raises(ValueError):
            bad()


def test_quantile_scaler_makes_heavy_tails_normal_and_is_monotone():
    rng = np.random.default_rng(0)
    x = np.exp(rng.normal(6, 1.5, 20000)).astype(np.float32)  # log-normal, heavy right tail
    sc = QuantileScaler(x.tolist(), 1000, 4.0)
    z = np.array(sc.transform_many(x.tolist()))
    assert abs(z.mean()) < 0.05 and abs(z.std() - 1) < 0.05 and np.abs(z).max() <= 4.0
    order = np.argsort(x)
    assert (np.diff(z[order]) >= -1e-6).all()
    assert sc.transform(float("nan")) == 0.0
    with pytest.raises(ValueError):
        QuantileScaler([float("nan")], 10, 4.0)


def test_complex_index_finds_noisy_copies_and_supports_centering():
    dim = 256
    rng = np.random.default_rng(1)
    feats = rng.uniform(-2.5, 2.5, (1500, 4))
    names = ["a", "b", "c", "d"]
    recs = [fpe_joint(2, dim, 0.8, list(zip(names, row.tolist()))) for row in feats]
    center = fit_center(b"".join(recs), dim)
    assert len(center) == 2 * dim * 4

    plain, centred = ComplexIndex(dim), ComplexIndex(dim, center)
    assert not plain.has_center and centred.has_center
    assert plain.add_many(b"".join(recs)) == 0 and centred.add_many(b"".join(recs)) == 0
    assert len(plain) == len(centred) == 1500
    for t in (4, 700, 1499):
        noisy = fpe_joint(2, dim, 0.8, list(zip(names, (feats[t] + 0.05).tolist())))
        for idx in (plain, centred):
            hits = idx.search(noisy, 30, 3)
            assert hits[0][0] == t and hits[0][1] > 0.9
    q = fpe_joint(2, dim, 0.8, list(zip(names, feats[10].tolist())))
    for idx in (plain, centred):
        got = idx.search(q, len(idx), 5)
        assert got[0][0] == 10 and abs(got[0][1] - 1.0) < 1e-5
    for bad in (
        lambda: ComplexIndex(100),
        lambda: plain.add(b"\x00" * 7),
        lambda: ComplexIndex(dim, b"\x00" * 10),
        lambda: fit_center(b"", dim),
    ):
        with pytest.raises(ValueError):
            bad()


def test_invalid_numeric_inputs_raise_value_error_not_panic():
    # a Rust panic would surface as pyo3 PanicException, which is a BaseException and escapes `except Exception`
    with pytest.raises(ValueError):
        QuantileScaler([1.0, 2.0, 3.0], clip=-1.0)
    with pytest.raises(ValueError):
        QuantileScaler([1.0, 2.0, 3.0], clip=float("nan"))
    nan_rows = np.full(2 * 64 * 4, np.nan, dtype="<f4").tobytes()
    with pytest.raises(ValueError):
        fit_center(nan_rows, 64)
    big = 2**31 - 1
    with pytest.raises(ValueError):
        encode_weighted(1, 64, [("a", "b", big), ("a", "b", big)])


def test_index_misuse_raises_value_error_not_panic():
    idx = HvIndex(64)
    row = np.ones(64, dtype="<i4").tobytes()
    idx.add(row)
    with pytest.raises(ValueError):
        idx.remove(5)
    with pytest.raises(ValueError):
        idx.add_fact(0, np.full(64, 2**31 - 1, dtype="<i4").tobytes(), 2)
    # the failed add_fact left the stored record untouched
    assert idx.get(0) == row


def test_complex_index_remove_update_compact():
    idx = ComplexIndex(64)
    rows = [np.cos(np.arange(128) * (i + 1)).astype("<f4").tobytes() for i in range(5)]
    for r in rows:
        idx.add(r)
    idx.remove(2)
    assert idx.is_deleted(2) and idx.live_len() == 4
    assert 2 not in [i for i, _ in idx.search(rows[2], 5, 5)]
    idx.update(2, rows[0])
    assert not idx.is_deleted(2)
    idx.remove(0)
    assert len(idx.compact()) == 4
    with pytest.raises(ValueError):
        idx.remove(99)
