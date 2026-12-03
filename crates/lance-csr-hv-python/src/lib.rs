//! Python bindings for `lance-csr-hv`: a two-stage hypervector index with exact attribution.
//!
//! Vectors cross the boundary as raw little-endian `i32` bytes (`numpy.ndarray.astype("<i4").tobytes()`),
//! so no numpy build dependency is needed and many records can be added per call.

use lance_csr_hv::{
    fit_center as hv_fit_center, Bundle, CVec, ComplexIndex, Encoder, Fpe, HvIndex, IndexError,
    QuantileScaler,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

fn bytes_to_bundle(bytes: &[u8], dim: usize) -> PyResult<Bundle> {
    if bytes.len() != dim * 4 {
        return Err(PyValueError::new_err(format!(
            "expected {} bytes ({} x int32), got {}",
            dim * 4,
            dim,
            bytes.len()
        )));
    }
    Ok(Bundle(
        bytes
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
            .collect(),
    ))
}

fn index_err(e: IndexError) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn bundle_to_bytes(b: &Bundle) -> Vec<u8> {
    b.0.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// Two-stage hypervector index over integer MAP bundles.
#[pyclass(name = "HvIndex")]
struct PyHvIndex {
    inner: HvIndex,
}

#[pymethods]
impl PyHvIndex {
    #[new]
    fn new(dim: usize) -> PyResult<Self> {
        if dim == 0 || !dim.is_multiple_of(64) {
            return Err(PyValueError::new_err(
                "dim must be a positive multiple of 64",
            ));
        }
        Ok(Self {
            inner: HvIndex::new(dim),
        })
    }

    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    /// Add one record (dim little-endian int32 values); returns its id.
    fn add(&mut self, bundle: &[u8]) -> PyResult<usize> {
        let b = bytes_to_bundle(bundle, self.inner.dim())?;
        Ok(self.inner.add(b))
    }

    /// Add many records laid out back to back (n * dim int32 values); returns the id of the first.
    fn add_many(&mut self, buf: &[u8]) -> PyResult<usize> {
        let dim = self.inner.dim();
        let row = dim * 4;
        if buf.is_empty() || !buf.len().is_multiple_of(row) {
            return Err(PyValueError::new_err(format!(
                "buffer length must be a non-zero multiple of {row} bytes"
            )));
        }
        let first = self.inner.len();
        for chunk in buf.chunks_exact(row) {
            self.inner.add(bytes_to_bundle(chunk, dim)?);
        }
        Ok(first)
    }

    /// Replace record `id` (id unchanged).
    fn update(&mut self, id: usize, bundle: &[u8]) -> PyResult<()> {
        let b = bytes_to_bundle(bundle, self.inner.dim())?;
        self.inner.try_update(id, b).map_err(index_err)
    }

    /// `bundle[id] += weight * fact` (negative weight retracts a fact; exact for integer bundles).
    fn add_fact(&mut self, id: usize, fact: &[u8], weight: i32) -> PyResult<()> {
        let f = bytes_to_bundle(fact, self.inner.dim())?;
        self.inner.try_add_fact(id, &f, weight).map_err(index_err)
    }

    /// Tombstone record `id`: it disappears from `search` but keeps its id until `compact`.
    fn remove(&mut self, id: usize) -> PyResult<()> {
        self.inner.try_remove(id).map_err(index_err)
    }

    fn is_deleted(&self, id: usize) -> PyResult<bool> {
        self.inner.try_is_deleted(id).map_err(index_err)
    }

    fn live_len(&self) -> usize {
        self.inner.live_len()
    }

    /// A new index without the removed records (ids renumbered densely).
    fn compact(&self) -> PyHvIndex {
        PyHvIndex {
            inner: self.inner.compact(),
        }
    }

    /// The stored bundle for `id` as little-endian int32 bytes.
    fn get<'py>(&self, py: Python<'py>, id: usize) -> PyResult<Bound<'py, PyBytes>> {
        let b = self
            .inner
            .get(id)
            .ok_or_else(|| PyValueError::new_err("id out of range"))?;
        Ok(PyBytes::new(py, &bundle_to_bytes(b)))
    }

    /// Hamming scan for `candidates`, exact cosine re-rank, best `k` as (id, score).
    fn search(&self, query: &[u8], candidates: usize, k: usize) -> PyResult<Vec<(usize, f64)>> {
        let q = bytes_to_bundle(query, self.inner.dim())?;
        Ok(self
            .inner
            .search(&q, candidates, k)
            .into_iter()
            .map(|h| (h.id, h.score))
            .collect())
    }

    /// Per-fact contribution to the dot product with record `id`, largest first.
    /// `facts` is a list of (label, int32 bytes).
    fn attribute(&self, id: usize, facts: Vec<(String, Vec<u8>)>) -> PyResult<Vec<(String, i64)>> {
        let dim = self.inner.dim();
        let parsed: Vec<(String, Bundle)> = facts
            .into_iter()
            .map(|(l, b)| bytes_to_bundle(&b, dim).map(|b| (l, b)))
            .collect::<PyResult<_>>()?;
        Ok(self
            .inner
            .try_attribute(id, &parsed)
            .map_err(index_err)?
            .into_iter()
            .map(|(l, c)| (l.to_string(), c))
            .collect())
    }
}

/// Role-bound fact bundle for (role, value): `role * value` as int32 bytes.
#[pyfunction]
fn fact<'py>(
    py: Python<'py>,
    seed: u64,
    dim: usize,
    role: &str,
    value: &str,
) -> Bound<'py, PyBytes> {
    PyBytes::new(
        py,
        &bundle_to_bytes(&Encoder::new(seed, dim).fact(role, value)),
    )
}

/// Weighted sum of role-bound facts. `facts` is a list of (role, value, integer weight).
#[pyfunction]
fn encode_weighted<'py>(
    py: Python<'py>,
    seed: u64,
    dim: usize,
    facts: Vec<(String, String, i32)>,
) -> PyResult<Bound<'py, PyBytes>> {
    let enc = Encoder::new(seed, dim);
    let mut acc = vec![0i32; dim];
    for (role, value, w) in &facts {
        for (a, x) in acc.iter_mut().zip(enc.fact(role, value).0) {
            *a = w
                .checked_mul(x)
                .and_then(|t| a.checked_add(t))
                .ok_or_else(|| PyValueError::new_err("weighted sum overflows int32"))?;
        }
    }
    Ok(PyBytes::new(py, &bundle_to_bytes(&Bundle(acc))))
}

fn bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn bytes_to_cvec(bytes: &[u8], dim: usize) -> PyResult<CVec> {
    if bytes.len() != dim * 8 {
        return Err(PyValueError::new_err(format!(
            "expected {} bytes (2 x {} float32: real parts then imaginary parts), got {}",
            dim * 8,
            dim,
            bytes.len()
        )));
    }
    let f = bytes_to_f32(bytes);
    Ok(CVec {
        re: f[..dim].to_vec(),
        im: f[dim..].to_vec(),
    })
}

fn cvec_to_bytes(v: &CVec) -> Vec<u8> {
    v.re.iter()
        .chain(v.im.iter())
        .flat_map(|x| x.to_le_bytes())
        .collect()
}

/// Two-stage index over complex (FPE / FHRR) records, optionally with a centred sign code.
#[pyclass(name = "ComplexIndex")]
struct PyComplexIndex {
    inner: ComplexIndex,
}

#[pymethods]
impl PyComplexIndex {
    /// `dim` = complex dimension (2 * dim must be a multiple of 64). `center` (optional) = 2 * dim float32 values
    /// (real parts then imaginary parts), e.g. from `fit_center`.
    #[new]
    #[pyo3(signature = (dim, center=None))]
    fn new(dim: usize, center: Option<&[u8]>) -> PyResult<Self> {
        if dim == 0 || !(2 * dim).is_multiple_of(64) {
            return Err(PyValueError::new_err(
                "2 * dim must be a positive multiple of 64",
            ));
        }
        let inner = match center {
            Some(c) => {
                if c.len() != 2 * dim * 4 {
                    return Err(PyValueError::new_err(
                        "center must hold 2 * dim float32 values",
                    ));
                }
                ComplexIndex::new_centered(dim, bytes_to_f32(c))
            }
            None => ComplexIndex::new(dim),
        };
        Ok(Self { inner })
    }

    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    #[getter]
    fn has_center(&self) -> bool {
        self.inner.has_center()
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    /// Add one record (2 * dim float32: real parts then imaginary parts); returns its id.
    fn add(&mut self, record: &[u8]) -> PyResult<usize> {
        let v = bytes_to_cvec(record, self.inner.dim())?;
        Ok(self.inner.add(v))
    }

    /// Add many records back to back; returns the id of the first.
    fn add_many(&mut self, buf: &[u8]) -> PyResult<usize> {
        let row = self.inner.dim() * 8;
        if buf.is_empty() || !buf.len().is_multiple_of(row) {
            return Err(PyValueError::new_err(format!(
                "buffer length must be a non-zero multiple of {row} bytes"
            )));
        }
        let first = self.inner.len();
        for chunk in buf.chunks_exact(row) {
            self.inner.add(bytes_to_cvec(chunk, self.inner.dim())?);
        }
        Ok(first)
    }

    /// Replace record `id` (2 * dim float32; clears a tombstone).
    fn update(&mut self, id: usize, record: &[u8]) -> PyResult<()> {
        let v = bytes_to_cvec(record, self.inner.dim())?;
        self.inner.try_update(id, v).map_err(index_err)
    }

    /// Tombstone record `id`: it disappears from `search` but keeps its id until `compact`.
    fn remove(&mut self, id: usize) -> PyResult<()> {
        self.inner.try_remove(id).map_err(index_err)
    }

    fn is_deleted(&self, id: usize) -> PyResult<bool> {
        self.inner.try_is_deleted(id).map_err(index_err)
    }

    fn live_len(&self) -> usize {
        self.inner.live_len()
    }

    /// A new index without the removed records (ids renumbered densely; the centre is kept).
    fn compact(&self) -> PyComplexIndex {
        PyComplexIndex {
            inner: self.inner.compact(),
        }
    }

    /// Hamming scan for `candidates`, exact complex-cosine re-rank, best `k` as (id, score).
    fn search(&self, query: &[u8], candidates: usize, k: usize) -> PyResult<Vec<(usize, f64)>> {
        let q = bytes_to_cvec(query, self.inner.dim())?;
        Ok(self
            .inner
            .search(&q, candidates, k)
            .into_iter()
            .map(|h| (h.id, h.score))
            .collect())
    }
}

/// Per-coordinate median of n records laid out back to back (each 2 * dim float32); returns 2 * dim float32 bytes.
#[pyfunction]
fn fit_center<'py>(py: Python<'py>, records: &[u8], dim: usize) -> PyResult<Bound<'py, PyBytes>> {
    let row = dim * 8;
    if dim == 0 || records.is_empty() || !records.len().is_multiple_of(row) {
        return Err(PyValueError::new_err(
            "records must hold a whole number of 2 * dim float32 rows",
        ));
    }
    let recs: Vec<CVec> = records
        .chunks_exact(row)
        .map(|c| bytes_to_cvec(c, dim))
        .collect::<PyResult<_>>()?;
    if recs
        .iter()
        .any(|r| r.re.iter().chain(&r.im).any(|x| !x.is_finite()))
    {
        return Err(PyValueError::new_err(
            "records must be finite (no NaN or inf)",
        ));
    }
    let c = hv_fit_center(&recs);
    let bytes: Vec<u8> = c.iter().flat_map(|x| x.to_le_bytes()).collect();
    Ok(PyBytes::new(py, &bytes))
}

/// Joint-kernel FPE record of named numeric features (2 * dim float32 bytes: real parts then imaginary parts).
#[pyfunction]
fn fpe_joint<'py>(
    py: Python<'py>,
    seed: u64,
    dim: usize,
    sigma: f32,
    feats: Vec<(String, f32)>,
) -> Bound<'py, PyBytes> {
    let f = Fpe::new(dim, seed, sigma);
    let v = f.joint(feats.iter().map(|(r, x)| (r.as_str(), *x)));
    PyBytes::new(py, &cvec_to_bytes(&v))
}

/// Rank-to-normal scaler fitted on one feature's values (use before FPE encoding of heavy-tailed features).
#[pyclass(name = "QuantileScaler")]
struct PyQuantileScaler {
    inner: QuantileScaler,
}

#[pymethods]
impl PyQuantileScaler {
    #[new]
    #[pyo3(signature = (values, n_quantiles=1000, clip=4.0))]
    fn new(values: Vec<f32>, n_quantiles: usize, clip: f32) -> PyResult<Self> {
        if values.iter().all(|v| !v.is_finite()) || n_quantiles < 2 {
            return Err(PyValueError::new_err(
                "need at least one finite value and n_quantiles >= 2",
            ));
        }
        if !clip.is_finite() || clip <= 0.0 {
            return Err(PyValueError::new_err("clip must be finite and positive"));
        }
        Ok(Self {
            inner: QuantileScaler::fit(&values, n_quantiles, clip),
        })
    }

    fn transform(&self, x: f32) -> f32 {
        self.inner.transform(x)
    }

    fn transform_many(&self, xs: Vec<f32>) -> Vec<f32> {
        self.inner.transform_all(&xs)
    }
}

#[pymodule]
fn _hv(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyHvIndex>()?;
    m.add_class::<PyComplexIndex>()?;
    m.add_class::<PyQuantileScaler>()?;
    m.add_function(wrap_pyfunction!(fit_center, m)?)?;
    m.add_function(wrap_pyfunction!(fpe_joint, m)?)?;
    m.add_function(wrap_pyfunction!(fact, m)?)?;
    m.add_function(wrap_pyfunction!(encode_weighted, m)?)?;
    Ok(())
}
