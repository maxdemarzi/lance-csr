//! Python bindings for `lance-csr-hv`: a two-stage hypervector index with exact attribution.
//!
//! Vectors cross the boundary as raw little-endian `i32` bytes (`numpy.ndarray.astype("<i4").tobytes()`),
//! so no numpy build dependency is needed and many records can be added per call.

use lance_csr_hv::{Bundle, Encoder, HvIndex};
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
        if dim == 0 || dim % 64 != 0 {
            return Err(PyValueError::new_err("dim must be a positive multiple of 64"));
        }
        Ok(Self { inner: HvIndex::new(dim) })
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
        if buf.is_empty() || buf.len() % row != 0 {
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
        if id >= self.inner.len() {
            return Err(PyValueError::new_err("id out of range"));
        }
        let dim = self.inner.dim();
        let parsed: Vec<(String, Bundle)> = facts
            .into_iter()
            .map(|(l, b)| bytes_to_bundle(&b, dim).map(|b| (l, b)))
            .collect::<PyResult<_>>()?;
        Ok(self
            .inner
            .attribute(id, &parsed)
            .into_iter()
            .map(|(l, c)| (l.to_string(), c))
            .collect())
    }
}

/// Role-bound fact bundle for (role, value): `role * value` as int32 bytes.
#[pyfunction]
fn fact<'py>(py: Python<'py>, seed: u64, dim: usize, role: &str, value: &str) -> Bound<'py, PyBytes> {
    PyBytes::new(py, &bundle_to_bytes(&Encoder::new(seed, dim).fact(role, value)))
}

/// Weighted sum of role-bound facts. `facts` is a list of (role, value, integer weight).
#[pyfunction]
fn encode_weighted<'py>(
    py: Python<'py>,
    seed: u64,
    dim: usize,
    facts: Vec<(String, String, i32)>,
) -> Bound<'py, PyBytes> {
    let enc = Encoder::new(seed, dim);
    let mut acc = vec![0i32; dim];
    for (role, value, w) in &facts {
        for (a, x) in acc.iter_mut().zip(enc.fact(role, value).0) {
            *a += w * x;
        }
    }
    PyBytes::new(py, &bundle_to_bytes(&Bundle(acc)))
}

#[pymodule]
fn _hv(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyHvIndex>()?;
    m.add_function(wrap_pyfunction!(fact, m)?)?;
    m.add_function(wrap_pyfunction!(encode_weighted, m)?)?;
    Ok(())
}
