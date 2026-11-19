//! Persist an [`HvIndex`] in a Lance dataset (feature `lance`).
//!
//! One row per record: `id` (UInt64), `bundle` (FixedSizeList<Int32, dim>, the exact additive sum) and
//! `binary` (FixedSizeBinary(dim / 8), the thresholded copy used by the Hamming stage). Both live in the
//! same table, so the hypervector columns sit next to any other columns of the entity (single copy of
//! the data) and can be read back without recomputation.

use std::error::Error;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::Int32Type;
use arrow_array::{
    FixedSizeBinaryArray, FixedSizeListArray, Int32Array, RecordBatch, RecordBatchIterator,
    UInt64Array,
};
use arrow_schema::{DataType, Field, Schema};
use futures::TryStreamExt;
use lance::dataset::{Dataset, WriteMode, WriteParams};

use crate::{Binary, Bundle, HvIndex};

type Res<T> = Result<T, Box<dyn Error + Send + Sync>>;

fn schema(dim: usize) -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::UInt64, false),
        Field::new(
            "bundle",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Int32, false)),
                dim as i32,
            ),
            false,
        ),
        Field::new("binary", DataType::FixedSizeBinary((dim / 8) as i32), false),
    ]))
}

fn words_to_bytes(words: &[u64]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn bytes_to_words(bytes: &[u8]) -> Vec<u64> {
    bytes
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// Write the index to `uri` (a new dataset; an existing one is overwritten).
pub async fn save(index: &HvIndex, uri: &str) -> Res<()> {
    let dim = index.dim();
    let schema = schema(dim);
    let mut batches = Vec::new();
    let chunk = 8192usize;
    let mut start = 0usize;
    while start < index.len() {
        let end = (start + chunk).min(index.len());
        let ids = UInt64Array::from_iter_values(start as u64..end as u64);
        let flat: Vec<i32> = index.bundles()[start..end]
            .iter()
            .flat_map(|b| b.0.iter().copied())
            .collect();
        let bundle = FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::Int32, false)),
            dim as i32,
            Arc::new(Int32Array::from(flat)),
            None,
        )?;
        let bytes: Vec<Vec<u8>> = index.bins()[start..end]
            .iter()
            .map(|b| words_to_bytes(&b.words))
            .collect();
        let binary = FixedSizeBinaryArray::try_from_iter(bytes.iter().map(|v| v.as_slice()))?;
        batches.push(Ok(RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(ids), Arc::new(bundle), Arc::new(binary)],
        )?));
        start = end;
    }
    Dataset::write(
        RecordBatchIterator::new(batches.into_iter(), schema),
        uri,
        Some(WriteParams {
            mode: WriteMode::Overwrite,
            ..Default::default()
        }),
    )
    .await?;
    Ok(())
}

/// Read an index back from `uri`, ordered by id.
pub async fn load(uri: &str) -> Res<HvIndex> {
    let ds = Dataset::open(uri).await?;
    let batches: Vec<RecordBatch> = ds.scan().try_into_stream().await?.try_collect().await?;
    let mut rows: Vec<(u64, Bundle, Binary)> = Vec::new();
    let mut dim = 0usize;
    for b in &batches {
        let ids = b.column(0).as_primitive::<arrow_array::types::UInt64Type>();
        let lists = b.column(1).as_fixed_size_list();
        let bins = b.column(2).as_fixed_size_binary();
        dim = lists.value_length() as usize;
        for i in 0..b.num_rows() {
            let vals = lists.value(i);
            let v = vals.as_primitive::<Int32Type>().values().to_vec();
            rows.push((
                ids.value(i),
                Bundle(v),
                Binary {
                    words: bytes_to_words(bins.value(i)),
                    dim,
                },
            ));
        }
    }
    rows.sort_by_key(|r| r.0);
    let (mut bundles, mut binaries) = (Vec::new(), Vec::new());
    for (_, b, bin) in rows {
        bundles.push(b);
        binaries.push(bin);
    }
    if bundles.is_empty() {
        return Err("dataset has no rows".into());
    }
    Ok(HvIndex::from_parts(dim, bundles, binaries))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Encoder;

    #[tokio::test(flavor = "multi_thread")]
    async fn round_trip_preserves_records_and_search_results() {
        let dim = 1024;
        let enc = Encoder::new(7, dim);
        let mut idx = HvIndex::new(dim);
        for i in 0..300 {
            let id = format!("n{i}");
            let city = format!("c{}", i % 13);
            idx.add(enc.node([("name", id.as_str()), ("city", city.as_str())]));
        }
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().join("hv.lance");
        let uri = uri.to_str().unwrap();
        save(&idx, uri).await.unwrap();
        let back = load(uri).await.unwrap();

        assert_eq!(back.len(), idx.len());
        assert_eq!(back.dim(), dim);
        assert_eq!(back.bundles(), idx.bundles());
        assert_eq!(back.bins(), idx.bins());

        let q = enc.node([("name", "n42"), ("city", "c3")]);
        assert_eq!(idx.search(&q, 25, 5), back.search(&q, 25, 5));
        assert_eq!(back.search(&q, 25, 1)[0].id, 42);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn many_rows_span_multiple_batches() {
        let dim = 128;
        let enc = Encoder::new(1, dim);
        let mut idx = HvIndex::new(dim);
        for i in 0..20_000 {
            let n = format!("n{i}");
            idx.add(enc.node([("name", n.as_str())]));
        }
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().join("big.lance");
        let uri = uri.to_str().unwrap();
        save(&idx, uri).await.unwrap();
        let back = load(uri).await.unwrap();
        assert_eq!(back.len(), 20_000);
        assert_eq!(back.bundles()[19_999], idx.bundles()[19_999]);
        assert_eq!(back.bins()[12_345], idx.bins()[12_345]);
    }
}
