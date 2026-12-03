//! Persist an [`HvIndex`] in a Lance dataset (feature `lance`).
//!
//! One row per record: `id` (UInt64), `bundle` (FixedSizeList<Int32, dim>, the exact additive sum),
//! `binary` (FixedSizeBinary(dim / 8), the thresholded copy used by the Hamming stage) and `deleted`
//! (Boolean tombstone flag; datasets written before it existed load as all live). Both vector columns live in the
//! same table, so the hypervector columns sit next to any other columns of the entity (single copy of
//! the data) and can be read back without recomputation.

use std::error::Error;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Int32Type};
use arrow_array::{
    FixedSizeBinaryArray, FixedSizeListArray, Float32Array, Int32Array, RecordBatch,
    RecordBatchIterator, UInt64Array,
};
use arrow_schema::{DataType, Field, Schema};
use futures::TryStreamExt;
use lance::dataset::{Dataset, WriteMode, WriteParams};

use crate::{Binary, Bundle, CVec, ComplexIndex, HvIndex};

type Res<T> = Result<T, Box<dyn Error + Send + Sync>>;

const CENTER_KEY: &str = "hv_center_hex";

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
        Field::new("deleted", DataType::Boolean, false),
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

/// Fail unless the dataset at `uri` holds exactly `already_saved` rows, so an append cannot write duplicate or gapped ids.
async fn check_saved_rows(uri: &str, already_saved: usize) -> Res<()> {
    let rows = Dataset::open(uri).await?.count_rows(None).await?;
    if rows != already_saved {
        return Err(format!(
            "already_saved is {already_saved} but the dataset holds {rows} rows; appending would write duplicate or missing ids"
        )
        .into());
    }
    Ok(())
}

fn named<'a>(b: &'a RecordBatch, name: &str) -> Res<&'a arrow_array::ArrayRef> {
    b.column_by_name(name)
        .ok_or_else(|| format!("dataset has no `{name}` column").into())
}

fn bad_type(name: &str, want: &str) -> Box<dyn Error + Send + Sync> {
    format!("column `{name}` is not {want}").into()
}

/// Ids must be exactly `0..n`: a duplicate or a gap means the dataset was appended to with a wrong row count.
fn check_dense_ids(rows: &[u64]) -> Res<()> {
    match rows.iter().enumerate().find(|(i, &id)| id != *i as u64) {
        Some((i, id)) => Err(format!("row ids are not dense: position {i} holds id {id}").into()),
        None => Ok(()),
    }
}

/// Write the index to `uri` (a new dataset; an existing one is overwritten).
pub async fn save(index: &HvIndex, uri: &str) -> Res<()> {
    if index.is_empty() {
        return Err("cannot save an empty index (the dataset could not be loaded back)".into());
    }
    write_range(index, uri, 0, WriteMode::Overwrite).await
}

/// Append the records added since `already_saved` rows were written (ids `already_saved..len`), and nothing else.
/// New rows carry their own tombstone flags. Tombstones and in-place `update`s of rows that were already saved are NOT written by
/// this call; use `save` for those.
pub async fn append_new(index: &HvIndex, uri: &str, already_saved: usize) -> Res<()> {
    if already_saved > index.len() {
        return Err("already_saved exceeds the index length".into());
    }
    if already_saved == index.len() {
        return Ok(());
    }
    check_saved_rows(uri, already_saved).await?;
    write_range(index, uri, already_saved, WriteMode::Append).await
}

async fn write_range(index: &HvIndex, uri: &str, from: usize, mode: WriteMode) -> Res<()> {
    let dim = index.dim();
    let schema = schema(dim);
    let mut batches = Vec::new();
    let chunk = 8192usize;
    let mut start = from;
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
        let del = arrow_array::BooleanArray::from(index.deleted_flags()[start..end].to_vec());
        batches.push(Ok(RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(ids),
                Arc::new(bundle),
                Arc::new(binary),
                Arc::new(del),
            ],
        )?));
        start = end;
    }
    Dataset::write(
        RecordBatchIterator::new(batches.into_iter(), schema),
        uri,
        Some(WriteParams {
            mode,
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
    let mut rows: Vec<(u64, Bundle, Binary, bool)> = Vec::new();
    let mut dim = 0usize;
    for b in &batches {
        let ids = named(b, "id")?
            .as_primitive_opt::<arrow_array::types::UInt64Type>()
            .ok_or_else(|| bad_type("id", "UInt64"))?;
        let lists = named(b, "bundle")?
            .as_fixed_size_list_opt()
            .ok_or_else(|| bad_type("bundle", "a FixedSizeList"))?;
        let bins = named(b, "binary")?
            .as_fixed_size_binary_opt()
            .ok_or_else(|| bad_type("binary", "FixedSizeBinary"))?;
        // datasets written before tombstones were persisted have no `deleted` column
        let dels = match b.column_by_name("deleted") {
            Some(c) => Some(
                c.as_boolean_opt()
                    .ok_or_else(|| bad_type("deleted", "Boolean"))?
                    .clone(),
            ),
            None => None,
        };
        dim = lists.value_length() as usize;
        if bins.value_length() as usize * 8 != dim {
            return Err("`binary` byte length does not match the `bundle` dimension".into());
        }
        for i in 0..b.num_rows() {
            let vals = lists.value(i);
            let v = vals
                .as_primitive_opt::<Int32Type>()
                .ok_or_else(|| bad_type("bundle", "a list of Int32"))?
                .values()
                .to_vec();
            rows.push((
                ids.value(i),
                Bundle(v),
                Binary {
                    words: bytes_to_words(bins.value(i)),
                    dim,
                },
                dels.as_ref().map(|d| d.value(i)).unwrap_or(false),
            ));
        }
    }
    rows.sort_by_key(|r| r.0);
    check_dense_ids(&rows.iter().map(|r| r.0).collect::<Vec<_>>())?;
    let (mut bundles, mut binaries, mut deleted) = (Vec::new(), Vec::new(), Vec::new());
    for (_, b, bin, d) in rows {
        bundles.push(b);
        binaries.push(bin);
        deleted.push(d);
    }
    if bundles.is_empty() {
        return Err("dataset has no rows".into());
    }
    Ok(HvIndex::from_parts_with_deleted(
        dim, bundles, binaries, deleted,
    ))
}

fn complex_schema(dim: usize) -> Arc<Schema> {
    let list = |name: &str| {
        Field::new(
            name,
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::Float32, false)),
                dim as i32,
            ),
            false,
        )
    };
    Arc::new(Schema::new(vec![
        Field::new("id", DataType::UInt64, false),
        list("re"),
        list("im"),
        Field::new(
            "binary",
            DataType::FixedSizeBinary((2 * dim / 8) as i32),
            false,
        ),
        Field::new("deleted", DataType::Boolean, false),
        // the same sign code as `binary`, as a uint8 vector so Lance can build a Hamming IVF_FLAT index on it
        Field::new(
            "code",
            DataType::FixedSizeList(
                Arc::new(Field::new("item", DataType::UInt8, false)),
                (2 * dim / 8) as i32,
            ),
            false,
        ),
    ]))
}

fn f32_list(values: Vec<f32>, dim: usize) -> Result<FixedSizeListArray, arrow_schema::ArrowError> {
    FixedSizeListArray::try_new(
        Arc::new(Field::new("item", DataType::Float32, false)),
        dim as i32,
        Arc::new(Float32Array::from(values)),
        None,
    )
}

/// Write a [`ComplexIndex`] to `uri` (a new dataset; an existing one is overwritten): `id`, `re` and `im`
/// (FixedSizeList<Float32, dim>) and the sign code `binary` (FixedSizeBinary(2 * dim / 8)).
pub async fn save_complex(index: &ComplexIndex, uri: &str) -> Res<()> {
    if index.is_empty() {
        return Err("cannot save an empty index (the dataset could not be loaded back)".into());
    }
    write_range_complex(index, uri, 0, WriteMode::Overwrite).await
}

/// Append the records added since `already_saved` rows were written. New rows carry their own tombstone flags; tombstones and
/// updates of rows already saved are NOT written by this call (use `save_complex`).
pub async fn append_new_complex(index: &ComplexIndex, uri: &str, already_saved: usize) -> Res<()> {
    if already_saved > index.len() {
        return Err("already_saved exceeds the index length".into());
    }
    if already_saved == index.len() {
        return Ok(());
    }
    check_saved_rows(uri, already_saved).await?;
    write_range_complex(index, uri, already_saved, WriteMode::Append).await
}

async fn write_range_complex(
    index: &ComplexIndex,
    uri: &str,
    from: usize,
    mode: WriteMode,
) -> Res<()> {
    let dim = index.dim();
    let mut schema = complex_schema(dim);
    if let Some(c) = index.center() {
        // exact: each f32 as 8 hex digits of its bit pattern
        let hex: String = c.iter().map(|x| format!("{:08x}", x.to_bits())).collect();
        let mut md = schema.metadata().clone();
        md.insert(CENTER_KEY.to_string(), hex);
        schema = Arc::new(schema.as_ref().clone().with_metadata(md));
    }
    let mut batches = Vec::new();
    let chunk = 8192usize;
    let mut start = from;
    while start < index.len() {
        let end = (start + chunk).min(index.len());
        let recs = &index.records()[start..end];
        let re: Vec<f32> = recs.iter().flat_map(|r| r.re.iter().copied()).collect();
        let im: Vec<f32> = recs.iter().flat_map(|r| r.im.iter().copied()).collect();
        let bytes: Vec<Vec<u8>> = index.bins()[start..end]
            .iter()
            .map(|b| words_to_bytes(&b.words))
            .collect();
        batches.push(Ok(RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(UInt64Array::from_iter_values(start as u64..end as u64)),
                Arc::new(f32_list(re, dim)?),
                Arc::new(f32_list(im, dim)?),
                Arc::new(FixedSizeBinaryArray::try_from_iter(
                    bytes.iter().map(|v| v.as_slice()),
                )?),
                Arc::new(arrow_array::BooleanArray::from(
                    index.deleted_flags()[start..end].to_vec(),
                )),
                Arc::new(FixedSizeListArray::try_new(
                    Arc::new(Field::new("item", DataType::UInt8, false)),
                    (2 * dim / 8) as i32,
                    Arc::new(arrow_array::UInt8Array::from(bytes.concat())),
                    None,
                )?),
            ],
        )?));
        start = end;
    }
    Dataset::write(
        RecordBatchIterator::new(batches.into_iter(), schema),
        uri,
        Some(WriteParams {
            mode,
            ..Default::default()
        }),
    )
    .await?;
    Ok(())
}

/// Build a Lance IVF_FLAT index with the Hamming metric on the `code` column of a dataset written by `save_complex`.
/// Datasets written before this column existed have no `code` and return an error (re-save them).
pub async fn build_hamming_index(uri: &str, num_partitions: usize) -> Res<()> {
    use lance::index::vector::VectorIndexParams;
    use lance::index::DatasetIndexExt;
    use lance_index::IndexType;
    use lance_linalg::distance::DistanceType;
    let mut ds = Dataset::open(uri).await?;
    if ds.schema().field("code").is_none() {
        return Err("dataset has no `code` column; save it again with save_complex".into());
    }
    let params = VectorIndexParams::ivf_flat(num_partitions, DistanceType::Hamming);
    ds.create_index(&["code"], IndexType::Vector, None, &params, true)
        .await?;
    Ok(())
}

/// First stage through the Lance Hamming index: ids of the `n` rows whose sign code is nearest the query code
/// (`ComplexIndex::query_code_bytes`), probing `nprobes` partitions. Pass the ids to `ComplexIndex::rerank`.
/// Tombstoned rows are not filtered here (rerank skips them), so ask for a few more than needed after removals.
pub async fn hamming_candidates(
    uri: &str,
    query_code: &[u8],
    n: usize,
    nprobes: usize,
) -> Res<Vec<usize>> {
    use lance_linalg::distance::DistanceType;
    let ds = Dataset::open(uri).await?;
    let q = arrow_array::UInt8Array::from(query_code.to_vec());
    let mut sc = ds.scan();
    sc.nearest("code", &q, n)?
        .distance_metric(DistanceType::Hamming)
        .nprobes(nprobes);
    sc.project(&["id"])?;
    let batches: Vec<RecordBatch> = sc.try_into_stream().await?.try_collect().await?;
    let mut ids = Vec::new();
    for b in &batches {
        let col = b.column_by_name("id").ok_or("missing id column")?;
        ids.extend(
            col.as_primitive::<arrow_array::types::UInt64Type>()
                .values()
                .iter()
                .map(|&v| v as usize),
        );
    }
    Ok(ids)
}

/// Read a [`ComplexIndex`] back from `uri`, ordered by id.
pub async fn load_complex(uri: &str) -> Res<ComplexIndex> {
    let ds = Dataset::open(uri).await?;
    let batches: Vec<RecordBatch> = ds.scan().try_into_stream().await?.try_collect().await?;
    let mut rows: Vec<(u64, CVec, Binary, bool)> = Vec::new();
    let mut dim = 0usize;
    for b in &batches {
        let ids = named(b, "id")?
            .as_primitive_opt::<arrow_array::types::UInt64Type>()
            .ok_or_else(|| bad_type("id", "UInt64"))?;
        let re = named(b, "re")?
            .as_fixed_size_list_opt()
            .ok_or_else(|| bad_type("re", "a FixedSizeList"))?;
        let im = named(b, "im")?
            .as_fixed_size_list_opt()
            .ok_or_else(|| bad_type("im", "a FixedSizeList"))?;
        let bins = named(b, "binary")?
            .as_fixed_size_binary_opt()
            .ok_or_else(|| bad_type("binary", "FixedSizeBinary"))?;
        let dels = match b.column_by_name("deleted") {
            Some(c) => Some(
                c.as_boolean_opt()
                    .ok_or_else(|| bad_type("deleted", "Boolean"))?
                    .clone(),
            ),
            None => None,
        };
        dim = re.value_length() as usize;
        if im.value_length() as usize != dim || bins.value_length() as usize * 8 != 2 * dim {
            return Err("`re`, `im` and `binary` lengths are inconsistent".into());
        }
        let floats = |l: &arrow_array::FixedSizeListArray, i: usize, name: &str| -> Res<Vec<f32>> {
            Ok(l.value(i)
                .as_primitive_opt::<Float32Type>()
                .ok_or_else(|| bad_type(name, "a list of Float32"))?
                .values()
                .to_vec())
        };
        for i in 0..b.num_rows() {
            rows.push((
                ids.value(i),
                CVec {
                    re: floats(re, i, "re")?,
                    im: floats(im, i, "im")?,
                },
                Binary {
                    words: bytes_to_words(bins.value(i)),
                    dim: 2 * dim,
                },
                dels.as_ref().map(|d| d.value(i)).unwrap_or(false),
            ));
        }
    }
    rows.sort_by_key(|r| r.0);
    if rows.is_empty() {
        return Err("dataset has no rows".into());
    }
    check_dense_ids(&rows.iter().map(|r| r.0).collect::<Vec<_>>())?;
    let (mut recs, mut binaries, mut deleted) = (Vec::new(), Vec::new(), Vec::new());
    for (_, r, bin, d) in rows {
        recs.push(r);
        binaries.push(bin);
        deleted.push(d);
    }
    match ds.schema().metadata.get(CENTER_KEY) {
        Some(hex) => {
            let center: Vec<f32> = hex
                .as_bytes()
                .chunks(8)
                .map(|c| {
                    u32::from_str_radix(std::str::from_utf8(c).unwrap_or("0"), 16)
                        .map(f32::from_bits)
                })
                .collect::<Result<_, _>>()?;
            if center.len() != 2 * dim {
                return Err("stored centre has the wrong length".into());
            }
            Ok(
                ComplexIndex::from_parts_centered(dim, recs, binaries, center)
                    .with_deleted(deleted),
            )
        }
        None => Ok(ComplexIndex::from_parts(dim, recs, binaries).with_deleted(deleted)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Encoder, Fpe};

    #[tokio::test(flavor = "multi_thread")]
    async fn centred_complex_index_round_trips_with_its_centre() {
        use crate::fit_center;
        let dim = 256;
        let fpe = Fpe::new(dim, 8, 0.8);
        let recs: Vec<_> = (0..400)
            .map(|i| {
                let x = (i as f32) * 0.02 - 4.0;
                fpe.joint([("a", x), ("b", (x * 1.3).cos()), ("c", x * 0.4)])
            })
            .collect();
        let mut idx = ComplexIndex::new_centered(dim, fit_center(&recs));
        for r in &recs {
            idx.add(r.clone());
        }
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().join("cc.lance");
        let uri = uri.to_str().unwrap();
        save_complex(&idx, uri).await.unwrap();
        let back = load_complex(uri).await.unwrap();
        assert!(back.has_center());
        assert_eq!(back.center(), idx.center()); // bit-exact
        assert_eq!(back.bins(), idx.bins());
        assert_eq!(back.records(), idx.records());
        let x = 100.0f32 * 0.02 - 4.0 + 0.003;
        let q = fpe.joint([("a", x), ("b", (x * 1.3).cos()), ("c", x * 0.4)]);
        assert_eq!(idx.search(&q, 25, 5), back.search(&q, 25, 5));
        // an uncentred index still round-trips without a centre
        let mut plain = ComplexIndex::new(dim);
        for r in &recs {
            plain.add(r.clone());
        }
        let uri2 = dir.path().join("pc.lance");
        let uri2 = uri2.to_str().unwrap();
        save_complex(&plain, uri2).await.unwrap();
        assert!(!load_complex(uri2).await.unwrap().has_center());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn complex_edits_persist_and_append() {
        use crate::fit_center;
        let dim = 128;
        let fpe = Fpe::new(dim, 5, 0.8);
        let rec = |i: usize| {
            let x = (i as f32) * 0.05 - 3.0;
            fpe.joint([("a", x), ("b", (x * 1.7).sin())])
        };
        let all: Vec<_> = (0..60).map(rec).collect();
        let mut idx = ComplexIndex::new_centered(dim, fit_center(&all));
        for r in &all[..40] {
            idx.add(r.clone());
        }
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().join("e.lance");
        let uri = uri.to_str().unwrap();
        save_complex(&idx, uri).await.unwrap();
        for r in &all[40..] {
            idx.add(r.clone());
        }
        idx.remove(7);
        idx.remove(50);
        idx.update(10, rec(59));
        append_new_complex(&idx, uri, 40).await.unwrap();
        let partial = load_complex(uri).await.unwrap();
        assert_eq!(partial.len(), 60);
        assert!(partial.has_center());
        assert!(partial.is_deleted(50) && !partial.is_deleted(7));
        save_complex(&idx, uri).await.unwrap();
        let back = load_complex(uri).await.unwrap();
        assert_eq!(back.live_len(), 58);
        assert!(back.is_deleted(7) && back.is_deleted(50));
        assert_eq!(back.records(), idx.records());
        let q = rec(59);
        assert_eq!(idx.search(&q, 60, 5), back.search(&q, 60, 5));
        assert!(back.search(&rec(50), 60, 60).iter().all(|h| h.id != 50));
        assert_eq!(back.compact().len(), 58);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn lance_hamming_index_first_stage_matches_in_memory_search() {
        use crate::fit_center;
        let dim = 256;
        let fpe = Fpe::new(dim, 5, 0.8);
        let rec = |i: usize| {
            let x = (i as f32) * 0.004 - 4.0;
            fpe.joint([("a", x), ("b", (x * 1.7).sin()), ("c", (x * 0.3).cos())])
        };
        let all: Vec<_> = (0..2000).map(rec).collect();
        let mut idx = ComplexIndex::new_centered(dim, fit_center(&all));
        for r in &all {
            idx.add(r.clone());
        }
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().join("h.lance");
        let uri = uri.to_str().unwrap();
        save_complex(&idx, uri).await.unwrap();
        build_hamming_index(uri, 8).await.unwrap();
        let (mut agree, mut total) = (0usize, 0usize);
        for qi in (0..2000).step_by(97) {
            let q = rec(qi);
            let ids = hamming_candidates(uri, &idx.query_code_bytes(&q), 100, 8)
                .await
                .unwrap();
            assert!(!ids.is_empty());
            let lance_hits = idx.rerank(&q, &ids, 10);
            let mem_hits = idx.search(&q, 100, 10);
            // the exact copy of the query is always found
            assert_eq!(lance_hits[0].id, qi);
            let m: std::collections::HashSet<_> = mem_hits.iter().map(|h| h.id).collect();
            agree += lance_hits.iter().filter(|h| m.contains(&h.id)).count();
            total += mem_hits.len();
        }
        // probing every partition with the same candidate budget should reproduce the brute-force Hamming candidates closely
        assert!(agree as f32 / total as f32 > 0.9, "overlap {agree}/{total}");
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn tombstones_and_appended_rows_persist() {
        let dim = 128;
        let mk = |seed: u64| {
            let mut v = vec![0i32; dim];
            let mut z = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            for x in v.iter_mut() {
                z ^= z << 13;
                z ^= z >> 7;
                z ^= z << 17;
                *x = if z & 1 == 0 { 3 } else { -3 };
            }
            crate::Bundle(v)
        };
        let mut idx = HvIndex::new(dim);
        for s in 0..40u64 {
            idx.add(mk(s + 1));
        }
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().join("t.lance");
        let uri = uri.to_str().unwrap();
        save(&idx, uri).await.unwrap();
        // edits: add 10 records, remove two
        for s in 40..50u64 {
            idx.add(mk(s + 1));
        }
        idx.remove(3);
        idx.remove(45);
        append_new(&idx, uri, 40).await.unwrap();
        // the append carries the new rows (with their own flags) but not the tombstone on the already-saved row 3
        let partial = load(uri).await.unwrap();
        assert_eq!(partial.len(), 50);
        assert!(partial.is_deleted(45) && !partial.is_deleted(3));
        save(&idx, uri).await.unwrap();
        let back = load(uri).await.unwrap();
        assert_eq!(back.len(), 50);
        assert_eq!(back.live_len(), 48);
        assert!(back.is_deleted(3) && back.is_deleted(45));
        let q = mk(46);
        assert_eq!(idx.search(&q, 50, 5), back.search(&q, 50, 5));
        assert_ne!(back.search(&q, 50, 1)[0].id, 45);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn loading_a_foreign_dataset_returns_an_error_instead_of_panicking() {
        let schema = Arc::new(Schema::new(vec![Field::new("id", DataType::Int32, false)]));
        let batch =
            RecordBatch::try_new(schema.clone(), vec![Arc::new(Int32Array::from(vec![1, 2]))])
                .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().join("f.lance");
        let uri = uri.to_str().unwrap();
        Dataset::write(RecordBatchIterator::new(vec![Ok(batch)], schema), uri, None)
            .await
            .unwrap();
        assert!(load(uri).await.is_err());
        assert!(load_complex(uri).await.is_err());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn saving_an_empty_index_is_refused_and_leaves_an_existing_dataset_alone() {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().join("e.lance");
        let uri = uri.to_str().unwrap();
        let mut idx = HvIndex::new(128);
        idx.add(crate::Bundle(vec![1; 128]));
        save(&idx, uri).await.unwrap();
        assert!(save(&HvIndex::new(128), uri).await.is_err());
        assert!(save_complex(&ComplexIndex::new(64), uri).await.is_err());
        assert_eq!(load(uri).await.unwrap().len(), 1);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn append_with_a_wrong_row_count_is_rejected() {
        let dim = 128;
        let mk = |s: i32| {
            crate::Bundle(
                (0..dim as i32)
                    .map(|i| if (i + s) % 3 == 0 { 2 } else { -2 })
                    .collect(),
            )
        };
        let mut idx = HvIndex::new(dim);
        for s in 0..40 {
            idx.add(mk(s));
        }
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().join("w.lance");
        let uri = uri.to_str().unwrap();
        save(&idx, uri).await.unwrap();
        for s in 40..50 {
            idx.add(mk(s));
        }
        // 30 rows claimed, 40 on disk: would write ids 30..50 over the existing 30..40
        assert!(append_new(&idx, uri, 30).await.is_err());
        // 45 claimed, 40 on disk: would leave a gap at ids 40..45
        assert!(append_new(&idx, uri, 45).await.is_err());
        assert_eq!(load(uri).await.unwrap().len(), 40);
        append_new(&idx, uri, 40).await.unwrap();
        assert_eq!(load(uri).await.unwrap().len(), 50);
        assert!(check_dense_ids(&[0, 1, 1, 2]).is_err() && check_dense_ids(&[0, 2]).is_err());
        assert!(check_dense_ids(&[0, 1, 2]).is_ok());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn complex_round_trip_preserves_records_and_search_results() {
        let dim = 256;
        let fpe = Fpe::new(dim, 5, 0.8);
        let mut idx = ComplexIndex::new(dim);
        for i in 0..500 {
            let x = (i as f32) * 0.013 - 3.0;
            idx.add(fpe.joint([("a", x), ("b", (x * 1.7).sin()), ("c", -x * 0.5)]));
        }
        let dir = tempfile::tempdir().unwrap();
        let uri = dir.path().join("c.lance");
        let uri = uri.to_str().unwrap();
        save_complex(&idx, uri).await.unwrap();
        let back = load_complex(uri).await.unwrap();

        assert_eq!(back.len(), 500);
        assert_eq!(back.dim(), dim);
        assert_eq!(back.records(), idx.records());
        assert_eq!(back.bins(), idx.bins());
        let x = 250.0f32 * 0.013 - 3.0 + 0.002;
        let q = fpe.joint([("a", x), ("b", (x * 1.7).sin()), ("c", -x * 0.5)]);
        assert_eq!(idx.search(&q, 30, 5), back.search(&q, 30, 5));
    }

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
