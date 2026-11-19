//! Hypervector search tied to a lance-csr graph, on one set of Lance tables.
//!
//!   cargo run --release -p lance-csr-hv --features graph --example graph_demo
//!
//! Three Lance datasets live side by side in a temporary directory:
//!   person.lance : id, name, city, job, hobby          (the entity table the graph engine reads)
//!   knows.lance  : src_id, dst_id                      (relationships)
//!   hv.lance     : id, bundle, binary                  (hypervector columns written by `store::save`)
//!
//! Flow: (1) an exact Cypher query for a description with one wrong fact finds nothing; (2) the two-stage
//! hypervector search over the same people ranks the right person first even though that fact is wrong, and
//! attribution shows which stated facts matched and which did not; (3) the engine expands the hypervector
//! candidates through exact KNOWS edges. A second description WITHOUT the unique name is also shown: it fits
//! many people equally well, so no method can single one out, and the demo prints how many match exactly.
//! Synthetic data; this demonstrates the plumbing, not accuracy.

use std::collections::HashMap;
use std::sync::Arc;

use arrow_array::{
    cast::AsArray, Array, Int64Array, RecordBatch, RecordBatchIterator, StringArray,
};
use arrow_schema::{DataType, Field, Schema};
use lance::dataset::{Dataset, WriteMode, WriteParams};
use lance_csr::{CypherEngine, EngineSource, GraphConfig};
use lance_csr_hv::{store, Bundle, Encoder, HvIndex};

const CITIES: [&str; 8] = [
    "Berlin", "Lisbon", "Osaka", "Lima", "Oslo", "Cairo", "Perth", "Quito",
];
const JOBS: [&str; 10] = [
    "nurse", "welder", "teacher", "pilot", "chef", "farmer", "actuary", "tailor", "diver", "poet",
];
const HOBBIES: [&str; 12] = [
    "chess",
    "climbing",
    "pottery",
    "sailing",
    "jazz",
    "birding",
    "baking",
    "fencing",
    "origami",
    "kayaking",
    "karaoke",
    "gardening",
];

fn pick(i: usize, salt: usize, n: usize) -> usize {
    (i.wrapping_mul(2_654_435_761)
        .wrapping_add(salt.wrapping_mul(40_503))
        >> 7)
        % n
}

async fn write(
    batch: RecordBatch,
    uri: &str,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let schema = batch.schema();
    Dataset::write(
        RecordBatchIterator::new([Ok(batch)], schema),
        uri,
        Some(WriteParams {
            mode: WriteMode::Create,
            ..Default::default()
        }),
    )
    .await?;
    Ok(())
}

fn col_str(b: &RecordBatch, i: usize) -> Vec<String> {
    let a = b.column(i).as_string::<i32>();
    (0..a.len()).map(|r| a.value(r).to_string()).collect()
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let n = 2000usize;
    let dim = 4096;
    let dir = tempfile::tempdir()?;
    let person_uri = dir.path().join("person.lance").display().to_string();
    let knows_uri = dir.path().join("knows.lance").display().to_string();
    let hv_uri = dir.path().join("hv.lance").display().to_string();

    // ---- data: people with unique names and three attributes
    let people: Vec<(String, &str, &str, &str)> = (0..n)
        .map(|i| {
            (
                format!("Person{i}"),
                CITIES[pick(i, 1, CITIES.len())],
                JOBS[pick(i, 2, JOBS.len())],
                HOBBIES[pick(i, 3, HOBBIES.len())],
            )
        })
        .collect();
    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Int64, false),
        Field::new("name", DataType::Utf8, false),
        Field::new("city", DataType::Utf8, false),
        Field::new("job", DataType::Utf8, false),
        Field::new("hobby", DataType::Utf8, false),
    ]));
    write(
        RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int64Array::from_iter_values(0..n as i64)),
                Arc::new(StringArray::from_iter_values(
                    people.iter().map(|p| p.0.clone()),
                )),
                Arc::new(StringArray::from_iter_values(people.iter().map(|p| p.1))),
                Arc::new(StringArray::from_iter_values(people.iter().map(|p| p.2))),
                Arc::new(StringArray::from_iter_values(people.iter().map(|p| p.3))),
            ],
        )?,
        &person_uri,
    )
    .await?;
    // each person knows three others
    let (mut src, mut dst) = (Vec::new(), Vec::new());
    for i in 0..n {
        for k in 1..=3 {
            src.push(i as i64);
            dst.push(((i * 7 + k * 131) % n) as i64);
        }
    }
    write(
        RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("src_id", DataType::Int64, false),
                Field::new("dst_id", DataType::Int64, false),
            ])),
            vec![
                Arc::new(Int64Array::from(src)),
                Arc::new(Int64Array::from(dst)),
            ],
        )?,
        &knows_uri,
    )
    .await?;

    // ---- hypervector index over the same people (id = row = person id), persisted next to them
    let enc = Encoder::new(7, dim);
    let mut index = HvIndex::new(dim);
    for p in &people {
        index.add(enc.node([
            ("name", p.0.as_str()),
            ("city", p.1),
            ("job", p.2),
            ("hobby", p.3),
        ]));
    }
    store::save(&index, &hv_uri).await?;
    let index = store::load(&hv_uri).await?; // use the persisted copy, not the in-memory one
    println!(
        "{n} people, hypervector columns persisted and reloaded ({} rows, dim {})",
        index.len(),
        index.dim()
    );

    // ---- graph engine over the same entity and relationship tables
    let config = GraphConfig::builder()
        .node_table("Person", "id")
        .rel_table("KNOWS", "Person", "Person", "src_id", "dst_id")
        .build()?;
    let sources = HashMap::from([
        (
            "Person".to_string(),
            EngineSource::open_lance(person_uri, None, HashMap::new()).await?,
        ),
        (
            "KNOWS".to_string(),
            EngineSource::open_lance(knows_uri, None, HashMap::new()).await?,
        ),
    ]);
    let engine = CypherEngine::new(config, sources, true).await?;

    // ---- the person we are looking for, described partly and partly wrong
    let target = 1234usize;
    let t = &people[target];
    let wrong_hobby = HOBBIES[(pick(target, 3, HOBBIES.len()) + 5) % HOBBIES.len()];
    println!(
        "\ntarget: {} ({}, {}, {}); description given: name={}, city={}, job={}, hobby={} (wrong)",
        t.0, t.1, t.2, t.3, t.0, t.1, t.2, wrong_hobby
    );

    // (1) exact graph query with the full (partly wrong) description
    let exact = engine
        .execute(
            "MATCH (p:Person {name: $name, city: $city, job: $job, hobby: $hobby}) RETURN p.id AS id, p.name AS name",
            HashMap::from([
                ("name".to_string(), serde_json::json!(t.0)),
                ("city".to_string(), serde_json::json!(t.1)),
                ("job".to_string(), serde_json::json!(t.2)),
                ("hobby".to_string(), serde_json::json!(wrong_hobby)),
            ]),
        )
        .await?;
    println!(
        "\n(1) exact Cypher on the wrong description: {} rows",
        exact.num_rows()
    );

    // (2) two-stage hypervector search over the same people
    let query_facts: Vec<(String, Bundle)> = [
        ("name", t.0.as_str()),
        ("city", t.1),
        ("job", t.2),
        ("hobby", wrong_hobby),
    ]
    .iter()
    .map(|(r, v)| (format!("{r}={v}"), enc.fact(r, v)))
    .collect();
    let q = lance_csr_hv::bundle(query_facts.iter().map(|(_, b)| b), dim);
    let hits = index.search(&q, 100, 5);
    println!("\n(2) hypervector search (Hamming top-100, exact re-rank), top 5:");
    for h in &hits {
        let p = &people[h.id];
        let mark = if h.id == target { "  <-- target" } else { "" };
        println!(
            "    id {:>4}  cos {:.3}  {} ({}, {}, {}){mark}",
            h.id, h.score, p.0, p.1, p.2, p.3
        );
    }
    let top = hits[0].id;
    println!("    top-ranked hit is the target: {}", top == target);
    println!("    attribution for id {top}:");
    for (label, c) in index.attribute(top, &query_facts) {
        println!("      {label:<18} {c:>6}");
    }

    // (3) exact expansion of the hypervector candidates through KNOWS edges
    println!("\n(3) exact KNOWS expansion of the top 3 hypervector candidates:");
    for h in hits.iter().take(3) {
        let r = engine
            .execute(
                "MATCH (a:Person {id: $id})-[:KNOWS]->(b:Person) RETURN b.name AS friend ORDER BY friend",
                HashMap::from([("id".to_string(), serde_json::json!(h.id as i64))]),
            )
            .await?;
        let friends = col_str(&r, 0);
        println!("    {} knows {}", people[h.id].0, friends.join(", "));
    }

    // (4) the same description without the unique name is ambiguous: many people share city and job
    let ambiguous = engine
        .execute(
            "MATCH (p:Person {city: $city, job: $job}) RETURN count(*) AS n",
            HashMap::from([
                ("city".to_string(), serde_json::json!(t.1)),
                ("job".to_string(), serde_json::json!(t.2)),
            ]),
        )
        .await?;
    let count = ambiguous
        .column(0)
        .as_primitive::<arrow_array::types::Int64Type>()
        .value(0);
    println!(
        "\n(4) without the name, city + job alone match {count} people exactly, so no method can single out the target"
    );
    Ok(())
}
