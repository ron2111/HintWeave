#[cfg(feature = "pipeline")]
mod contextual;
#[cfg(feature = "pipeline")]
mod full_history;
mod models;
#[cfg(feature = "pipeline")]
mod pipeline;
#[cfg(feature = "pipeline")]
mod rerank;
#[cfg(feature = "pipeline")]
mod timing;

use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fs::{self, File, OpenOptions},
    io::{BufReader, BufWriter, Write},
    path::Path,
    time::Instant,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

fn fail(message: impl Into<String>) -> Box<dyn std::error::Error + Send + Sync> {
    std::io::Error::other(message.into()).into()
}

#[derive(Debug, Deserialize)]
struct Fixture {
    docs: Vec<Doc>,
    cases: Vec<Case>,
}

#[derive(Debug, Deserialize)]
struct Doc {
    id: String,
    kb: String,
    source: Option<String>,
    text: String,
}

#[derive(Debug, Deserialize)]
struct Case {
    id: String,
    split: String,
    kb: String,
    source: Option<String>,
    topic: String,
    conversation: String,
    pair: Option<String>,
    language: String,
    slice: String,
    query: String,
    history: Vec<Turn>,
    gold: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct Turn {
    text: String,
    role: String,
    order: u64,
    corrects: Option<u64>,
}

#[derive(Serialize)]
struct Corpus<'a> {
    version: u8,
    source: &'a str,
    spaces: Vec<Space<'a>>,
}

#[derive(Serialize)]
struct Space<'a> {
    id: &'a str,
    family: &'a str,
    dimension: usize,
    documents: Vec<EncodedDoc<'a>>,
    cases: Vec<EncodedCase<'a>>,
}

#[derive(Serialize)]
struct EncodedDoc<'a> {
    id: &'a str,
    kb: &'a str,
    source: Option<&'a str>,
    vector: &'a [f32],
}

#[derive(Serialize)]
struct EncodedCase<'a> {
    id: &'a str,
    split: &'a str,
    kb: &'a str,
    source: Option<&'a str>,
    topic: &'a str,
    conversation: &'a str,
    pair: Option<&'a str>,
    slices: [&'a str; 2],
    positive_ids: &'a [String],
    query: &'a [f32],
    turns: Vec<EncodedTurn<'a>>,
    recent_concat: Option<&'a [f32]>,
    selected_concat: Vec<EncodedSelection<'a>>,
}

#[derive(Serialize)]
struct EncodedTurn<'a> {
    order: u64,
    role: &'a str,
    corrects: Option<u64>,
    vector: &'a [f32],
}

#[derive(Serialize)]
struct EncodedSelection<'a> {
    order: u64,
    vector: &'a [f32],
}

fn selected(turn: &Turn, query: &str) -> String {
    format!("{}\n{query}", turn.text)
}

fn recent(turns: &[Turn], query: &str) -> String {
    turns[turns.len().saturating_sub(4)..]
        .iter()
        .map(|turn| turn.text.as_str())
        .chain(std::iter::once(query))
        .collect::<Vec<_>>()
        .join("\n")
}

type CacheText = (bool, String);
type CachePositions = HashMap<CacheText, usize>;

fn collect_texts(fixture: &Fixture) -> (Vec<CacheText>, CachePositions) {
    let mut texts = BTreeMap::new();
    let mut add = |is_doc, value: &str| {
        texts.insert((is_doc, value.to_string()), ());
    };
    for doc in &fixture.docs {
        add(true, &doc.text);
    }
    for case in &fixture.cases {
        add(false, &case.query);
        for turn in &case.history {
            add(false, &turn.text);
            add(false, &selected(turn, &case.query));
        }
        if !case.history.is_empty() {
            add(false, &recent(&case.history, &case.query));
        }
    }
    let texts = texts.into_keys().collect::<Vec<_>>();
    let cache = texts
        .iter()
        .enumerate()
        .map(|(i, k)| (k.clone(), i))
        .collect();
    (texts, cache)
}

fn space<'a>(
    model: &'a models::Model,
    fixture: &'a Fixture,
    positions: &CachePositions,
    dimension: usize,
    vectors: &'a [Vec<f32>],
) -> Space<'a> {
    let vector = |doc, text: &str| &vectors[positions[&(doc, text.to_string())]][..];
    Space {
        id: model.identity,
        family: model.family,
        dimension,
        documents: fixture
            .docs
            .iter()
            .map(|doc| EncodedDoc {
                id: &doc.id,
                kb: &doc.kb,
                source: doc.source.as_deref(),
                vector: vector(true, &doc.text),
            })
            .collect(),
        cases: fixture
            .cases
            .iter()
            .map(|case| EncodedCase {
                id: &case.id,
                split: &case.split,
                kb: &case.kb,
                source: case.source.as_deref(),
                topic: &case.topic,
                conversation: &case.conversation,
                pair: case.pair.as_deref(),
                slices: [&case.language, &case.slice],
                positive_ids: &case.gold,
                query: vector(false, &case.query),
                turns: case
                    .history
                    .iter()
                    .map(|turn| EncodedTurn {
                        order: turn.order,
                        role: &turn.role,
                        corrects: turn.corrects,
                        vector: vector(false, &turn.text),
                    })
                    .collect(),
                recent_concat: (!case.history.is_empty())
                    .then(|| vector(false, &recent(&case.history, &case.query))),
                selected_concat: case
                    .history
                    .iter()
                    .map(|turn| EncodedSelection {
                        order: turn.order,
                        vector: vector(false, &selected(turn, &case.query)),
                    })
                    .collect(),
            })
            .collect(),
    }
}

fn run() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    #[cfg(feature = "pipeline")]
    if args.first().map(String::as_str) == Some("bench") {
        return pipeline::run(&args[1..]);
    }
    #[cfg(feature = "pipeline")]
    if args.first().map(String::as_str) == Some("full-history") {
        return full_history::run(&args[1..]);
    }
    #[cfg(feature = "pipeline")]
    if args.first().map(String::as_str) == Some("contextual") {
        return contextual::run(&args[1..]);
    }
    #[cfg(feature = "pipeline")]
    if args.first().map(String::as_str) == Some("rerank") {
        return rerank::run(&args[1..]);
    }
    #[cfg(feature = "pipeline")]
    if args.first().map(String::as_str) == Some("time") {
        return timing::run(&args[1..]);
    }
    if args.len() < 4 || args.len() > 6 {
        return Err(fail(
            "usage: hintweave-encode MODEL_ROOT TEXT_FIXTURE OUTPUT_CORPUS SOURCE [THREADS=2] [FAMILIES=all]\n\
             Environment: ORT_DYLIB_PATH=/absolute/path/libonnxruntime.so.1.24.4\n\
             Families: comma-separated minilm,e5,bge,gemma2; all selects the three primary families",
        ));
    }
    let root = Path::new(&args[0]);
    let input = Path::new(&args[1]);
    let output = Path::new(&args[2]);
    if input == output || output.exists() && input.canonicalize()? == output.canonicalize()? {
        return Err(fail("refusing to overwrite source fixture"));
    }
    let fixture: Fixture = serde_json::from_reader(BufReader::new(File::open(input)?))?;
    eprintln!(
        "{} documents, {} cases",
        fixture.docs.len(),
        fixture.cases.len()
    );
    let source = &args[3];
    let threads = args
        .get(4)
        .map_or(Ok(2), |threads| threads.parse::<usize>())?;
    if !(1..=32).contains(&threads) {
        return Err(fail("THREADS must be 1..32"));
    }
    let families = args.get(5).map_or("all", String::as_str);
    let selected = if families == "all" {
        models::MODELS[..3].iter().collect::<Vec<_>>()
    } else {
        families
            .split(',')
            .map(|name| {
                models::MODELS
                    .iter()
                    .find(|model| model.family == name)
                    .ok_or_else(|| fail(format!("unsupported family {name}")))
            })
            .collect::<Result<Vec<_>>>()?
    };
    if selected
        .iter()
        .map(|model| model.identity)
        .collect::<HashSet<_>>()
        .len()
        != selected.len()
    {
        return Err(fail("duplicate encoder family"));
    }
    let (texts, positions) = collect_texts(&fixture);
    eprintln!("{} unique (mode, text) inputs", texts.len());
    initialize_ort()?;
    let mut encoded = Vec::with_capacity(selected.len());
    for model in &selected {
        let started = Instant::now();
        let vectors = models::encode(model, root, &texts, threads)?;
        eprintln!(
            "{}: {} vectors, {} dimensions, {:.3}s",
            model.family,
            vectors.1.len(),
            vectors.0,
            started.elapsed().as_secs_f64(),
        );
        encoded.push(vectors);
    }
    let corpus = Corpus {
        version: 1,
        source,
        spaces: selected
            .into_iter()
            .zip(&encoded)
            .map(|(model, (dimension, vectors))| {
                space(model, &fixture, &positions, *dimension, vectors)
            })
            .collect(),
    };
    let mut temporary = output.as_os_str().to_os_string();
    temporary.push(format!(".{}.partial", std::process::id()));
    let file = OpenOptions::new()
        .create_new(true)
        .write(true)
        .open(&temporary)?;
    let result = (|| -> Result<()> {
        let mut writer = BufWriter::new(file);
        serde_json::to_writer(&mut writer, &corpus)?;
        writer.write_all(b"\n")?;
        writer.flush()?;
        drop(writer);
        fs::rename(&temporary, output)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    result?;
    Ok(())
}

fn initialize_ort() -> Result<()> {
    let ort_lib = std::env::var_os("ORT_DYLIB_PATH")
        .ok_or_else(|| fail("please set ORT_DYLIB_PATH as documented"))?;
    ort::init_from(ort_lib)?.commit();
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("hintweave-encode: {e}");
        std::process::exit(1);
    }
}
