use super::{Fixture, Result, fail, initialize_ort, models, recent, selected};
use hintweave::{Checkpoint, Decay, EmbeddingSpec, Request, Turn, cosine, enrich, eval::FitReport};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap, fs::File, hint::black_box, io::BufReader, path::Path, time::Instant,
};

#[derive(Deserialize)]
struct Cache {
    spaces: Vec<CachedSpace>,
}

#[derive(Deserialize)]
struct CachedSpace {
    id: String,
    family: String,
    dimension: usize,
    documents: Vec<CachedDocument>,
    cases: Vec<CachedCase>,
}

#[derive(Deserialize)]
struct CachedDocument {
    id: String,
    kb: String,
    vector: Vec<f32>,
}

#[derive(Deserialize)]
struct CachedCase {
    id: String,
    split: String,
    kb: String,
    query: Vec<f32>,
    turns: Vec<CachedTurn>,
}

#[derive(Deserialize)]
struct CachedTurn {
    order: u64,
    role: hintweave::Role,
    corrects: Option<u64>,
    vector: Vec<f32>,
}

#[derive(Debug, Serialize)]
struct Timing {
    samples: usize,
    p50_ms: f64,
    p95_ms: f64,
    online_recall_at_10: f64,
    online_mrr_at_10: f64,
}

#[derive(Serialize)]
struct Report {
    family: String,
    space: String,
    fit_kind: String,
    threads: usize,
    test_cases: usize,
    max_docs_per_index: usize,
    max_cached_history: usize,
    selector_reembeds: usize,
    score: &'static str,
    cache_batch_to_live_cosine_min: f64,
    cache_batch_to_live_cosine_p50: f64,
    timings: BTreeMap<&'static str, Timing>,
}

pub fn run(args: &[String]) -> Result<()> {
    if !(5..=7).contains(&args.len()) {
        return Err(fail(
            "usage: hintweave-encode bench MODEL_ROOT TEXT_FIXTURE CACHE FIT_OR_CHECKPOINT FAMILY [THREADS=2] [SAMPLES=120]",
        ));
    }
    let threads = args.get(5).map_or(Ok(2), |v| v.parse::<usize>())?;
    let samples = args.get(6).map_or(Ok(120), |v| v.parse::<usize>())?;
    if !(1..=32).contains(&threads) || !(1..=100_000).contains(&samples) {
        return Err(fail("expected 1..32 threads and 1..100000 samples"));
    }
    let source: Fixture = serde_json::from_reader(BufReader::new(File::open(&args[1])?))?;
    let cache: Cache = serde_json::from_reader(BufReader::new(File::open(&args[2])?))?;
    let family = &args[4];
    let model = models::MODELS
        .iter()
        .find(|m| m.family == family)
        .ok_or_else(|| fail(format!("unknown encoder family {family}")))?;
    let space = cache
        .spaces
        .into_iter()
        .find(|s| s.family == *family && s.id == model.identity)
        .ok_or_else(|| fail("pipeline requires the exact cache/model space identifier"))?;
    let (scorer, selector, fit_kind) = if args[3] == "heuristic" {
        (
            Checkpoint::heuristic(Decay::PowerLaw),
            None,
            "fixed heuristic",
        )
    } else {
        let json = std::fs::read_to_string(&args[3])?;
        match Checkpoint::from_json(&json) {
            Ok(checkpoint) => (checkpoint, None, "compact checkpoint"),
            Err(_) => {
                let fit = FitReport::from_json(&json)?;
                (fit.checkpoint, fit.selector, "full fit")
            }
        }
    };
    let simple = Checkpoint::weighted(Decay::Recency);
    let spec = EmbeddingSpec {
        id: space.id.clone(),
        dimension: space.dimension,
    };
    let mut by_kb: BTreeMap<&str, Vec<&CachedDocument>> = BTreeMap::new();
    for doc in &space.documents {
        by_kb.entry(&doc.kb).or_default().push(doc);
    }
    let text = source
        .cases
        .iter()
        .map(|case| (case.id.as_str(), case))
        .collect::<BTreeMap<_, _>>();
    let mut prepared = Vec::new();
    for cached in space.cases.iter().filter(|c| c.split == "test") {
        let case = text
            .get(cached.id.as_str())
            .ok_or_else(|| fail("case IDs differ between cache and source fixture"))?;
        if case.kb != cached.kb || case.split != cached.split {
            return Err(fail("case split or index mismatch"));
        }
        let docs = by_kb
            .get(cached.kb.as_str())
            .ok_or_else(|| fail("test case has no index"))?;
        let request = Request {
            query: cached.query.clone(),
            space: spec.clone(),
            target: spec.clone(),
            history: cached
                .turns
                .iter()
                .map(|turn| Turn {
                    order: turn.order,
                    role: turn.role,
                    embedding: turn.vector.clone(),
                    space: spec.clone(),
                    corrects: turn.corrects,
                })
                .collect(),
        };
        prepared.push((case, request, docs));
    }
    if prepared.is_empty() {
        return Err(fail("pipeline requires at least one test case"));
    }
    initialize_ort()?;
    let mut runtime = models::Encoder::load(model, Path::new(&args[0]), threads)?;
    let warmups = prepared.len().min(20);
    let mut values: BTreeMap<&str, Vec<(f64, f64, f64)>> = BTreeMap::new();
    let mut cache_cosines = Vec::new();
    let mut selector_reembeds = 0;
    let score = "cosine exhaustive scan with sorted top-10";
    let mut methods = vec!["query_only", "weighted_recency", "adapted", "recent_concat"];
    if selector.is_some() {
        methods.push("selected_concat");
    }
    for i in 0..samples + warmups {
        let (case, cached_request, docs) = &prepared[i % prepared.len()];
        for offset in 0..methods.len() {
            let method = methods[(i + offset) % methods.len()];
            let start = Instant::now();
            let raw = if method == "recent_concat" {
                recent(&case.history, &case.query)
            } else {
                case.query.clone()
            };
            let vector = runtime
                .batch(&[black_box(raw.as_str())], false)?
                .pop()
                .ok_or_else(|| fail("model returned no vector"))?;
            let mut compare = None;
            let ranked_vector = match method {
                "adapted" | "weighted_recency" => {
                    let mut request = cached_request.clone();
                    request.query = vector;
                    enrich(
                        &request,
                        if method == "adapted" {
                            &scorer
                        } else {
                            &simple
                        },
                    )?
                    .vector
                }
                "query_only" => {
                    compare = Some(&cached_request.query);
                    vector
                }
                "selected_concat" => {
                    let mut request = cached_request.clone();
                    request.query = vector;
                    let chosen = selector
                        .as_ref()
                        .ok_or_else(|| fail("no trained selector in fit"))?
                        .select_order(&request)?;
                    if let Some(order) = chosen {
                        let turn = case
                            .history
                            .iter()
                            .find(|t| t.order == order)
                            .ok_or_else(|| fail("case turn differs from cache"))?;
                        selector_reembeds += usize::from(i >= warmups);
                        let text = selected(turn, &case.query);
                        runtime
                            .batch(&[black_box(text.as_str())], false)?
                            .pop()
                            .ok_or_else(|| fail("model returned no selected vector"))?
                    } else {
                        request.query
                    }
                }
                _ => vector,
            };
            let mut ranked = docs
                .iter()
                .map(|doc| Ok((doc.id.as_str(), cosine(&ranked_vector, &doc.vector)?)))
                .collect::<Result<Vec<_>>>()?;
            ranked.sort_unstable_by(|(a, av), (b, bv)| bv.total_cmp(av).then_with(|| a.cmp(b)));
            let top = black_box(&ranked[..10.min(ranked.len())]);
            let elapsed = start.elapsed().as_secs_f64() * 1000.0;
            if i >= warmups {
                let mut first = 0.0;
                let mut hits = 0;
                for (index, &(id, _)) in top.iter().enumerate() {
                    if case.gold.iter().any(|gold| gold == id) {
                        hits += 1;
                        if first == 0.0 {
                            first = 1.0 / (index + 1) as f64;
                        }
                    }
                }
                if case.gold.is_empty() {
                    return Err(fail("test case has no gold relevance"));
                }
                values.entry(method).or_default().push((
                    elapsed,
                    f64::from(hits) / case.gold.len() as f64,
                    first,
                ));
                if let Some(compare) = compare {
                    cache_cosines.push(cosine(&ranked_vector, compare)?);
                }
            }
        }
    }
    cache_cosines.sort_by(f64::total_cmp);
    let report = Report {
        family: family.clone(),
        space: space.id,
        fit_kind: fit_kind.to_string(),
        threads,
        test_cases: prepared.len(),
        max_docs_per_index: prepared
            .iter()
            .map(|(_, _, docs)| docs.len())
            .max()
            .unwrap_or(0),
        max_cached_history: prepared
            .iter()
            .map(|(_, req, _)| req.history.len())
            .max()
            .unwrap_or(0),
        selector_reembeds,
        score,
        cache_batch_to_live_cosine_min: cache_cosines[0],
        cache_batch_to_live_cosine_p50: nearest_rank(&cache_cosines, 0.5),
        timings: values
            .into_iter()
            .map(|(name, data)| {
                let mut elapsed = data.iter().map(|row| row.0).collect::<Vec<_>>();
                elapsed.sort_by(f64::total_cmp);
                (
                    name,
                    Timing {
                        samples: data.len(),
                        p50_ms: nearest_rank(&elapsed, 0.5),
                        p95_ms: nearest_rank(&elapsed, 0.95),
                        online_recall_at_10: data.iter().map(|row| row.1).sum::<f64>()
                            / data.len() as f64,
                        online_mrr_at_10: data.iter().map(|row| row.2).sum::<f64>()
                            / data.len() as f64,
                    },
                )
            })
            .collect(),
    };
    println!("{}", serde_json::to_string_pretty(&report)?);
    Ok(())
}

pub fn nearest_rank(sorted: &[f64], pct: f64) -> f64 {
    sorted[((sorted.len() as f64 * pct).ceil() as usize).saturating_sub(1)]
}
