//! Fixed-index baseline. Only new full-history query strings enter the encoder.
use super::{Case, Fixture, Result, Turn, fail, initialize_ort, models};
use hintweave::eval::{Corpus, Space, Split};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::{self, BufReader},
    path::Path,
};

fn concat(history: &[Turn], query: &str) -> String {
    history
        .iter()
        .map(|turn| turn.text.as_str())
        .chain(std::iter::once(query))
        .collect::<Vec<_>>()
        .join("\n")
}

fn sha(path: &Path) -> Result<String> {
    let mut digest = Sha256::new();
    io::copy(&mut File::open(path)?, &mut digest)?;
    Ok(format!("{:x}", digest.finalize()))
}

fn unit(vector: &[f32]) -> Vec<f32> {
    let norm = vector
        .iter()
        .map(|&v| f64::from(v).powi(2))
        .sum::<f64>()
        .sqrt();
    vector
        .iter()
        .map(|&v| (f64::from(v) / norm) as f32)
        .collect()
}

#[derive(Clone, Copy, Debug, Default, Serialize)]
struct Score {
    recall_at_10: f64,
    mrr_at_10: f64,
}

fn score(vector: &[f32], index: &[(&str, Vec<f32>)], gold: &[String]) -> Score {
    let query = unit(vector);
    let mut ranked: Vec<_> = index
        .iter()
        .map(|(id, vector)| {
            let value: f64 = query
                .iter()
                .zip(vector)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            (id, value)
        })
        .collect();
    ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    let mut hits = 0_usize;
    let mut mrr = 0.0;
    for (i, (id, _)) in ranked.into_iter().take(10).enumerate() {
        if gold.iter().any(|g| g == *id) {
            hits += 1;
            if hits == 1 {
                mrr = 1.0 / (i + 1) as f64;
            }
        }
    }
    Score {
        recall_at_10: hits as f64 / gold.len() as f64,
        mrr_at_10: mrr,
    }
}

struct Row<'a> {
    case: &'a Case,
    full: Score,
    recent: Score,
    full_truncated: bool,
    recent_truncated: bool,
}

#[derive(Serialize)]
struct Aggregate {
    cases: usize,
    conversations: usize,
    max_history_messages: usize,
    more_than_four_messages: usize,
    full_query_truncated: usize,
    recent_query_truncated: usize,
    gold_labels: usize,
    multiple_gold_cases: usize,
    full_history_concat: Score,
    recent_last_four_concat: Score,
    full_minus_recent: Score,
}

fn aggregate<'a>(rows: impl Iterator<Item = &'a Row<'a>>) -> Aggregate {
    let mut n = 0;
    let mut more_than_four_messages = 0;
    let mut full_query_truncated = 0;
    let mut recent_query_truncated = 0;
    let mut max_history_messages = 0;
    let mut gold_labels = 0;
    let mut multiple_gold_cases = 0;
    let mut conversations = BTreeSet::new();
    let mut full = Score::default();
    let mut recent = Score::default();
    for row in rows {
        n += 1;
        conversations.insert(row.case.conversation.as_str());
        max_history_messages = max_history_messages.max(row.case.history.len());
        more_than_four_messages += usize::from(row.case.history.len() > 4);
        full_query_truncated += usize::from(row.full_truncated);
        recent_query_truncated += usize::from(row.recent_truncated);
        gold_labels += row.case.gold.len();
        multiple_gold_cases += usize::from(row.case.gold.len() > 1);
        full.recall_at_10 += row.full.recall_at_10;
        full.mrr_at_10 += row.full.mrr_at_10;
        recent.recall_at_10 += row.recent.recall_at_10;
        recent.mrr_at_10 += row.recent.mrr_at_10;
    }
    full.recall_at_10 /= n as f64;
    full.mrr_at_10 /= n as f64;
    recent.recall_at_10 /= n as f64;
    recent.mrr_at_10 /= n as f64;
    Aggregate {
        cases: n,
        conversations: conversations.len(),
        max_history_messages,
        more_than_four_messages,
        full_query_truncated,
        recent_query_truncated,
        gold_labels,
        multiple_gold_cases,
        full_history_concat: full,
        recent_last_four_concat: recent,
        full_minus_recent: Score {
            recall_at_10: full.recall_at_10 - recent.recall_at_10,
            mrr_at_10: full.mrr_at_10 - recent.mrr_at_10,
        },
    }
}

#[derive(Serialize)]
struct EncoderReport<'a> {
    family: &'a str,
    space_id: &'a str,
    dimension: usize,
    query_token_limit: usize,
    index_docs_by_kb: BTreeMap<&'a str, usize>,
    distinct_new_queries_embedded: usize,
    overall: Aggregate,
    slices: BTreeMap<&'a str, Aggregate>,
}

#[derive(Serialize)]
struct Report<'a> {
    source: &'a str,
    text_sha256: String,
    index_cache_sha256: String,
    onnx_threads: usize,
    method: &'static str,
    candidate_scope: &'static str,
    term_coverage: &'static str,
    models: Vec<EncoderReport<'a>>,
}

fn evaluate<'a>(
    fixture: &'a Fixture,
    space: &'a Space,
    model: &'a models::Model,
    root: &Path,
    threads: usize,
) -> Result<EncoderReport<'a>> {
    let by_fixture_doc = fixture
        .docs
        .iter()
        .map(|doc| (doc.id.as_str(), doc))
        .collect::<BTreeMap<_, _>>();
    if by_fixture_doc.len() != fixture.docs.len() || by_fixture_doc.len() != space.documents.len() {
        return Err(fail(
            "cached index and fixture must contain the exact same unique document IDs",
        ));
    }
    let mut indexes = BTreeMap::<&str, Vec<(&str, Vec<f32>)>>::new();
    for doc in &space.documents {
        let text = by_fixture_doc
            .get(doc.id.as_str())
            .ok_or_else(|| fail("cached index has unknown document ID"))?;
        if text.kb != doc.kb || text.source != doc.source {
            return Err(fail(
                "cached document index ID or provenance differs from text fixture",
            ));
        }
        indexes
            .entry(&doc.kb)
            .or_default()
            .push((&doc.id, unit(&doc.vector)));
    }
    let cases = fixture
        .cases
        .iter()
        .filter(|case| case.split == "test")
        .map(|case| (case.id.as_str(), case))
        .collect::<BTreeMap<_, _>>();
    let n_text = fixture
        .cases
        .iter()
        .filter(|case| case.split == "test")
        .count();
    let cached = space
        .cases
        .iter()
        .filter(|case| case.split == Split::Test)
        .map(|case| (case.id.as_str(), case))
        .collect::<BTreeMap<_, _>>();
    if cases.is_empty() || cases.len() != n_text || cached.len() != cases.len() {
        return Err(fail("cached and text test case sets differ or are empty"));
    }
    for (&id, text) in &cases {
        let cache = cached
            .get(id)
            .ok_or_else(|| fail("unknown cached case ID"))?;
        if text.kb != cache.kb
            || text.topic != cache.topic
            || text.conversation != cache.conversation
            || text.source != cache.source
            || text.gold.iter().collect::<BTreeSet<_>>()
                != cache.positive_ids.iter().collect::<BTreeSet<_>>()
            || text.history.len() != cache.turns.len()
            || text.history.iter().zip(&cache.turns).any(|(t, c)| {
                let role = match c.role {
                    hintweave::Role::User => "user",
                    hintweave::Role::Assistant => "assistant",
                };
                t.order != c.order || t.corrects != c.corrects || t.role != role
            })
        {
            return Err(fail(format!(
                "fixed test case metadata or qrels differ for {id}"
            )));
        }
    }
    let mut strings: Vec<_> = cases
        .values()
        .filter(|case| case.history.len() > 4)
        .map(|case| concat(&case.history, &case.query))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    strings.sort_by(|a, b| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));
    let dimension = space.dimension;
    let mut encoder = models::Encoder::load(model, root, threads)?;
    let mut vectors = BTreeMap::<&str, Vec<f32>>::new();
    for batch in strings.chunks(16) {
        let texts = batch.iter().map(String::as_str).collect::<Vec<_>>();
        for (&raw, vector) in texts.iter().zip(encoder.batch(&texts, false)?) {
            if vector.len() != dimension {
                return Err(fail("encoder dimension differs from fixed index"));
            }
            vectors.insert(raw, vector);
        }
    }
    let mut rows = Vec::with_capacity(cases.len());
    for (&id, &text) in &cases {
        let cache = cached[id];
        let index = &indexes[cache.kb.as_str()];
        let cached_recent = if text.history.is_empty() {
            &cache.query
        } else {
            cache
                .recent_concat
                .as_ref()
                .ok_or_else(|| fail("missing fixed last-four query embedding"))?
        };
        let recent_text = super::recent(&text.history, &text.query);
        let recent_truncated = encoder.query_was_truncated(&recent_text)?;
        let recent_score = score(cached_recent, index, &text.gold);
        let (full_score, full_truncated) = if text.history.len() <= 4 {
            (recent_score, recent_truncated)
        } else {
            let raw = concat(&text.history, &text.query);
            (
                score(&vectors[raw.as_str()], index, &text.gold),
                encoder.query_was_truncated(&raw)?,
            )
        };
        rows.push(Row {
            case: text,
            full: full_score,
            recent: recent_score,
            full_truncated,
            recent_truncated,
        });
    }
    let slices = rows
        .iter()
        .map(|row| row.case.slice.as_str())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .map(|slice| {
            (
                slice,
                aggregate(rows.iter().filter(|row| row.case.slice == slice)),
            )
        })
        .collect();
    Ok(EncoderReport {
        family: &space.family,
        space_id: &space.id,
        dimension,
        query_token_limit: model.maximum,
        index_docs_by_kb: indexes.iter().map(|(&kb, docs)| (kb, docs.len())).collect(),
        distinct_new_queries_embedded: strings.len(),
        overall: aggregate(rows.iter()),
        slices,
    })
}

pub fn run(args: &[String]) -> Result<()> {
    if !(3..=5).contains(&args.len()) {
        return Err(fail(
            "usage: hintweave-encode full-history MODEL_ROOT TEXT_FIXTURE FIXED_CACHE [FAMILIES=bge] [THREADS=2]",
        ));
    }
    let root = Path::new(&args[0]);
    let text = Path::new(&args[1]);
    let index = Path::new(&args[2]);
    let families = args.get(3).map_or("bge", String::as_str);
    let threads = args.get(4).map_or(Ok(2), |value| value.parse::<usize>())?;
    if !(1..=32).contains(&threads) {
        return Err(fail("THREADS must be 1..32"));
    }
    let fixture: Fixture = serde_json::from_reader(BufReader::new(File::open(text)?))?;
    let cache: Corpus = serde_json::from_reader(BufReader::new(File::open(index)?))?;
    cache.validate()?;
    initialize_ort()?;
    let mut reports = Vec::new();
    let mut seen = BTreeSet::new();
    for family in families.split(',') {
        if !seen.insert(family) {
            return Err(fail("duplicate encoder family"));
        }
        let model = models::MODELS
            .iter()
            .find(|model| model.family == family)
            .ok_or_else(|| fail(format!("unknown encoder family {family}")))?;
        let space = cache
            .spaces
            .iter()
            .find(|space| space.family == family && space.id == model.identity)
            .ok_or_else(|| {
                fail(format!(
                    "fixed index missing exact encoder identity {}",
                    model.identity
                ))
            })?;
        reports.push(evaluate(&fixture, space, model, root, threads)?);
    }
    let report = Report {
        source: &cache.source,
        text_sha256: sha(text)?,
        index_cache_sha256: sha(index)?,
        onnx_threads: threads,
        method: "All available chronological raw history messages followed by final query, newline separated, with fixed original query prefix and left truncation. When history has at most 4 messages the cached recent vector is used verbatim.",
        candidate_scope: "Exact cosine top-10 against identical fixed KB candidate vectors, stable document-ID ties, macro-averaged by labeled case.",
        term_coverage: "No case or known positive was omitted. Full-history means all available in the fixed text fixture before tokenizer truncation, not content outside the released histories.",
        models: reports,
    };
    serde_json::to_writer_pretty(io::stdout().lock(), &report)?;
    println!();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_history_uses_every_raw_message_and_keeps_final_query_last() {
        let turns = (0..5)
            .map(|order| Turn {
                text: format!("turn {order}"),
                role: "user".into(),
                order,
                corrects: None,
            })
            .collect::<Vec<_>>();
        assert_eq!(
            concat(&turns, "current"),
            "turn 0\nturn 1\nturn 2\nturn 3\nturn 4\ncurrent"
        );
        assert_eq!(
            super::super::recent(&turns, "current"),
            "turn 1\nturn 2\nturn 3\nturn 4\ncurrent"
        );
        assert_eq!(concat(&[], "current"), "current");
    }

    #[test]
    fn ranking_breaks_ties_stably_and_counts_every_known_positive() {
        let index: Vec<_> = [
            ("z", vec![1.0, 0.0]),
            ("a", vec![1.0, 0.0]),
            ("n", vec![0.0, 1.0]),
        ]
        .into();
        let measured = score(&[1.0, 0.0], &index, &["z".into(), "n".into()]);
        assert_eq!(measured.recall_at_10, 1.0);
        assert_eq!(measured.mrr_at_10, 0.5);
    }
}
