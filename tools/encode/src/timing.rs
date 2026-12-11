//! End-to-end CPU time of one query, from conversation text to the final order: the trained
//! encoder's contextual pass, an exact cosine scan of the frozen index, and the optional reranker
//! over the scan's top candidates.
use super::{Result, fail, initialize_ort};
use crate::{contextual, pipeline::nearest_rank, rerank};
use hintweave::contextual::SEPARATOR;
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, HashMap},
    fs::File,
    hint::black_box,
    io::{BufRead, BufReader, Read},
    path::Path,
    time::Instant,
};

/// Re-sort depths. Depth 0 is the encoder and the scan alone, returning the top 10.
const DEPTHS: [usize; 5] = [0, 5, 10, 20, 50];
/// Calls left out per depth, as rerank.py latency leaves out its first 3.
const WARMUP: usize = 3;

#[derive(Deserialize)]
struct Case {
    full_concat: String,
}

#[derive(Deserialize)]
struct Document {
    text: String,
}

#[derive(Serialize)]
struct Timing {
    p50_ms: f64,
    p95_ms: f64,
    encode_p50_ms: f64,
    search_p50_ms: f64,
    rerank_p50_ms: f64,
}

#[derive(Serialize)]
struct Report {
    encoder: String,
    reranker: String,
    index_rows: usize,
    threads: usize,
    conversations: usize,
    warmup_calls: usize,
    depths: BTreeMap<usize, Timing>,
}

pub fn run(args: &[String]) -> Result<()> {
    if !(3..=5).contains(&args.len()) {
        return Err(fail(
            "usage: hintweave-encode time ENCODER_DIR RERANKER_DIR EVAL_DIR [THREADS=1] [CONVERSATIONS=50]\n\
             ENCODER_DIR is a MiniLM query encoder export (export_onnx.py); RERANKER_DIR a cross-encoder export\n\
             (export_reranker_onnx.py, or its quantize.py graph with the tokenizer beside it).\n\
             EVAL_DIR holds cases.jsonl, documents.jsonl and passages.npy, as rerank.py score reads them.\n\
             Prints one JSON line of p50/p95 milliseconds per query at re-sort depths 0 (none), 5, 10, 20 and 50.\n\
             Environment: ORT_DYLIB_PATH=/absolute/path/libonnxruntime.so.1.24.4",
        ));
    }
    let threads = args.get(3).map_or(Ok(1), |value| value.parse::<usize>())?;
    let conversations = args.get(4).map_or(Ok(50), |value| value.parse::<usize>())?;
    if !(1..=32).contains(&threads) || conversations == 0 {
        return Err(fail("expected 1..32 threads and at least one conversation"));
    }
    let folder = Path::new(&args[2]);
    let (mut index, dimension) = read_npy(&folder.join("passages.npy"))?;
    // Unit rows turn the scan's dot products into cosines.
    for row in index.chunks_exact_mut(dimension) {
        let norm = row.iter().map(|v| v * v).sum::<f32>().sqrt();
        row.iter_mut().for_each(|v| *v /= norm);
    }
    let cases = BufReader::new(File::open(folder.join("cases.jsonl"))?)
        .lines()
        .map(|line| Ok(serde_json::from_str::<Case>(&line?)?.full_concat))
        .collect::<Result<Vec<_>>>()?;
    if cases.len() < conversations {
        return Err(fail("fewer cases than CONVERSATIONS"));
    }
    // Evenly spaced turns, so the sample spans short and long conversations alike.
    let sample = (0..conversations)
        .map(|i| turns(&cases[i * cases.len() / conversations]))
        .collect::<Vec<_>>();
    initialize_ort()?;
    let mut encoder = contextual::Encoder::load("minilm", Path::new(&args[0]), threads)?;
    let mut reranker = rerank::Reranker::load(Path::new(&args[1]), threads)?;
    // Hold only the passages the sample reaches: all of the widened index's text would add a
    // quarter of a gigabyte to a run that already holds 564 MB of vectors.
    let mut texts = HashMap::new();
    for (history, question) in &sample {
        let (pooled, _) = encoder.encode(history, question)?;
        for row in search(&index, &pooled.vector, DEPTHS[DEPTHS.len() - 1]) {
            texts.insert(row, String::new());
        }
    }
    let mut rows = 0;
    for line in BufReader::new(File::open(folder.join("documents.jsonl"))?).lines() {
        let line = line?;
        if let Some(text) = texts.get_mut(&rows) {
            *text = serde_json::from_str::<Document>(&line)?.text;
        }
        rows += 1;
    }
    if rows * dimension != index.len() {
        return Err(fail("documents.jsonl and passages.npy differ in rows"));
    }
    let mut depths = BTreeMap::new();
    for depth in DEPTHS {
        let mut runs = Vec::with_capacity(conversations);
        for (call, (history, question)) in sample
            .iter()
            .cycle()
            .take(WARMUP)
            .chain(&sample)
            .enumerate()
        {
            let start = Instant::now();
            let (pooled, _) = encoder.encode(history, question)?;
            let encoded = start.elapsed();
            let top = search(&index, &pooled.vector, if depth == 0 { 10 } else { depth });
            let searched = start.elapsed();
            if depth > 0 {
                let passages = top
                    .iter()
                    .map(|row| {
                        texts
                            .get(row)
                            .ok_or_else(|| fail("the timed scan left the sample"))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let scores = reranker.score(history, question, &passages)?;
                black_box(rerank::order(&scores));
            }
            black_box(top);
            let total = start.elapsed();
            if call >= WARMUP {
                runs.push([total, encoded, searched - encoded, total - searched]);
            }
        }
        let sorted = |stage: usize| {
            let mut values = runs
                .iter()
                .map(|run| run[stage].as_secs_f64() * 1000.0)
                .collect::<Vec<_>>();
            values.sort_by(f64::total_cmp);
            values
        };
        let total = sorted(0);
        depths.insert(
            depth,
            Timing {
                p50_ms: nearest_rank(&total, 0.5),
                p95_ms: nearest_rank(&total, 0.95),
                encode_p50_ms: nearest_rank(&sorted(1), 0.5),
                search_p50_ms: nearest_rank(&sorted(2), 0.5),
                rerank_p50_ms: nearest_rank(&sorted(3), 0.5),
            },
        );
    }
    let name = |path: &str| {
        Path::new(path)
            .file_name()
            .map_or_else(String::new, |name| name.to_string_lossy().into_owned())
    };
    let report = Report {
        encoder: name(&args[0]),
        reranker: name(&args[1]),
        index_rows: rows,
        threads,
        conversations,
        warmup_calls: WARMUP,
        depths,
    };
    println!("{}", serde_json::to_string(&report)?);
    Ok(())
}

/// The history and the question of a full-history string, the text rerank.py and train.py read.
fn turns(full_concat: &str) -> (Vec<&str>, &str) {
    let mut turns = full_concat.split(SEPARATOR).collect::<Vec<_>>();
    let question = turns.pop().unwrap_or_default();
    (turns, question)
}

/// A float32, C-order, two-dimensional .npy file (format version 1) as rows of `dimension`.
fn read_npy(path: &Path) -> Result<(Vec<f32>, usize)> {
    let mut file = BufReader::new(File::open(path)?);
    let mut lead = [0_u8; 10];
    file.read_exact(&mut lead)?;
    if &lead[..6] != b"\x93NUMPY" || lead[6] != 1 {
        return Err(fail(format!(
            "{} is not a version 1 .npy file",
            path.display()
        )));
    }
    let mut header = vec![0_u8; usize::from(u16::from_le_bytes([lead[8], lead[9]]))];
    file.read_exact(&mut header)?;
    let header = String::from_utf8(header)?;
    let shape = header
        .split("'shape': (")
        .nth(1)
        .and_then(|rest| rest.split(')').next())
        .ok_or_else(|| fail("the .npy header has no shape"))?
        .split(',')
        .filter(|size| !size.trim().is_empty())
        .map(|size| size.trim().parse::<usize>())
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let [rows, dimension] = shape[..] else {
        return Err(fail("expected a two-dimensional .npy array"));
    };
    if !header.contains("'descr': '<f4'") || !header.contains("'fortran_order': False") {
        return Err(fail("expected little-endian float32 rows in C order"));
    }
    let mut values = Vec::with_capacity(rows * dimension);
    let mut row = vec![0_u8; dimension * 4];
    for _ in 0..rows {
        file.read_exact(&mut row)?;
        values.extend(
            row.chunks_exact(4)
                .map(|bytes| f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])),
        );
    }
    Ok((values, dimension))
}

/// Rows with the `depth` highest scores, best first, lower rows first on ties as the Python
/// evaluation breaks them.
fn search(index: &[f32], query: &[f32], depth: usize) -> Vec<usize> {
    let mut scored = index
        .chunks_exact(query.len())
        .map(|row| dot(row, query))
        .enumerate()
        .collect::<Vec<_>>();
    let best = |a: &(usize, f32), b: &(usize, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
    if depth < scored.len() {
        scored.select_nth_unstable_by(depth, best);
        scored.truncate(depth);
    }
    scored.sort_unstable_by(best);
    scored.into_iter().map(|(row, _)| row).collect()
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    // Eight running sums let the compiler use vector lanes; one sum would be a serial chain.
    let mut sums = [0.0_f32; 8];
    let (left, right) = (a.chunks_exact(8), b.chunks_exact(8));
    let tail = left
        .remainder()
        .iter()
        .zip(right.remainder())
        .map(|(x, y)| x * y)
        .sum::<f32>();
    for (x, y) in left.zip(right) {
        for ((sum, x), y) in sums.iter_mut().zip(x).zip(y) {
            *sum += x * y;
        }
    }
    sums.iter().sum::<f32>() + tail
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn search_ranks_by_score_and_breaks_ties_by_row() {
        let index = [0.0, 1.0, 1.0, 0.0, 0.6, 0.8, 1.0, 0.0];
        assert_eq!(search(&index, &[1.0, 0.0], 3), [1, 3, 2]);
        assert_eq!(search(&index, &[0.0, 1.0], 9), [0, 2, 1, 3]);
        let long = (0..19).map(|i| i as f32).collect::<Vec<_>>();
        assert_eq!(
            dot(&long, &long),
            (0..19).map(|i| (i * i) as f32).sum::<f32>()
        );
    }
}
