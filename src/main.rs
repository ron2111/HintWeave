mod lexical;

use hintweave::eval::{self, BenchmarkConfig, Corpus, ExperimentConfig, FitReport, Split};
use hintweave::{enrich, fixture, Checkpoint, Decay, Request};
use serde::{de::DeserializeOwned, Serialize};
use std::{
    env,
    error::Error,
    fs::File,
    io::{self, BufReader, Read, Write},
    process::ExitCode,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const HELP: &str = "HintWeave — conversational dense query adapter

Usage:
  hintweave enrich REQUEST.json [CHECKPOINT.json]
  hintweave train CACHE.json TRAIN_FAMILY_A TRAIN_FAMILY_B HELD_OUT_FAMILY
  hintweave eval CACHE.json FIT.json [train|dev|test]
  hintweave bench CACHE.json FIT.json [ITERATIONS] [INDEX_DOCS] [FAMILY]
  hintweave bm25 TEXT.json [train|dev|test]
  hintweave checkpoint FIT.json
  hintweave fixture
  hintweave join-cache CACHE_A.json CACHE_B.json

All commands write JSON to stdout. Use - for a file argument to read stdin.
enrich accepts a compact checkpoint or a full fit; default is the power-law heuristic.
eval defaults to test. Training writes a full fit including the selected checkpoint.";

fn reader(path: &str) -> Result<Box<dyn Read>> {
    if path == "-" {
        Ok(Box::new(io::stdin().lock()))
    } else {
        Ok(Box::new(BufReader::new(
            File::open(path).map_err(|e| format!("{path}: {e}"))?,
        )))
    }
}
fn read_json<T: DeserializeOwned>(path: &str) -> Result<T> {
    // serde_json is significantly faster on slices for large trusted local vector caches.
    let mut bytes = Vec::new();
    reader(path)?.read_to_end(&mut bytes)?;
    serde_json::from_slice(&bytes).map_err(|e| format!("{path}: {e}").into())
}
fn limited(path: &str, max: u64) -> Result<String> {
    let mut text = String::new();
    reader(path)?.take(max + 1).read_to_string(&mut text)?;
    if text.len() as u64 > max {
        return Err(format!("{path} exceeds {max} bytes").into());
    }
    Ok(text)
}
fn output<T: Serialize>(value: &T) -> Result<()> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    serde_json::to_writer(&mut out, value)?;
    out.write_all(b"\n")?;
    out.flush()?;
    Ok(())
}
fn split(name: Option<&String>) -> Result<Split> {
    match name.map(String::as_str).unwrap_or("test") {
        "train" => Ok(Split::Train),
        "dev" => Ok(Split::Dev),
        "test" => Ok(Split::Test),
        value => Err(format!("unknown split {value}; use train, dev or test").into()),
    }
}
fn fit(path: &str) -> Result<FitReport> {
    Ok(FitReport::from_json(&limited(path, 16 << 20)?)?)
}
fn compatible_merge(mut left: Corpus, right: Corpus) -> Result<Corpus> {
    left.validate()?;
    right.validate()?;
    if left.spaces.len() != right.spaces.len() {
        return Err("corpus space counts differ".into());
    }
    left.source = format!("{} + {}", left.source, right.source);
    for space in right.spaces {
        let target = left
            .spaces
            .iter_mut()
            .find(|s| {
                s.id == space.id && s.family == space.family && s.dimension == space.dimension
            })
            .ok_or("cannot join caches from different encoder configurations")?;
        target.documents.extend(space.documents);
        target.cases.extend(space.cases);
    }
    left.validate()?;
    Ok(left)
}
fn run(args: &[String]) -> Result<()> {
    let Some((command, a)) = args.split_first() else {
        return Err(HELP.into());
    };
    match (command.as_str(), a.len()) {
        ("--help" | "-h" | "help", 0) => {
            println!("{HELP}");
            Ok(())
        }
        ("fixture", 0) => output(&fixture::generate()),
        ("enrich", 1..=2) => {
            let request: Request = serde_json::from_str(&limited(&a[0], 32 << 20)?)?;
            let model = if let Some(path) = a.get(1) {
                let text = limited(path, 16 << 20)?;
                let v: serde_json::Value = serde_json::from_str(&text)?;
                if v.get("checkpoint").is_some() {
                    FitReport::from_json(&text)?.checkpoint
                } else {
                    Checkpoint::from_json(&text)?
                }
            } else {
                Checkpoint::heuristic(Decay::PowerLaw)
            };
            output(&enrich(&request, &model)?)
        }
        ("train", 4) => {
            let corpus = read_json(&a[0])?;
            let config = ExperimentConfig::new(vec![a[1].clone(), a[2].clone()], a[3].clone());
            output(&eval::train_corpus(&corpus, &config)?)
        }
        ("eval", 2..=3) => output(&eval::evaluate(
            &read_json(&a[0])?,
            &fit(&a[1])?,
            split(a.get(2))?,
        )?),
        ("bench", 2..=5) => {
            let mut config = BenchmarkConfig::default();
            if let Some(n) = a.get(2) {
                config.iterations = n.parse()?;
            }
            if let Some(n) = a.get(3) {
                config.index_docs = n.parse()?;
            }
            config.family = a.get(4).cloned();
            output(&eval::benchmark(&read_json(&a[0])?, &fit(&a[1])?, config)?)
        }
        ("bm25", 1..=2) => output(&lexical::evaluate(read_json(&a[0])?, split(a.get(1))?)?),
        ("checkpoint", 1) => output(&fit(&a[0])?.checkpoint),
        ("join-cache", 2) => output(&compatible_merge(read_json(&a[0])?, read_json(&a[1])?)?),
        _ => Err(format!("invalid command or arguments\n\n{HELP}").into()),
    }
}
fn main() -> ExitCode {
    match run(&env::args().skip(1).collect::<Vec<_>>()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("hintweave: {e}");
            ExitCode::FAILURE
        }
    }
}
