//! Contextual query mode: one encoder pass over the history and the question, pooled over the
//! question's tokens by `hintweave::contextual`.
use super::{Result, fail, initialize_ort, models};
use hintweave::contextual::{Input, Pooled};
use ort::{session::Session, value::Tensor};
use serde::{Deserialize, Serialize};
use std::{
    fs::File,
    io::{self, BufReader, Write},
    path::Path,
};
use tokenizers::Tokenizer;

#[derive(Deserialize)]
struct Request {
    #[serde(default)]
    history: Vec<String>,
    question: String,
}

#[derive(Serialize)]
struct Response {
    #[serde(flatten)]
    pooled: Pooled,
    truncated: bool,
}

pub struct Encoder {
    prefix: &'static str,
    maximum: usize,
    tokenizer: Tokenizer,
    session: Session,
}

impl Encoder {
    /// Loads `model.onnx` and `tokenizer.json` from `folder`. Unlike the cache modes it checks no
    /// pinned checksum, so any export of the family works, such as the fp32 MiniLM of the
    /// experiments or a trained query encoder exported by
    /// `experiments/query-encoder/export_onnx.py` (same `last_hidden_state` interface, trained
    /// against the frozen base index; see its `trained-manifest.json`). A trained folder still
    /// reports the base family's prefix and window here, so record its vectors under a distinct
    /// embedding-space identity at the caller, as docs/encoders.md describes.
    pub fn load(family: &str, folder: &Path, threads: usize) -> Result<Self> {
        // The mean-pooled families the method was verified on in docs/contextual-pooling.md.
        let model = models::MODELS
            .iter()
            .find(|model| model.family == family && matches!(family, "minilm" | "e5"))
            .ok_or_else(|| {
                fail(format!(
                    "contextual pooling supports minilm and e5, not {family}"
                ))
            })?;
        let mut tokenizer = Tokenizer::from_file(folder.join("tokenizer.json"))?;
        // Some exports ship with both switched on; the Qdrant MiniLM export cuts and pads at 128.
        tokenizer.with_truncation(None)?;
        tokenizer.with_padding(None);
        let mut builder = Session::builder()?
            .with_intra_threads(threads)
            .map_err(|e| fail(e.to_string()))?;
        Ok(Self {
            prefix: model.query_prefix,
            maximum: model.maximum,
            tokenizer,
            session: builder.commit_from_file(folder.join("model.onnx"))?,
        })
    }

    /// The pooled query and whether the token window cut the oldest text.
    pub fn encode<S: AsRef<str>>(
        &mut self,
        history: &[S],
        question: &str,
    ) -> Result<(Pooled, bool)> {
        let input = Input::new(history, question)?;
        let (ids, last, truncated) =
            tokens(&self.tokenizer, self.prefix, self.maximum, input.text())?;
        let n = ids.len();
        let mut feed = Vec::new();
        for outlet in self.session.inputs() {
            let values: Vec<i64> = match outlet.name() {
                "input_ids" => ids.iter().map(|&id| i64::from(id)).collect(),
                "attention_mask" => vec![1; n],
                "token_type_ids" => vec![0; n],
                other => return Err(fail(format!("unsupported input tensor {other}"))),
            };
            let tensor = Tensor::from_array(([1, n], values))?;
            feed.push((outlet.name().to_string(), tensor.upcast()));
        }
        let outputs = self.session.run(feed)?;
        let (shape, states) = outputs
            .get("last_hidden_state")
            .ok_or_else(|| fail("ONNX export has no last_hidden_state"))?
            .try_extract_tensor::<f32>()?;
        if shape.len() != 3 || shape[0] != 1 || shape[1] != n as i64 {
            return Err(fail(format!("unexpected encoder output shape {shape:?}")));
        }
        Ok((input.pool(&last, states, shape[2] as usize)?, truncated))
    }
}

/// Query tokenization of `Encoder.tokens()` in experiments/contextual-pooling/encoders.py: the ids
/// of `prefix` and `text` within `maximum` tokens, each token's last byte in `text` (`None` for
/// special and prefix tokens), and whether the window cut the text.
fn tokens(
    tokenizer: &Tokenizer,
    prefix: &str,
    maximum: usize,
    text: &str,
) -> Result<(Vec<u32>, Vec<Option<usize>>, bool)> {
    // encode() reports byte offsets, the unit hintweave::contextual expects; Python reports chars.
    let encoding = tokenizer.encode(format!("{prefix}{text}"), true)?;
    let last: Vec<_> = encoding
        .get_offsets()
        .iter()
        .zip(encoding.get_special_tokens_mask())
        .map(|(&(_, end), &special)| {
            (special == 0 && end > prefix.len()).then(|| end - 1 - prefix.len())
        })
        .collect();
    let (keep, cut) = window(&last, maximum).ok_or_else(|| fail("tokenizer returned no tokens"))?;
    let ids = encoding.get_ids();
    Ok((
        keep.iter().map(|&i| ids[i]).collect(),
        keep.iter().map(|&i| last[i]).collect(),
        cut,
    ))
}

/// Token indices the query window keeps: the leading special and prefix tokens, the newest text
/// tokens that fit, and the final special token. `None` for an empty encoding.
fn window(last: &[Option<usize>], maximum: usize) -> Option<(Vec<usize>, bool)> {
    let end = last.len().checked_sub(1)?;
    let lead = last.iter().position(Option::is_some).unwrap_or(end);
    let room = maximum.saturating_sub(lead + 1);
    let cut = end - lead > room;
    let start = if cut { end - room } else { lead };
    Some(((0..lead).chain(start..end).chain([end]).collect(), cut))
}

pub fn run(args: &[String]) -> Result<()> {
    if !(3..=4).contains(&args.len()) {
        return Err(fail(
            "usage: hintweave-encode contextual FAMILY MODEL_DIR REQUESTS [THREADS=2]\n\
             FAMILY is minilm or e5; MODEL_DIR holds model.onnx and tokenizer.json.\n\
             REQUESTS is a JSON array of {\"history\": [oldest text, ...], \"question\": text}.\n\
             Writes a JSON array with one {vector, trace, truncated} per request to stdout.\n\
             Environment: ORT_DYLIB_PATH=/absolute/path/libonnxruntime.so.1.24.4",
        ));
    }
    let threads = args.get(3).map_or(Ok(2), |value| value.parse::<usize>())?;
    if !(1..=32).contains(&threads) {
        return Err(fail("THREADS must be 1..32"));
    }
    let requests: Vec<Request> = serde_json::from_reader(BufReader::new(File::open(&args[2])?))?;
    initialize_ort()?;
    let mut encoder = Encoder::load(&args[0], Path::new(&args[1]), threads)?;
    let mut responses = Vec::with_capacity(requests.len());
    for (index, request) in requests.iter().enumerate() {
        let (pooled, truncated) = encoder
            .encode(&request.history, &request.question)
            .map_err(|e| fail(format!("request {index}: {e}")))?;
        responses.push(Response { pooled, truncated });
    }
    let mut out = io::stdout().lock();
    serde_json::to_writer(&mut out, &responses)?;
    writeln!(out)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_keeps_the_lead_the_newest_text_and_the_final_token() {
        // Shaped like e5: <s>, two prefix tokens, four text tokens, </s>.
        let last = [None, None, None, Some(0), Some(2), Some(4), Some(6), None];
        assert_eq!(window(&last, 8), Some(((0..8).collect(), false)));
        assert_eq!(window(&last, 6), Some((vec![0, 1, 2, 5, 6, 7], true)));
        assert_eq!(window(&[None, None], 4), Some((vec![0, 1], false)));
        assert_eq!(window(&[], 4), None);
    }

    #[derive(Deserialize)]
    struct Fixture {
        conversations: Vec<Request>,
        minilm: Vec<Expected>,
        e5: Vec<Expected>,
    }

    #[derive(Deserialize)]
    struct Expected {
        ids: Vec<u32>,
        truncated: bool,
        trace: hintweave::contextual::Trace,
        vector: Vec<f32>,
    }

    #[test]
    #[ignore = "needs ORT_DYLIB_PATH, HINTWEAVE_MINILM_DIR and HINTWEAVE_E5_DIR"]
    fn matches_the_python_reference() {
        let fixture: Fixture =
            serde_json::from_str(include_str!("../tests/contextual-parity.json")).unwrap();
        initialize_ort().unwrap();
        for (family, expected, variable) in [
            ("minilm", &fixture.minilm, "HINTWEAVE_MINILM_DIR"),
            ("e5", &fixture.e5, "HINTWEAVE_E5_DIR"),
        ] {
            let folder = std::env::var_os(variable)
                .unwrap_or_else(|| panic!("set {variable} to the {family} model folder"));
            let mut encoder = Encoder::load(family, Path::new(&folder), 1).unwrap();
            assert_eq!(expected.len(), fixture.conversations.len());
            let mut worst = 0.0_f64;
            for (request, expected) in fixture.conversations.iter().zip(expected) {
                let input = Input::new(&request.history, &request.question).unwrap();
                let text = input.text();
                let (ids, _, _) =
                    tokens(&encoder.tokenizer, encoder.prefix, encoder.maximum, text).unwrap();
                assert_eq!(ids, expected.ids, "{family}");
                let (pooled, truncated) =
                    encoder.encode(&request.history, &request.question).unwrap();
                assert_eq!(truncated, expected.truncated, "{family}");
                assert_eq!(pooled.trace, expected.trace, "{family}");
                let cosine = hintweave::cosine(&pooled.vector, &expected.vector).unwrap();
                worst = worst.max(1.0 - cosine);
            }
            eprintln!(
                "{family}: largest cosine gap {worst:.2e} over {} conversations",
                expected.len()
            );
            assert!(worst <= 1e-5, "{family}: cosine gap {worst}");
        }
    }

    #[derive(Deserialize)]
    struct TrainedFixture {
        conversations: Vec<Request>,
        trained: Vec<Expected>,
    }

    /// The trained MiniLM export must reproduce the PyTorch checkpoint's vectors. Generate the
    /// fixture and the folder together:
    /// `export_onnx.py MODEL_DIR BASE_ONNX_DIR OUT_DIR --parity-fixture OUT_JSON`, then run with
    /// `HINTWEAVE_TRAINED_MINILM_DIR=OUT_DIR HINTWEAVE_TRAINED_PARITY_JSON=OUT_JSON`.
    /// The bound is wider than the base parity test because it compares two implementations
    /// (PyTorch against the exported ONNX graph), not two ONNX runs.
    #[test]
    #[ignore = "needs ORT_DYLIB_PATH, HINTWEAVE_TRAINED_MINILM_DIR and HINTWEAVE_TRAINED_PARITY_JSON"]
    fn matches_trained_python_reference() {
        let folder = std::env::var_os("HINTWEAVE_TRAINED_MINILM_DIR")
            .expect("set HINTWEAVE_TRAINED_MINILM_DIR to the exported trained folder");
        let fixture_path = std::env::var_os("HINTWEAVE_TRAINED_PARITY_JSON").expect(
            "set HINTWEAVE_TRAINED_PARITY_JSON to the export_onnx.py --parity-fixture output",
        );
        let fixture: TrainedFixture =
            serde_json::from_reader(File::open(fixture_path).unwrap()).unwrap();
        initialize_ort().unwrap();
        let mut encoder = Encoder::load("minilm", Path::new(&folder), 1).unwrap();
        assert_eq!(fixture.trained.len(), fixture.conversations.len());
        let mut worst = 0.0_f64;
        for (request, expected) in fixture.conversations.iter().zip(&fixture.trained) {
            let input = Input::new(&request.history, &request.question).unwrap();
            let (ids, _, _) = tokens(
                &encoder.tokenizer,
                encoder.prefix,
                encoder.maximum,
                input.text(),
            )
            .unwrap();
            assert_eq!(ids, expected.ids, "trained");
            let (pooled, truncated) = encoder.encode(&request.history, &request.question).unwrap();
            assert_eq!(truncated, expected.truncated, "trained");
            assert_eq!(pooled.trace, expected.trace, "trained");
            let cosine = hintweave::cosine(&pooled.vector, &expected.vector).unwrap();
            worst = worst.max(1.0 - cosine);
        }
        eprintln!(
            "trained minilm: largest cosine gap {worst:.2e} over {} conversations",
            fixture.trained.len()
        );
        assert!(worst <= 1e-4, "trained minilm: cosine gap {worst}");
    }
}
