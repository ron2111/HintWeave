//! Optional second stage: the cross-encoder of experiments/reranker/rerank.py re-sorts the first
//! stage's candidates, reading the conversation and each passage together.
use super::{Result, fail, initialize_ort};
use hintweave::contextual::{Input, SEPARATOR};
use ort::{session::Session, value::Tensor};
use serde::{Deserialize, Serialize};
use std::{
    fs::File,
    io::{self, BufReader, Write},
    path::Path,
};
use tokenizers::Tokenizer;

/// Token budgets of `Pairs` in rerank.py: the conversation, then the whole pair.
const QUERY_LEN: usize = 128;
const MAX_LEN: usize = 320;

#[derive(Deserialize)]
struct Request {
    #[serde(default)]
    history: Vec<String>,
    question: String,
    passages: Vec<String>,
}

#[derive(Serialize)]
struct Response {
    scores: Vec<f32>,
    order: Vec<usize>,
}

pub struct Reranker {
    tokenizer: Tokenizer,
    session: Session,
    cls: i64,
    sep: i64,
    pad: i64,
}

impl Reranker {
    /// Loads `model.onnx` (`logits` out) and `tokenizer.json` from `folder`, such as an
    /// experiments/quantize/export_reranker_onnx.py export or its quantize.py int8 graph.
    pub fn load(folder: &Path, threads: usize) -> Result<Self> {
        let mut tokenizer = Tokenizer::from_file(folder.join("tokenizer.json"))?;
        // rerank.py cuts each side to its own budget, so the file's settings must not apply.
        tokenizer.with_truncation(None)?;
        tokenizer.with_padding(None);
        let id = |token: &str| {
            tokenizer
                .token_to_id(token)
                .map(i64::from)
                .ok_or_else(|| fail(format!("tokenizer has no {token}")))
        };
        let (cls, sep, pad) = (id("[CLS]")?, id("[SEP]")?, id("[PAD]")?);
        // Each call has its own [candidates, width] shape, and ONNX Runtime would keep a memory
        // pattern per shape.
        let mut builder = Session::builder()?
            .with_intra_threads(threads)
            .map_err(|e| fail(e.to_string()))?
            .with_memory_pattern(false)
            .map_err(|e| fail(e.to_string()))?;
        Ok(Self {
            session: builder.commit_from_file(folder.join("model.onnx"))?,
            tokenizer,
            cls,
            sep,
            pad,
        })
    }

    /// One relevance logit per passage for the conversation `history` (oldest first), then
    /// `question`.
    pub fn score<H: AsRef<str>, P: AsRef<str>>(
        &mut self,
        history: &[H],
        question: &str,
        passages: &[P],
    ) -> Result<Vec<f32>> {
        let pairs = self.pairs(history, question, passages)?;
        let Some(width) = pairs.iter().map(|(ids, _)| ids.len()).max() else {
            return Ok(Vec::new());
        };
        let n = pairs.len();
        // rerank.py rounds the width up to a multiple of 64 for its GPU's buffer cache. The
        // attention mask hides padding either way, so pad only to the longest pair.
        let mut ids = vec![self.pad; n * width];
        let mut types = vec![0; n * width];
        let mut mask = vec![0; n * width];
        for (row, (pair, kinds)) in pairs.iter().enumerate() {
            let at = row * width;
            ids[at..at + pair.len()].copy_from_slice(pair);
            types[at..at + pair.len()].copy_from_slice(kinds);
            mask[at..at + pair.len()].fill(1);
        }
        let mut feed = Vec::new();
        for outlet in self.session.inputs() {
            let values = match outlet.name() {
                "input_ids" => ids.clone(),
                "attention_mask" => mask.clone(),
                "token_type_ids" => types.clone(),
                other => return Err(fail(format!("unsupported input tensor {other}"))),
            };
            let tensor = Tensor::from_array(([n, width], values))?;
            feed.push((outlet.name().to_string(), tensor.upcast()));
        }
        let outputs = self.session.run(feed)?;
        let (shape, logits) = outputs
            .get("logits")
            .ok_or_else(|| fail("ONNX export has no logits"))?
            .try_extract_tensor::<f32>()?;
        if shape.len() != 2 || shape[0] != n as i64 || shape[1] != 1 {
            return Err(fail(format!("unexpected reranker output shape {shape:?}")));
        }
        Ok(logits.to_vec())
    }

    /// Token ids and token type ids of each `[CLS] conversation [SEP] passage [SEP]` pair, as
    /// `Pairs` in rerank.py builds them.
    fn pairs<H: AsRef<str>, P: AsRef<str>>(
        &self,
        history: &[H],
        question: &str,
        passages: &[P],
    ) -> Result<Vec<(Vec<i64>, Vec<i64>)>> {
        let input = Input::new(history, question)?;
        // conversation(): newest turn first, so the cut to QUERY_LEN drops the oldest turns.
        let turns = input.text().rsplit(SEPARATOR).collect::<Vec<_>>();
        let query = self.ids(&turns.join(" | "), QUERY_LEN)?;
        passages
            .iter()
            .map(|text| {
                // passage(): TopiOCQA titles hold a literal [SEP], which must not read as the
                // boundary between conversation and passage.
                let text = text.as_ref().replace(SEPARATOR, " | ");
                let passage = self.ids(&text, MAX_LEN - query.len() - 3)?;
                let ids = [&[self.cls][..], &query, &[self.sep], &passage, &[self.sep]].concat();
                let types = [vec![0; query.len() + 2], vec![1; passage.len() + 1]].concat();
                Ok((ids, types))
            })
            .collect()
    }

    /// The first `limit` token ids of `text`, without special tokens.
    fn ids(&self, text: &str, limit: usize) -> Result<Vec<i64>> {
        let encoding = self.tokenizer.encode(text, false)?;
        Ok(encoding.get_ids()[..encoding.len().min(limit)]
            .iter()
            .map(|&id| i64::from(id))
            .collect())
    }
}

/// Passage indices by descending score. Ties keep the first stage's order, as the stable argsort
/// in rerank.py does.
pub fn order(scores: &[f32]) -> Vec<usize> {
    let mut order = (0..scores.len()).collect::<Vec<_>>();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    order
}

pub fn run(args: &[String]) -> Result<()> {
    if !(2..=3).contains(&args.len()) {
        return Err(fail(
            "usage: hintweave-encode rerank MODEL_DIR REQUESTS [THREADS=2]\n\
             MODEL_DIR holds a cross-encoder's model.onnx (logits out) and tokenizer.json.\n\
             REQUESTS is a JSON array of {\"history\": [oldest text, ...], \"question\": text, \"passages\": [text, ...]}.\n\
             Writes a JSON array with one {scores, order} per request to stdout; order lists passage indices, best first.\n\
             Environment: ORT_DYLIB_PATH=/absolute/path/libonnxruntime.so.1.24.4",
        ));
    }
    let threads = args.get(2).map_or(Ok(2), |value| value.parse::<usize>())?;
    if !(1..=32).contains(&threads) {
        return Err(fail("THREADS must be 1..32"));
    }
    let requests: Vec<Request> = serde_json::from_reader(BufReader::new(File::open(&args[1])?))?;
    initialize_ort()?;
    let mut reranker = Reranker::load(Path::new(&args[0]), threads)?;
    let mut responses = Vec::with_capacity(requests.len());
    for (index, request) in requests.iter().enumerate() {
        let scores = reranker
            .score(&request.history, &request.question, &request.passages)
            .map_err(|e| fail(format!("request {index}: {e}")))?;
        responses.push(Response {
            order: order(&scores),
            scores,
        });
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
    fn order_is_best_first_and_keeps_ties_in_place() {
        assert_eq!(order(&[0.5, 2.0, 0.5, -1.0, 2.0]), [1, 4, 0, 2, 3]);
    }

    #[derive(Deserialize)]
    struct Fixture {
        conversations: Vec<Expected>,
    }

    #[derive(Deserialize)]
    struct Expected {
        history: Vec<String>,
        question: String,
        passages: Vec<String>,
        input_ids: Vec<Vec<i64>>,
        token_type_ids: Vec<Vec<i64>>,
        logits: Vec<f32>,
    }

    /// The ONNX reranker must reproduce rerank.py's PyTorch logits on real evaluation turns. Write
    /// the fixture with `rerank.py parity CROSS_MODEL OUT_JSON EVAL_DIR...` and export the same
    /// checkpoint with experiments/quantize/export_reranker_onnx.py, then run with
    /// `HINTWEAVE_RERANKER_DIR=ONNX_DIR HINTWEAVE_RERANKER_PARITY_JSON=OUT_JSON`. Token ids must
    /// match exactly; logits differ only by the two implementations' arithmetic.
    #[test]
    #[ignore = "needs ORT_DYLIB_PATH, HINTWEAVE_RERANKER_DIR and HINTWEAVE_RERANKER_PARITY_JSON"]
    fn matches_the_python_reranker() {
        let folder = std::env::var_os("HINTWEAVE_RERANKER_DIR")
            .expect("set HINTWEAVE_RERANKER_DIR to the exported reranker folder");
        let path = std::env::var_os("HINTWEAVE_RERANKER_PARITY_JSON")
            .expect("set HINTWEAVE_RERANKER_PARITY_JSON to the rerank.py parity output");
        let fixture: Fixture =
            serde_json::from_reader(BufReader::new(File::open(path).unwrap())).unwrap();
        initialize_ort().unwrap();
        let mut reranker = Reranker::load(Path::new(&folder), 1).unwrap();
        let (mut worst, mut pairs) = (0.0_f32, 0);
        for expected in &fixture.conversations {
            let (ids, types): (Vec<_>, Vec<_>) = reranker
                .pairs(&expected.history, &expected.question, &expected.passages)
                .unwrap()
                .into_iter()
                .unzip();
            assert_eq!(ids, expected.input_ids);
            assert_eq!(types, expected.token_type_ids);
            let scores = reranker
                .score(&expected.history, &expected.question, &expected.passages)
                .unwrap();
            assert_eq!(scores.len(), expected.logits.len());
            for (got, want) in scores.iter().zip(&expected.logits) {
                worst = worst.max((got - want).abs());
            }
            pairs += scores.len();
        }
        eprintln!(
            "reranker: largest logit gap {worst:.2e} over {pairs} pairs in {} conversations",
            fixture.conversations.len()
        );
        assert!(worst <= 1e-4, "reranker: logit gap {worst}");
    }
}
