use crate::{Result, fail};
use ort::{memory::Allocator, session::Session, value::Tensor};
use sha2::{Digest, Sha256};
use std::{fs::File, io, path::Path};
use tokenizers::{PaddingParams, Tokenizer, TruncationDirection, TruncationParams};

pub struct Model {
    pub folder: &'static str,
    pub family: &'static str,
    pub identity: &'static str,
    pub maximum: usize,
    pub query_prefix: &'static str,
    doc_prefix: &'static str,
    cls_pool: bool,
    checksums: &'static [(&'static str, &'static str)],
}

pub const MODELS: [Model; 4] = [
    Model {
        folder: "minilm",
        family: "minilm",
        identity: "minilm-l6-1110a243-qint8-vnni-mean-l2-left256",
        maximum: 256,
        query_prefix: "",
        doc_prefix: "",
        cls_pool: false,
        checksums: &[
            (
                "model.onnx",
                "4278337fd0ff3c68bfb6291042cad8ab363e1d9fbc43dcb499fe91c871902474",
            ),
            (
                "tokenizer.json",
                "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
            ),
        ],
    },
    Model {
        folder: "e5",
        family: "e5",
        identity: "e5-small-614241f6-qint8-vnni-mean-l2-left512-qp",
        maximum: 512,
        query_prefix: "query: ",
        doc_prefix: "passage: ",
        cls_pool: false,
        checksums: &[
            (
                "model.onnx",
                "dd476dd0c2514e9b9be83aeb3853fac0763e0bdf4a71645407587d77c48a2d88",
            ),
            (
                "tokenizer.json",
                "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
            ),
        ],
    },
    Model {
        folder: "bge",
        family: "bge",
        identity: "bge-small-5c38ec7c-fp32-cls-l2-left512-no-prompt",
        maximum: 512,
        query_prefix: "",
        doc_prefix: "",
        cls_pool: true,
        checksums: &[
            (
                "model.onnx",
                "828e1496d7fabb79cfa4dcd84fa38625c0d3d21da474a00f08db0f559940cf35",
            ),
            (
                "tokenizer.json",
                "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
            ),
        ],
    },
    Model {
        folder: "gemma2",
        family: "gemma2",
        identity: "embeddinggemma2-daa72c51-q4-text-mean-l2-left512-task",
        maximum: 512,
        query_prefix: "task: search result | query: ",
        doc_prefix: "title: none | text: ",
        cls_pool: false,
        checksums: &[
            (
                "model_q4.onnx",
                "f9eeba97acddf139b8ee2ddf04bc30dceafa88de93fadf74d7644e0d61a477a9",
            ),
            (
                "model_q4.onnx_data",
                "c3975f2d1ab7a1878ae31a7d7a9b7804a827aff3800b60dfceafce21cac3df49",
            ),
            (
                "tokenizer.json",
                "4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4",
            ),
        ],
    },
];

pub struct Encoder<'a> {
    model: &'a Model,
    docs: Tokenizer,
    queries: Tokenizer,
    unbounded: Tokenizer,
    session: Session,
    input_names: Vec<String>,
    output_name: String,
}

impl<'a> Encoder<'a> {
    pub fn load(model: &'a Model, root: &Path, threads: usize) -> Result<Self> {
        let path = root.join(model.folder);
        for (name, expected) in model.checksums {
            let file = path.join(name);
            let mut input = File::open(&file)?;
            let mut sha = Sha256::new();
            io::copy(&mut input, &mut sha)?;
            if format!("{:x}", sha.finalize()) != *expected {
                return Err(fail(format!("checksum mismatch: {}", file.display())));
            }
        }
        let mut docs = Tokenizer::from_file(path.join("tokenizer.json"))?;
        let mut padding = docs.get_padding().cloned().unwrap_or_default();
        if let Some(id) = docs.token_to_id(&padding.pad_token) {
            padding.pad_id = id;
        } else if let Some(id) = docs.token_to_id("<pad>") {
            padding.pad_id = id;
            padding.pad_token = "<pad>".to_string();
        }
        docs.with_padding(Some(PaddingParams {
            strategy: tokenizers::PaddingStrategy::BatchLongest,
            ..padding
        }));
        let mut queries = docs.clone();
        let mut unbounded = docs.clone();
        unbounded.with_truncation(None)?;
        unbounded.with_padding(None);
        docs.with_truncation(Some(TruncationParams {
            max_length: model.maximum,
            ..TruncationParams::default()
        }))?;
        queries.with_truncation(Some(TruncationParams {
            max_length: model.maximum,
            direction: TruncationDirection::Left,
            ..TruncationParams::default()
        }))?;
        let mut builder = Session::builder()?
            .with_intra_threads(threads)
            .map_err(|e| fail(e.to_string()))?;
        let session = builder.commit_from_file(path.join(model.checksums[0].0))?;
        let input_names = session
            .inputs()
            .iter()
            .map(|i| i.name().to_string())
            .collect();
        let output_name = session
            .outputs()
            .iter()
            .find(|o| o.name() == "last_hidden_state")
            .ok_or_else(|| fail("ONNX export has no last_hidden_state"))?
            .name()
            .to_string();
        Ok(Self {
            model,
            docs,
            queries,
            unbounded,
            session,
            input_names,
            output_name,
        })
    }

    fn formatted_input(&self, text: &str, doc: bool) -> Result<(String, bool)> {
        let prefix = if doc {
            self.model.doc_prefix
        } else {
            self.model.query_prefix
        };
        // Preserve the model's leading role prefix after overlength handling.
        let budget = self.model.maximum.saturating_sub(16);
        if !doc && !prefix.is_empty() && text.len() > budget {
            let encoding = self.unbounded.encode(text, false)?;
            if encoding.len() > budget {
                let start = encoding.get_offsets()[encoding.len() - budget].0;
                let suffix = text
                    .get(start..)
                    .ok_or_else(|| fail("tokenizer returned invalid UTF-8 boundary"))?;
                return Ok((format!("{prefix}{suffix}"), start > 0));
            }
        }
        Ok((format!("{prefix}{text}"), false))
    }

    #[cfg(feature = "pipeline")]
    pub fn query_was_truncated(&self, text: &str) -> Result<bool> {
        let (formatted, suffix_cut) = self.formatted_input(text, false)?;
        Ok(suffix_cut || self.unbounded.encode(formatted, true)?.len() > self.model.maximum)
    }

    pub fn batch(&mut self, texts: &[&str], doc: bool) -> Result<Vec<Vec<f32>>> {
        let tokenizer = if doc { &self.docs } else { &self.queries };
        let inputs = texts
            .iter()
            .map(|text| {
                self.formatted_input(text, doc)
                    .map(|(formatted, _)| formatted)
            })
            .collect::<Result<Vec<_>>>()?;
        let enc = tokenizer.encode_batch(inputs, true)?;
        let width = enc
            .first()
            .ok_or_else(|| fail("empty encoding batch"))?
            .len();
        let mask: Vec<i64> = enc
            .iter()
            .flat_map(|e| e.get_attention_mask().iter().map(|&v| i64::from(v)))
            .collect();
        let mut prepared = Vec::new();
        for name in &self.input_names {
            if self.model.family == "gemma2"
                && matches!(
                    name.as_str(),
                    "image_features" | "video_features" | "audio_features"
                )
            {
                // The pinned graph concatenates optional modality tokens after text.
                // Zero rows are exactly the text-only input, not an image/audio tower.
                let empty = Tensor::<f32>::new(&Allocator::default(), [0_usize, 512])?;
                prepared.push((name.as_str(), empty.upcast()));
                continue;
            }
            let input: Vec<i64> = match name.as_str() {
                "input_ids" => enc
                    .iter()
                    .flat_map(|e| e.get_ids().iter().map(|&v| i64::from(v)))
                    .collect(),
                "attention_mask" => mask.clone(),
                "token_type_ids" => enc
                    .iter()
                    .flat_map(|e| e.get_type_ids().iter().map(|&v| i64::from(v)))
                    .collect(),
                other => return Err(fail(format!("unsupported input tensor {other}"))),
            };
            let tensor = Tensor::from_array(([texts.len(), width], input))?;
            prepared.push((name.as_str(), tensor.upcast()));
        }
        let outputs = self.session.run(prepared)?;
        let (shape, states) = outputs[self.output_name.as_str()].try_extract_tensor::<f32>()?;
        if shape.len() != 3
            || shape[0] as usize != texts.len()
            || shape[1] as usize != width
            || shape[2] <= 0
        {
            return Err(fail(format!("unexpected encoder output shape {shape:?}")));
        }
        let d = shape[2] as usize;
        (0..texts.len())
            .map(|row| {
                pool(
                    &states[row * width * d..(row + 1) * width * d],
                    &mask[row * width..(row + 1) * width],
                    d,
                    self.model.cls_pool,
                )
            })
            .collect()
    }
}

pub fn encode(
    model: &Model,
    root: &Path,
    texts: &[(bool, String)],
    threads: usize,
) -> Result<(usize, Vec<Vec<f32>>)> {
    let mut encoder = Encoder::load(model, root, threads)?;
    let mut dimension = None;
    let mut vectors = vec![Vec::new(); texts.len()];
    // Bucket by text byte length and mode. Dynamic batches preserve memory on CPU.
    let mut order = (0..texts.len()).collect::<Vec<_>>();
    order.sort_by_key(|&i| (texts[i].0, texts[i].1.len(), i));
    for doc in [false, true] {
        let ids = order
            .iter()
            .copied()
            .filter(|&i| texts[i].0 == doc)
            .collect::<Vec<_>>();
        for (batch_num, batch) in ids.chunks(16).enumerate() {
            let inputs = batch
                .iter()
                .map(|&i| texts[i].1.as_str())
                .collect::<Vec<_>>();
            for (&global, vector) in batch.iter().zip(encoder.batch(&inputs, doc)?) {
                if *dimension.get_or_insert(vector.len()) != vector.len() {
                    return Err(fail("encoder output dimension changed"));
                }
                vectors[global] = vector;
            }
            if batch_num > 0 && batch_num % 50 == 0 {
                eprintln!(
                    "{} doc:{doc} {}/{}",
                    model.family,
                    batch_num * 16,
                    ids.len()
                );
            }
        }
    }
    Ok((
        dimension.ok_or_else(|| fail("no inputs to embed"))?,
        vectors,
    ))
}

fn pool(states: &[f32], mask: &[i64], dimension: usize, cls: bool) -> Result<Vec<f32>> {
    let mut out = vec![0.0_f64; dimension];
    for (index, values) in states.chunks_exact(dimension).enumerate() {
        if mask[index] == 0 || (cls && index != 0) {
            continue;
        }
        for (slot, &v) in out.iter_mut().zip(values) {
            *slot += f64::from(v);
        }
    }
    let norm = out.iter().map(|v| v * v).sum::<f64>().sqrt();
    if norm == 0.0 || !norm.is_finite() {
        return Err(fail("invalid encoder norm"));
    }
    Ok(out.into_iter().map(|v| (v / norm) as f32).collect())
}

#[cfg(test)]
mod tests {
    use super::pool;

    #[test]
    fn attention_mean_and_cls_masks() {
        let values = [1.0, 0.0, 0.0, 1.0, 100.0, 0.0];
        let pooled = pool(&values, &[1, 1, 0], 2, false).unwrap();
        assert!((pooled[0] - std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-6);
        assert!((pooled[1] - pooled[0]).abs() < 1e-6);
        assert_eq!(pool(&values, &[1, 1, 0], 2, true).unwrap(), [1.0, 0.0]);
        assert!(pool(&values, &[0, 0, 0], 2, false).is_err());
    }
}
