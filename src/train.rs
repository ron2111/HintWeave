use crate::scorer::{
    compose, dot, prepare, unit, Checkpoint, EmbeddingSpec, Error, Prepared, Request,
    FEATURE_COUNT, MAX_COEFFICIENT, MIN_QUERY_WEIGHT,
};
use serde::{Deserialize, Serialize};

const MAX_LABELED_DOCUMENTS: usize = 64;
const GRADIENT_NORM_CAP: f64 = 8.0;

/// A frozen document vector bearing the same configuration ID as its index.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DocumentVector {
    pub embedding: Vec<f32>,
    pub space: EmbeddingSpec,
}

/// Relevance supervision: at least one labeled positive and negative against
/// a fixed matching index. Negative sampling and avoiding false negatives are
/// the dataset builder's responsibility, not a runtime text/model operation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrainingExample {
    pub request: Request,
    pub positives: Vec<DocumentVector>,
    pub negatives: Vec<DocumentVector>,
}

/// Online training on conversation turns, deterministically shuffled by seed.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TrainConfig {
    pub epochs: usize,
    pub learning_rate: f64,
    pub temperature: f64,
    /// Quadratic regularization towards the initial checkpoint.
    pub l2: f64,
    pub seed: u64,
}

impl Default for TrainConfig {
    fn default() -> Self {
        Self {
            epochs: 12,
            learning_rate: 0.035,
            temperature: 0.12,
            l2: 0.002,
            seed: 17,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TrainingReport {
    pub checkpoint: Checkpoint,
    /// Mean pre-update contrastive loss across the online steps of each epoch.
    /// This is not endpoint training recall or a held-out evaluation metric.
    pub epoch_losses: Vec<f64>,
    pub total_examples: usize,
    pub trainable_examples: usize,
}

/// Fit the six shared coefficients with listwise document relevance.
///
/// Per-example loss is `logsumexp(all cosine logits) - logsumexp(positive cosine logits)`.
/// The gradient runs through exactly the inference composition and cosine
/// normalization, before the final f32 representation conversion. Only one
/// example's normalized buffers are retained at a time.
pub fn train(
    examples: &[TrainingExample],
    initial: &Checkpoint,
    config: &TrainConfig,
) -> Result<TrainingReport, Error> {
    initial.validate()?;
    if config.epochs == 0
        || config.epochs > 1_000
        || !(1e-6..=2.0).contains(&config.learning_rate)
        || !(0.005..=2.0).contains(&config.temperature)
        || !(0.0..=1.0).contains(&config.l2)
    {
        return Err(Error::InvalidTrainingConfig);
    }
    if examples.is_empty() {
        return Err(Error::NoTrainableExamples);
    }

    let mut checkpoint = initial.clone();
    let mut shuffled: Vec<_> = (0..examples.len()).collect();
    let mut rng = SplitMix64(config.seed);
    let mut epoch_losses = Vec::with_capacity(config.epochs);
    let mut trainable_examples = 0;
    for epoch in 0..config.epochs {
        for end in (1..shuffled.len()).rev() {
            let selected = (rng.next() % (end as u64 + 1)) as usize;
            shuffled.swap(end, selected);
        }
        let mut epoch_loss = 0.0;
        for &index in &shuffled {
            let example = &examples[index];
            let (prepared, documents) = prepare_example(example, checkpoint.decay())
                .map_err(|reason| Error::InvalidTrainingExample { index, reason })?;
            let (loss, mut gradient) = loss_and_gradient(
                &prepared,
                &documents,
                example.positives.len(),
                &checkpoint.coefficients,
                config.temperature,
            );
            epoch_loss += loss;
            if prepared.history.is_empty() {
                continue;
            }
            if epoch == 0 {
                trainable_examples += 1;
            }
            for (g, (&now, &prior)) in gradient
                .iter_mut()
                .zip(checkpoint.coefficients.iter().zip(&initial.coefficients))
            {
                *g += config.l2 * (now - prior);
            }
            let norm = dot(&gradient, &gradient).sqrt();
            let scale = (GRADIENT_NORM_CAP / norm).min(1.0);
            for (theta, g) in checkpoint.coefficients.iter_mut().zip(gradient) {
                *theta = (*theta - config.learning_rate * scale * g)
                    .clamp(-MAX_COEFFICIENT, MAX_COEFFICIENT);
            }
        }
        if trainable_examples == 0 {
            return Err(Error::NoTrainableExamples);
        }
        epoch_losses.push(epoch_loss / examples.len() as f64);
    }
    checkpoint.validate()?;
    Ok(TrainingReport {
        checkpoint,
        epoch_losses,
        total_examples: examples.len(),
        trainable_examples,
    })
}

fn prepare_example(
    example: &TrainingExample,
    decay: crate::Decay,
) -> Result<(Prepared, Vec<Vec<f64>>), String> {
    let prepared = prepare(&example.request, decay).map_err(|error| error.to_string())?;
    let count = example
        .positives
        .len()
        .saturating_add(example.negatives.len());
    if example.positives.is_empty() || example.negatives.is_empty() || count > MAX_LABELED_DOCUMENTS
    {
        return Err(format!(
            "need one or more positives and negatives, at most {MAX_LABELED_DOCUMENTS} total"
        ));
    }
    let mut documents = Vec::with_capacity(count);
    for (index, document) in example
        .positives
        .iter()
        .chain(&example.negatives)
        .enumerate()
    {
        if document.space != example.request.target {
            return Err(format!(
                "document {index} has wrong embedding configuration"
            ));
        }
        documents.push(
            unit(&document.embedding, example.request.target.dimension)
                .map_err(|error| format!("document {index}: {error}"))?,
        );
    }
    Ok((prepared, documents))
}

fn loss_and_gradient(
    prepared: &Prepared,
    documents: &[Vec<f64>],
    positives: usize,
    coefficients: &[f64; FEATURE_COUNT],
    temperature: f64,
) -> (f64, [f64; FEATURE_COUNT]) {
    let composition = if prepared.history.is_empty() {
        None
    } else {
        compose(&prepared.query, &prepared.history, coefficients)
    };
    let result = composition
        .as_ref()
        .map_or(prepared.query.as_slice(), |state| &state.unit);
    let logits: Vec<_> = documents
        .iter()
        .map(|document| dot(result, document) / temperature)
        .collect();
    let all = logsumexp(&logits);
    let good = logsumexp(&logits[..positives]);
    let mut gradient = [0.0; FEATURE_COUNT];
    let Some(composition) = composition.as_ref() else {
        return (all - good, gradient);
    };

    let mut dz = vec![0.0; result.len()];
    for (i, (&logit, document)) in logits.iter().zip(documents).enumerate() {
        let p_all = (logit - all).exp();
        let p_good = if i < positives {
            (logit - good).exp()
        } else {
            0.0
        };
        let weight = (p_all - p_good) / temperature;
        for (out, value) in dz.iter_mut().zip(document) {
            *out += weight * value;
        }
    }

    // If z = p / ||p||, dL/dp = (dL/dz - z (dL/dz · z)) / ||p||.
    let projection = dot(&dz, result);
    for (gradient, &vector) in dz.iter_mut().zip(result) {
        *gradient = (*gradient - projection * vector) / composition.norm;
    }
    // p = f q + (1-f) μ, where μ is the unfloored softmax mixture. For
    // history logit s_i, dp/ds_i = applied_weight_i (v_i - μ).
    let gradient_dot_mean = (composition.norm * dot(&dz, result)
        - MIN_QUERY_WEIGHT * dot(&dz, &prepared.query))
        / (1.0 - MIN_QUERY_WEIGHT);
    for (candidate, &weight) in prepared.history.iter().zip(&composition.weights) {
        let ds = weight * (dot(&dz, &candidate.vector) - gradient_dot_mean);
        for (g, feature) in gradient.iter_mut().zip(candidate.features) {
            *g += ds * feature;
        }
    }
    (all - good, gradient)
}

fn logsumexp(values: &[f64]) -> f64 {
    let max = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    max + values
        .iter()
        .map(|value| (value - max).exp())
        .sum::<f64>()
        .ln()
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{enrich, Decay, Role, Turn};

    fn example() -> TrainingExample {
        let space = EmbeddingSpec {
            id: "test-v1/unit/cos".to_owned(),
            dimension: 3,
        };
        TrainingExample {
            request: Request {
                query: vec![2.0, 0.0, 0.0],
                space: space.clone(),
                target: space.clone(),
                history: vec![
                    Turn {
                        order: 4,
                        role: Role::User,
                        embedding: vec![0.2, 2.0, 0.0],
                        space: space.clone(),
                        corrects: None,
                    },
                    Turn {
                        order: 6,
                        role: Role::User,
                        embedding: vec![0.35, 2.5, 0.1],
                        space: space.clone(),
                        corrects: Some(4),
                    },
                    Turn {
                        order: 9,
                        role: Role::Assistant,
                        embedding: vec![0.4, 0.0, 1.7],
                        space: space.clone(),
                        corrects: None,
                    },
                ],
            },
            positives: vec![
                DocumentVector {
                    embedding: vec![0.1, 1.0, 0.1],
                    space: space.clone(),
                },
                DocumentVector {
                    embedding: vec![0.1, 1.2, 0.2],
                    space: space.clone(),
                },
            ],
            negatives: vec![
                DocumentVector {
                    embedding: vec![0.8, 0.1, 0.3],
                    space: space.clone(),
                },
                DocumentVector {
                    embedding: vec![0.1, 0.0, 1.0],
                    space,
                },
            ],
        }
    }

    #[test]
    fn analytic_gradient_matches_finite_differences() {
        let example = example();
        let checkpoint = Checkpoint::heuristic(Decay::PowerLaw);
        let (prepared, documents) = prepare_example(&example, checkpoint.decay()).unwrap();
        let evaluate = |coefficients: &[f64; FEATURE_COUNT]| {
            loss_and_gradient(&prepared, &documents, 2, coefficients, 0.12)
        };
        let (_, analytic) = evaluate(&checkpoint.coefficients);
        for (i, value) in analytic.into_iter().enumerate() {
            let epsilon = 1e-5;
            let mut plus = checkpoint.coefficients;
            let mut minus = plus;
            plus[i] += epsilon;
            minus[i] -= epsilon;
            let numeric = (evaluate(&plus).0 - evaluate(&minus).0) / (2.0 * epsilon);
            assert!(
                (numeric - value).abs() < 1e-7,
                "feature {i}: {numeric} vs {value}"
            );
        }
    }

    #[test]
    fn learns_fixture_and_serialized_inference_is_exact() {
        let example = example();
        let initial = Checkpoint::heuristic(Decay::PowerLaw);
        let config = TrainConfig {
            epochs: 30,
            learning_rate: 0.2,
            ..TrainConfig::default()
        };
        let report = train(std::slice::from_ref(&example), &initial, &config).unwrap();
        let duplicate = train(std::slice::from_ref(&example), &initial, &config).unwrap();
        assert_eq!(report, duplicate);
        assert_eq!(report.trainable_examples, 1);
        assert!(report.epoch_losses[0] > 2.0 * report.epoch_losses.last().unwrap());
        let reloaded = Checkpoint::from_json(&report.checkpoint.to_json().unwrap()).unwrap();
        assert_eq!(report.checkpoint, reloaded);
        assert_eq!(
            enrich(&example.request, &report.checkpoint),
            enrich(&example.request, &reloaded)
        );
    }

    #[test]
    fn rejects_wrong_document_space_and_no_usable_history() {
        let mut example = example();
        let initial = Checkpoint::heuristic(Decay::None);
        let config = TrainConfig::default();
        example.request.history.clear();
        assert_eq!(
            train(&[example.clone()], &initial, &config),
            Err(Error::NoTrainableExamples)
        );
        example.positives[0].space.id = "wrong".to_owned();
        assert!(matches!(
            train(&[example], &initial, &config),
            Err(Error::InvalidTrainingExample { index: 0, .. })
        ));
    }
}
