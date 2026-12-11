use serde::{Deserialize, Serialize};
use std::{error, fmt};

/// Maximum accepted embedding dimension, independent of model architecture.
pub const MAX_DENSE_DIMENSION: usize = 16_384;
/// Maximum number of caller-supplied cached turns. Longer windows are errors.
pub const MAX_HISTORY: usize = 64;
const MAX_ID_BYTES: usize = 256;
const SCHEMA_VERSION: u32 = 1;
pub(crate) const FEATURE_COUNT: usize = 6;
pub(crate) const MAX_COEFFICIENT: f64 = 24.0;
pub(crate) const MIN_QUERY_WEIGHT: f64 = 0.15;
const MIN_COMPOSITE_NORM: f64 = 1e-8;

/// Exact identity of the encoder and all settings that affect its coordinates.
/// Include immutable model revision, pooling, prefixes, and other transforms in `id`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmbeddingSpec {
    pub id: String,
    pub dimension: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    User,
    Assistant,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Turn {
    pub order: u64,
    pub role: Role,
    pub embedding: Vec<f32>,
    pub space: EmbeddingSpec,
    /// Optional stable ID of one older user turn that this user corrects.
    #[serde(default)]
    pub corrects: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Request {
    pub query: Vec<f32>,
    pub space: EmbeddingSpec,
    pub target: EmbeddingSpec,
    /// Strictly increasing stable order IDs. Gaps and ID zero are allowed.
    #[serde(default)]
    pub history: Vec<Turn>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Decay {
    None,
    Recency,
    PowerLaw,
}

/// Model schema v1. All coefficients are dimensionless and shared across spaces.
/// Feature order is bias, query cosine, centered query cosine, user role, age,
/// and applied correction. The query logit is fixed at zero for identifiability.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Checkpoint {
    schema_version: u32,
    decay: Decay,
    pub(crate) coefficients: [f64; FEATURE_COUNT],
}

impl Checkpoint {
    /// A fixed similarity, role, correction, and (optional) age heuristic.
    pub fn heuristic(decay: Decay) -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            decay,
            coefficients: [-2.1, 3.1, 0.9, 0.45, 0.9, 1.2],
        }
    }

    /// A simple age-weighted vector baseline without geometry/role selection.
    /// Explicitly corrected older turns are still excluded by the input contract.
    pub fn weighted(decay: Decay) -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            decay,
            coefficients: [-1.4, 0.0, 0.0, 0.0, 0.9, 0.0],
        }
    }

    pub fn decay(&self) -> Decay {
        self.decay
    }

    pub fn coefficients(&self) -> [f64; FEATURE_COUNT] {
        self.coefficients
    }

    /// Parse and validate a persisted model. Unknown schemas are not loaded.
    pub fn from_json(json: &str) -> Result<Self, Error> {
        let model: Self =
            serde_json::from_str(json).map_err(|error| Error::CheckpointJson(error.to_string()))?;
        model.validate()?;
        Ok(model)
    }

    pub fn to_json(&self) -> Result<String, Error> {
        self.validate()?;
        serde_json::to_string_pretty(self).map_err(|error| Error::CheckpointJson(error.to_string()))
    }

    pub(crate) fn validate(&self) -> Result<(), Error> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(Error::UnsupportedCheckpoint(self.schema_version));
        }
        if self
            .coefficients
            .iter()
            .any(|v| !v.is_finite() || v.abs() > MAX_COEFFICIENT)
        {
            return Err(Error::InvalidCoefficients);
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    InvalidSpace,
    TargetMismatch,
    InvalidVector,
    HistoryTooLong,
    HistoryNotChronological,
    UnsupportedCheckpoint(u32),
    InvalidCoefficients,
    CheckpointJson(String),
    InvalidTrainingConfig,
    NoTrainableExamples,
    InvalidTrainingExample { index: usize, reason: String },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSpace => write!(f, "invalid embedding space ID or dimension"),
            Self::TargetMismatch => write!(
                f,
                "query and target index refer to different embedding configurations"
            ),
            Self::InvalidVector => write!(
                f,
                "vector must have the configured dimension, finite components and nonzero norm"
            ),
            Self::HistoryTooLong => write!(f, "history exceeds the {MAX_HISTORY}-turn limit"),
            Self::HistoryNotChronological => write!(f, "history IDs must be strictly increasing"),
            Self::UnsupportedCheckpoint(version) => {
                write!(f, "unsupported checkpoint schema {version}")
            }
            Self::InvalidCoefficients => {
                write!(f, "checkpoint coefficients must be finite and bounded")
            }
            Self::CheckpointJson(message) => write!(f, "checkpoint JSON: {message}"),
            Self::InvalidTrainingConfig => write!(f, "invalid training configuration"),
            Self::NoTrainableExamples => write!(f, "no examples with usable history to train"),
            Self::InvalidTrainingExample { index, reason } => {
                write!(f, "training example {index}: {reason}")
            }
        }
    }
}

impl error::Error for Error {}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnDisposition {
    Used,
    SpaceMismatch,
    InvalidVector,
    Superseded,
    CancellationFallback,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CorrectionDisposition {
    None,
    Applied,
    IgnoredInvalidSource,
    IgnoredInvalidTarget,
    IgnoredMissingTarget,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Fallback {
    EmptyHistory,
    NoUsableHistory,
    VectorCancellation,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TurnTrace {
    pub order: u64,
    /// Coefficient on this normalized turn in the pre-normalized vector sum.
    pub weight: f32,
    pub disposition: TurnDisposition,
    pub correction: CorrectionDisposition,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Trace {
    /// Coefficient on the normalized query, or 1.0 for raw pass-through.
    pub query_weight: f32,
    pub turns: Vec<TurnTrace>,
    pub fallback: Option<Fallback>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Enriched {
    pub vector: Vec<f32>,
    pub trace: Trace,
}

#[derive(Debug)]
pub(crate) struct Candidate {
    pub(crate) vector: Vec<f64>,
    pub(crate) features: [f64; FEATURE_COUNT],
    trace_index: usize,
}

#[derive(Debug)]
pub(crate) struct Prepared {
    pub(crate) query: Vec<f64>,
    pub(crate) history: Vec<Candidate>,
    trace: Vec<TurnTrace>,
}

#[derive(Debug)]
pub(crate) struct Composition {
    pub(crate) unit: Vec<f64>,
    pub(crate) norm: f64,
    pub(crate) query_weight: f64,
    pub(crate) weights: Vec<f64>,
}

/// Score valid history and synthesize a dense unit vector. If no valid history
/// survives, or the sum cancels, return the original query bytes unchanged.
pub fn enrich(request: &Request, checkpoint: &Checkpoint) -> Result<Enriched, Error> {
    checkpoint.validate()?;
    let Prepared {
        query,
        history,
        mut trace,
    } = prepare(request, checkpoint.decay)?;
    if history.is_empty() {
        let reason = if request.history.is_empty() {
            Fallback::EmptyHistory
        } else {
            Fallback::NoUsableHistory
        };
        return Ok(fallback(request, trace, reason));
    }
    let Some(composed) = compose(&query, &history, &checkpoint.coefficients) else {
        for candidate in &history {
            trace[candidate.trace_index].disposition = TurnDisposition::CancellationFallback;
        }
        return Ok(fallback(request, trace, Fallback::VectorCancellation));
    };
    for (candidate, weight) in history.iter().zip(composed.weights) {
        trace[candidate.trace_index].weight = weight as f32;
    }
    Ok(Enriched {
        vector: composed.unit.into_iter().map(|v| v as f32).collect(),
        trace: Trace {
            query_weight: composed.query_weight as f32,
            turns: trace,
            fallback: None,
        },
    })
}

fn fallback(request: &Request, turns: Vec<TurnTrace>, why: Fallback) -> Enriched {
    Enriched {
        vector: request.query.clone(),
        trace: Trace {
            query_weight: 1.0,
            turns,
            fallback: Some(why),
        },
    }
}

/// Dense cosine for two finite, nonzero vectors of the same bounded size.
/// This helper cannot check embedding identity; enforce that at the index boundary.
pub fn cosine(a: &[f32], b: &[f32]) -> Result<f64, Error> {
    if a.len() != b.len() || a.is_empty() || a.len() > MAX_DENSE_DIMENSION {
        return Err(Error::InvalidVector);
    }
    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for (&a, &b) in a.iter().zip(b) {
        if !a.is_finite() || !b.is_finite() {
            return Err(Error::InvalidVector);
        }
        let (a, b) = (f64::from(a), f64::from(b));
        ab += a * b;
        aa += a * a;
        bb += b * b;
    }
    if aa == 0.0 || bb == 0.0 {
        return Err(Error::InvalidVector);
    }
    Ok((ab / (aa.sqrt() * bb.sqrt())).clamp(-1.0, 1.0))
}

fn validate_space(space: &EmbeddingSpec) -> Result<(), Error> {
    if space.id.len() > MAX_ID_BYTES
        || space.id.trim().is_empty()
        || !(1..=MAX_DENSE_DIMENSION).contains(&space.dimension)
    {
        return Err(Error::InvalidSpace);
    }
    Ok(())
}

pub(crate) fn unit(vector: &[f32], dimension: usize) -> Result<Vec<f64>, Error> {
    if vector.len() != dimension || !(1..=MAX_DENSE_DIMENSION).contains(&dimension) {
        return Err(Error::InvalidVector);
    }
    let mut squared = 0.0;
    for &value in vector {
        if !value.is_finite() {
            return Err(Error::InvalidVector);
        }
        squared += f64::from(value).powi(2);
    }
    if squared == 0.0 {
        return Err(Error::InvalidVector);
    }
    // A bounded sum of squared finite f32 input cannot overflow/underflow f64.
    let reciprocal = squared.sqrt().recip();
    Ok(vector
        .iter()
        .map(|&value| f64::from(value) * reciprocal)
        .collect())
}

pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

pub(crate) fn prepare(request: &Request, decay: Decay) -> Result<Prepared, Error> {
    validate_space(&request.space)?;
    validate_space(&request.target)?;
    if request.space != request.target {
        return Err(Error::TargetMismatch);
    }
    let query = unit(&request.query, request.space.dimension)?;
    if request.history.len() > MAX_HISTORY {
        return Err(Error::HistoryTooLong);
    }
    if request
        .history
        .windows(2)
        .any(|pair| pair[0].order >= pair[1].order)
    {
        return Err(Error::HistoryNotChronological);
    }

    let mut cache = Vec::with_capacity(request.history.len());
    let mut trace = Vec::with_capacity(request.history.len());
    for turn in &request.history {
        let (vector, disposition) = if turn.space != request.space {
            (None, TurnDisposition::SpaceMismatch)
        } else if let Ok(vector) = unit(&turn.embedding, request.space.dimension) {
            (Some(vector), TurnDisposition::Used)
        } else {
            (None, TurnDisposition::InvalidVector)
        };
        cache.push(vector);
        trace.push(TurnTrace {
            order: turn.order,
            weight: 0.0,
            disposition,
            correction: CorrectionDisposition::None,
        });
    }

    // Validate edges against the original usable set to preserve explicit chains.
    // The newest usable turn wins in each lineage, whether it corrects the
    // latest correction or the original. Strictly backwards edges cannot cycle.
    let mut superseded = [false; MAX_HISTORY];
    let mut lineage: [usize; MAX_HISTORY] = std::array::from_fn(|index| index);
    let mut latest = lineage;
    for (index, turn) in request.history.iter().enumerate() {
        let Some(target) = turn.corrects else {
            continue;
        };
        trace[index].correction = if turn.role != Role::User || cache[index].is_none() {
            CorrectionDisposition::IgnoredInvalidSource
        } else if target >= turn.order {
            CorrectionDisposition::IgnoredInvalidTarget
        } else if let Ok(previous) = request
            .history
            .binary_search_by_key(&target, |turn| turn.order)
        {
            if request.history[previous].role != Role::User || cache[previous].is_none() {
                CorrectionDisposition::IgnoredInvalidTarget
            } else {
                let root = lineage[previous];
                superseded[latest[root]] = true;
                lineage[index] = root;
                latest[root] = index;
                CorrectionDisposition::Applied
            }
        } else {
            CorrectionDisposition::IgnoredMissingTarget
        };
    }

    let num_usable = cache.iter().flatten().count();
    let mut left_to_visit = num_usable;
    let mut history = Vec::with_capacity(num_usable);
    let mut total_similarity = 0.0;
    for (i, vector) in cache.into_iter().enumerate() {
        let Some(vector) = vector else { continue };
        let age = left_to_visit as f64;
        left_to_visit -= 1;
        if superseded[i] {
            trace[i].disposition = TurnDisposition::Superseded;
            continue;
        }
        let similarity = dot(&query, &vector).clamp(-1.0, 1.0);
        total_similarity += similarity;
        let activation = match decay {
            Decay::None => 0.0,
            Decay::Recency => -((age - 1.0) / 8.0),
            // ACT-R base-level activation for one observed occurrence, d=0.5.
            // Age is a turn-rank proxy, not wall time, and selection never writes back.
            Decay::PowerLaw => -0.5 * age.ln(),
        };
        history.push(Candidate {
            vector,
            trace_index: i,
            features: [
                1.0,
                similarity,
                0.0,
                f64::from(request.history[i].role == Role::User),
                activation,
                f64::from(trace[i].correction == CorrectionDisposition::Applied),
            ],
        });
    }
    if !history.is_empty() {
        let mean_similarity = total_similarity / history.len() as f64;
        for candidate in &mut history {
            candidate.features[2] = candidate.features[1] - mean_similarity;
        }
    }
    Ok(Prepared {
        query,
        history,
        trace,
    })
}

pub(crate) fn compose(
    query: &[f64],
    history: &[Candidate],
    coefficients: &[f64; FEATURE_COUNT],
) -> Option<Composition> {
    let mut weights: Vec<_> = history
        .iter()
        .map(|candidate| dot(coefficients, &candidate.features))
        .collect();
    // Stable softmax over query and available history. The floor limits the
    // damage of spurious contexts without forcing an unrelated history weight.
    let max = weights.iter().copied().fold(0.0_f64, f64::max);
    let query_exp = (-max).exp();
    for value in &mut weights {
        *value = (*value - max).exp();
    }
    let scaled = (1.0 - MIN_QUERY_WEIGHT) / (query_exp + weights.iter().sum::<f64>());
    let query_weight = MIN_QUERY_WEIGHT + query_exp * scaled;
    let mut unit: Vec<_> = query.iter().map(|v| v * query_weight).collect();
    for (candidate, weight) in history.iter().zip(&mut weights) {
        *weight *= scaled;
        for (sum, value) in unit.iter_mut().zip(&candidate.vector) {
            *sum += value * *weight;
        }
    }
    let norm = dot(&unit, &unit).sqrt();
    if !norm.is_finite() || norm < MIN_COMPOSITE_NORM {
        return None;
    }
    for value in &mut unit {
        *value /= norm;
    }
    Some(Composition {
        unit,
        norm,
        query_weight,
        weights,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn example() -> Request {
        let space = EmbeddingSpec {
            id: "test/unit/2d".to_owned(),
            dimension: 2,
        };
        Request {
            query: vec![9.0, -0.0],
            space: space.clone(),
            target: space,
            history: vec![],
        }
    }

    fn turn(request: &Request, order: u64, role: Role, embedding: Vec<f32>) -> Turn {
        Turn {
            order,
            role,
            embedding,
            space: request.space.clone(),
            corrects: None,
        }
    }

    fn same_bytes(left: &[f32], right: &[f32]) -> bool {
        left.iter()
            .map(|v| v.to_bits())
            .eq(right.iter().map(|v| v.to_bits()))
    }

    #[test]
    fn raw_exact_fallback_including_signed_zero_and_invalid_cache() {
        let mut request = example();
        let model = Checkpoint::heuristic(Decay::PowerLaw);
        let out = enrich(&request, &model).unwrap();
        assert!(same_bytes(&out.vector, &request.query));
        assert_eq!(out.trace.fallback, Some(Fallback::EmptyHistory));

        let mut wrong_space = turn(&request, 0, Role::User, vec![1.0, 4.0]);
        wrong_space.space.id = "different/pooling".into();
        request.history = vec![
            wrong_space,
            turn(&request, 1, Role::User, vec![f32::NAN, 1.0]),
            turn(&request, 2, Role::Assistant, vec![f32::INFINITY, 1.0]),
            turn(&request, 3, Role::Assistant, vec![0.0, -0.0]),
            turn(&request, 4, Role::User, vec![4.0]),
        ];
        let out = enrich(&request, &model).unwrap();
        assert!(same_bytes(&out.vector, &request.query));
        assert_eq!(out.trace.query_weight, 1.0);
        assert_eq!(out.trace.fallback, Some(Fallback::NoUsableHistory));
        assert_eq!(
            out.trace.turns[0].disposition,
            TurnDisposition::SpaceMismatch
        );
        for trace in &out.trace.turns[1..] {
            assert_eq!(trace.disposition, TurnDisposition::InvalidVector);
            assert_eq!(trace.weight, 0.0);
        }
    }

    #[test]
    fn bad_query_target_history_order_and_bounds_error() {
        let reference = example();
        let model = Checkpoint::heuristic(Decay::None);
        for query in [
            vec![],
            vec![0.0, 0.0],
            vec![f32::NAN, 1.0],
            vec![0.0, f32::NEG_INFINITY],
        ] {
            let mut request = reference.clone();
            request.query = query;
            assert_eq!(enrich(&request, &model), Err(Error::InvalidVector));
        }
        let mut request = reference.clone();
        request.target.id += "-other";
        assert_eq!(enrich(&request, &model), Err(Error::TargetMismatch));
        request.target = request.space.clone();
        request.target.dimension = MAX_DENSE_DIMENSION + 1;
        assert_eq!(enrich(&request, &model), Err(Error::InvalidSpace));
        request.target = request.space.clone();
        request.history = vec![turn(&request, 4, Role::User, vec![1.0, 1.0]); 2];
        assert_eq!(
            enrich(&request, &model),
            Err(Error::HistoryNotChronological)
        );
        request.history = (0..=MAX_HISTORY)
            .map(|order| turn(&request, order as u64, Role::User, vec![1.0, 1.0]))
            .collect();
        assert_eq!(enrich(&request, &model), Err(Error::HistoryTooLong));
    }

    #[test]
    fn explicit_correction_chain_overrides_recency_but_bad_edges_do_not() {
        let mut request = example();
        request.history = vec![
            turn(&request, 1, Role::User, vec![1.0, 1.0]),
            turn(&request, 2, Role::User, vec![1.0, 1.0]),
            turn(&request, 3, Role::User, vec![0.5, -1.0]),
            turn(&request, 4, Role::Assistant, vec![1.0, 0.0]),
            turn(&request, 5, Role::User, vec![0.0, 1.0]),
            turn(&request, 6, Role::User, vec![0.0, 1.0]),
            turn(&request, 7, Role::User, vec![f32::NAN, 1.0]),
            turn(&request, 8, Role::User, vec![0.0, 1.0]),
        ];
        request.history[1].corrects = Some(1);
        request.history[2].corrects = Some(2);
        request.history[3].corrects = Some(3);
        request.history[4].corrects = Some(6);
        request.history[5].corrects = Some(0);
        request.history[6].corrects = Some(5);
        request.history[7].corrects = Some(4);
        for decay in [Decay::None, Decay::Recency, Decay::PowerLaw] {
            let model = Checkpoint::heuristic(decay);
            let out = enrich(&request, &model).unwrap();
            assert_eq!(out, enrich(&request, &model).unwrap());
            let trace = &out.trace.turns;
            for old in &trace[..2] {
                assert_eq!(old.weight, 0.0);
                assert_eq!(old.disposition, TurnDisposition::Superseded);
            }
            assert_eq!(trace[1].correction, CorrectionDisposition::Applied);
            assert_eq!(trace[2].correction, CorrectionDisposition::Applied);
            assert_eq!(
                trace[3].correction,
                CorrectionDisposition::IgnoredInvalidSource
            );
            assert_eq!(
                trace[4].correction,
                CorrectionDisposition::IgnoredInvalidTarget
            );
            assert_eq!(
                trace[5].correction,
                CorrectionDisposition::IgnoredMissingTarget
            );
            assert_eq!(
                trace[6].correction,
                CorrectionDisposition::IgnoredInvalidSource
            );
            assert_eq!(
                trace[7].correction,
                CorrectionDisposition::IgnoredInvalidTarget
            );
            assert!(trace[2].weight > 0.0 && trace[4].weight > 0.0);
            let total = out.trace.query_weight + trace.iter().map(|turn| turn.weight).sum::<f32>();
            assert!((total - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn newest_explicit_correction_wins_even_when_it_points_to_original() {
        let mut request = example();
        request.history = vec![
            turn(&request, 1, Role::User, vec![1.0, 1.0]),
            turn(&request, 2, Role::User, vec![1.0, 1.0]),
            turn(&request, 3, Role::User, vec![1.0, 1.0]),
            turn(&request, 4, Role::User, vec![0.5, -1.0]),
        ];
        request.history[1].corrects = Some(1);
        request.history[2].corrects = Some(2);
        request.history[3].corrects = Some(1);
        let out = enrich(&request, &Checkpoint::weighted(Decay::None)).unwrap();
        for corrected in &out.trace.turns[..3] {
            assert_eq!(corrected.disposition, TurnDisposition::Superseded);
            assert_eq!(corrected.weight, 0.0);
        }
        assert_eq!(
            out.trace.turns[3].correction,
            CorrectionDisposition::Applied
        );
        assert!(out.trace.turns[3].weight > 0.0);
    }

    #[test]
    fn shared_checkpoint_is_dimension_and_coordinate_independent() {
        let mut request = example();
        request.query = vec![3.0, -1.0];
        request.history = vec![
            turn(&request, 1, Role::User, vec![1.0, 1.0]),
            turn(&request, 2, Role::Assistant, vec![0.25, 1.0]),
        ];
        let map = |v: &[f32]| vec![0.0, 17.0 * v[1], -17.0 * v[0], 0.0];
        let new_space = EmbeddingSpec {
            id: "orthogonal-alternative/4d".into(),
            dimension: 4,
        };
        let alternate = Request {
            query: map(&request.query),
            space: new_space.clone(),
            target: new_space.clone(),
            history: request
                .history
                .iter()
                .map(|turn| Turn {
                    embedding: map(&turn.embedding),
                    space: new_space.clone(),
                    ..turn.clone()
                })
                .collect(),
        };
        let model = Checkpoint::heuristic(Decay::PowerLaw);
        let original = enrich(&request, &model).unwrap();
        let mapped = enrich(&alternate, &model).unwrap();
        assert_eq!(mapped.trace, original.trace);
        for (actual, expected) in mapped.vector.iter().zip(map(&original.vector)) {
            assert!((actual - expected / 17.0).abs() < f32::EPSILON);
        }
    }

    #[test]
    fn geometry_can_recover_old_topic_over_recent_distractor() {
        let mut request = example();
        request.query = vec![1.0, 0.25];
        request.history = vec![
            turn(&request, 1, Role::User, vec![1.0, 1.0]),
            turn(&request, 10, Role::Assistant, vec![0.0, -1.0]),
            turn(&request, 52, Role::User, vec![0.0, -1.0]),
        ];
        let out = enrich(&request, &Checkpoint::heuristic(Decay::PowerLaw)).unwrap();
        assert!(out.trace.turns[0].weight > out.trace.turns[2].weight);
        assert!(
            cosine(&out.vector, &request.history[0].embedding).unwrap()
                > cosine(&request.query, &request.history[0].embedding).unwrap()
        );
        assert!(out.vector.iter().all(|v| v.is_finite()));
        assert!((out.vector.iter().map(|v| v.powi(2)).sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(out.trace.fallback.is_none());
    }

    #[test]
    fn cosine_scale_extremes_and_cancellation_are_stable() {
        let tiny = f32::from_bits(1);
        assert!((cosine(&[f32::MAX, f32::MAX], &[tiny, tiny]).unwrap() - 1.0).abs() < 1e-15);
        assert_eq!(cosine(&[1.0, 0.0], &[0.0, 1.0]), Ok(0.0));
        assert_eq!(cosine(&[1.0], &[1.0, 0.0]), Err(Error::InvalidVector));
        assert_eq!(cosine(&[1.0], &[0.0]), Err(Error::InvalidVector));

        let mut model = Checkpoint::weighted(Decay::None);
        model.coefficients = [
            (0.5 / (0.5 - MIN_QUERY_WEIGHT)).ln(),
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ];
        let mut request = example();
        request.history = vec![turn(&request, 3, Role::User, vec![-f32::MAX, 0.0])];
        let out = enrich(&request, &model).unwrap();
        assert!(same_bytes(&out.vector, &request.query));
        assert_eq!(out.trace.fallback, Some(Fallback::VectorCancellation));
        assert_eq!(
            out.trace.turns[0].disposition,
            TurnDisposition::CancellationFallback
        );
        assert_eq!(out.trace.turns[0].weight, 0.0);
    }

    #[test]
    fn checkpoint_rejects_bad_schema_and_unbounded_coefficients() {
        let model = Checkpoint::heuristic(Decay::None);
        let saved = model.to_json().unwrap();
        assert_eq!(Checkpoint::from_json(&saved), Ok(model));
        let bad_version = saved.replace("\"schema_version\": 1", "\"schema_version\": 2");
        assert_eq!(
            Checkpoint::from_json(&bad_version),
            Err(Error::UnsupportedCheckpoint(2))
        );
        let bad_value = saved.replace("-2.1", "-200.0");
        assert_eq!(
            Checkpoint::from_json(&bad_value),
            Err(Error::InvalidCoefficients)
        );
        let nonfinite = saved.replace("-2.1", "1e1000");
        assert!(matches!(
            Checkpoint::from_json(&nonfinite),
            Err(Error::CheckpointJson(_))
        ));
    }
}
