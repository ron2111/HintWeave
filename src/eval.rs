//! Labeled cached-vector experiments. Test sets are never used by fitting or selection.
use crate::{
    enrich, train, Checkpoint, Decay, DocumentVector, EmbeddingSpec, Request, Role, TrainConfig,
    TrainingExample,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::hint::black_box;
use std::time::Instant;

#[derive(Debug)]
pub struct DataError(String);

impl fmt::Display for DataError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl std::error::Error for DataError {}

fn err(message: impl fmt::Display) -> DataError {
    DataError(message.to_string())
}

type Result<T> = std::result::Result<T, DataError>;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Corpus {
    pub version: u32,
    pub source: String,
    pub spaces: Vec<Space>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Space {
    pub id: String,
    pub family: String,
    pub dimension: usize,
    pub documents: Vec<CachedDocument>,
    pub cases: Vec<Case>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CachedDocument {
    pub id: String,
    pub kb: String,
    #[serde(default)]
    pub source: Option<String>,
    pub vector: Vec<f32>,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Split {
    Train,
    Dev,
    Test,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Case {
    pub id: String,
    pub split: Split,
    pub kb: String,
    #[serde(default)]
    pub source: Option<String>,
    pub topic: String,
    pub conversation: String,
    #[serde(default)]
    pub pair: Option<String>,
    #[serde(default)]
    pub slices: Vec<String>,
    pub positive_ids: Vec<String>,
    pub query: Vec<f32>,
    #[serde(default)]
    pub turns: Vec<CachedTurn>,
    #[serde(default)]
    pub recent_concat: Option<Vec<f32>>,
    #[serde(default)]
    pub selected_concat: Vec<CachedVariant>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CachedTurn {
    pub order: u64,
    pub role: Role,
    #[serde(default)]
    pub corrects: Option<u64>,
    pub vector: Vec<f32>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CachedVariant {
    pub order: u64,
    pub vector: Vec<f32>,
}

impl Corpus {
    pub fn from_json(json: &str) -> Result<Self> {
        serde_json::from_str(json).map_err(err)
    }
    pub fn validate(&self) -> Result<()> {
        if self.version != 1 || self.source.trim().is_empty() || self.spaces.is_empty() {
            return Err(err(
                "expected corpus version 1, a source and at least one space",
            ));
        }
        let mut families = BTreeSet::new();
        let mut ids = BTreeSet::new();
        let mut split_map = BTreeMap::new();
        let mut shared_cases = BTreeMap::<&str, &Case>::new();
        let mut shared_docs = BTreeMap::new();
        for space in &self.spaces {
            if space.family.trim().is_empty()
                || space.id.trim().is_empty()
                || !families.insert(space.family.as_str())
                || !ids.insert(space.id.as_str())
                || !(1..=crate::MAX_DENSE_DIMENSION).contains(&space.dimension)
                || space.documents.is_empty()
                || space.cases.is_empty()
            {
                return Err(err(format!(
                    "invalid or duplicate space/family {}",
                    space.id
                )));
            }
            let mut documents = BTreeMap::new();
            for document in &space.documents {
                if document.id.trim().is_empty()
                    || document.kb.trim().is_empty()
                    || documents.insert(document.id.as_str(), document).is_some()
                    || shared_docs
                        .insert(document.id.as_str(), (&document.kb, &document.source))
                        .is_some_and(|previous| previous != (&document.kb, &document.source))
                {
                    return Err(err(format!("duplicate/invalid document {}", document.id)));
                }
                check_vector(&document.vector, space.dimension, &document.id)?;
            }
            let mut case_ids = BTreeSet::new();
            let mut pairs = BTreeMap::<&str, Vec<&Case>>::new();
            for case in &space.cases {
                if case.id.trim().is_empty() || !case_ids.insert(case.id.as_str()) {
                    return Err(err(format!("invalid or duplicate case {}", case.id)));
                }
                for (kind, id) in [
                    ("kb", case.kb.as_str()),
                    ("topic", case.topic.as_str()),
                    ("conversation", case.conversation.as_str()),
                ]
                .into_iter()
                .chain(case.source.iter().map(|source| ("source", source.as_str())))
                {
                    if id.trim().is_empty()
                        || split_map
                            .insert((kind, id), case.split)
                            .is_some_and(|prior| prior != case.split)
                    {
                        return Err(err(format!("empty or split-leaking {kind} {id}")));
                    }
                }
                let positives: BTreeSet<_> = case.positive_ids.iter().collect();
                if positives.is_empty()
                    || positives.len() != case.positive_ids.len()
                    || positives.iter().any(|id| {
                        documents
                            .get(id.as_str())
                            .is_none_or(|doc| doc.kb != case.kb)
                    })
                {
                    return Err(err(format!(
                        "invalid/missing positive document in case {}",
                        case.id
                    )));
                }
                if let Some(previous) = shared_cases.insert(&case.id, case) {
                    let old_positives: BTreeSet<_> = previous.positive_ids.iter().collect();
                    if previous.split != case.split
                        || previous.kb != case.kb
                        || previous.source != case.source
                        || previous.topic != case.topic
                        || previous.conversation != case.conversation
                        || previous.pair != case.pair
                        || previous.slices != case.slices
                        || old_positives != positives
                    {
                        return Err(err(format!(
                            "case metadata differs across spaces: {}",
                            case.id
                        )));
                    }
                }
                check_vector(&case.query, space.dimension, &case.id)?;
                if case.turns.len() > crate::MAX_HISTORY {
                    return Err(err(format!(
                        "history exceeds {} turns in {}",
                        crate::MAX_HISTORY,
                        case.id
                    )));
                }
                let mut order = BTreeSet::new();
                let mut last = None;
                for turn in &case.turns {
                    if last.is_some_and(|prior| prior >= turn.order)
                        || turn.corrects.is_some_and(|id| !order.contains(&id))
                    {
                        return Err(err(format!("invalid turn order/correction in {}", case.id)));
                    }
                    last = Some(turn.order);
                    order.insert(turn.order);
                    check_vector(&turn.vector, space.dimension, &case.id)?;
                }
                if let Some(vector) = &case.recent_concat {
                    check_vector(vector, space.dimension, &case.id)?;
                }
                let mut variants = BTreeSet::new();
                for variant in &case.selected_concat {
                    if !order.contains(&variant.order) || !variants.insert(variant.order) {
                        return Err(err(format!(
                            "invalid selected-concat variant in {}",
                            case.id
                        )));
                    }
                    check_vector(&variant.vector, space.dimension, &case.id)?;
                }
                if let Some(pair) = &case.pair {
                    if pair.trim().is_empty() {
                        return Err(err(format!("empty pair ID in {}", case.id)));
                    }
                    pairs.entry(pair).or_default().push(case);
                }
            }
            for (id, members) in pairs {
                let first = members[0];
                let mut gold = BTreeSet::new();
                if members.len() < 2
                    || members.iter().any(|case| {
                        case.split != first.split
                            || case.kb != first.kb
                            || case.source != first.source
                            || case.topic != first.topic
                            || case.query != first.query
                            || case.positive_ids.iter().any(|doc| !gold.insert(doc))
                    })
                {
                    return Err(err(format!("pair {id} needs identical query vectors, same split/KB/topic, and disjoint positives")));
                }
            }
        }
        for space in &self.spaces {
            for doc in &space.documents {
                if let (Some(source), Some(split)) = (
                    doc.source.as_deref(),
                    split_map.get(&("kb", doc.kb.as_str())).copied(),
                ) {
                    if source.trim().is_empty()
                        || split_map
                            .insert(("source", source), split)
                            .is_some_and(|prior| prior != split)
                    {
                        return Err(err(format!(
                            "empty or split-leaking document source {source}"
                        )));
                    }
                }
            }
        }
        Ok(())
    }
}

fn check_vector(vector: &[f32], dimension: usize, label: &str) -> Result<()> {
    if vector.len() != dimension || norm(vector).is_none() {
        return Err(err(format!(
            "invalid vector in {label} (expected dimension {dimension})"
        )));
    }
    Ok(())
}
fn norm(vector: &[f32]) -> Option<f64> {
    let value = vector
        .iter()
        .map(|&x| f64::from(x).powi(2))
        .sum::<f64>()
        .sqrt();
    (value.is_finite() && value > 0.0).then_some(value)
}
fn normalized(vector: &[f32]) -> Vec<f32> {
    let length = norm(vector).expect("validated nonzero finite vector");
    vector
        .iter()
        .map(|&x| (f64::from(x) / length) as f32)
        .collect()
}
fn dot(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| f64::from(x) * f64::from(y))
        .sum()
}

impl Space {
    fn spec(&self) -> EmbeddingSpec {
        EmbeddingSpec {
            id: self.id.clone(),
            dimension: self.dimension,
        }
    }
}
impl Case {
    fn request(&self, space: &EmbeddingSpec) -> Request {
        Request {
            query: self.query.clone(),
            space: space.clone(),
            target: space.clone(),
            history: self
                .turns
                .iter()
                .map(|turn| crate::Turn {
                    order: turn.order,
                    role: turn.role,
                    embedding: turn.vector.clone(),
                    space: space.clone(),
                    corrects: turn.corrects,
                })
                .collect(),
        }
    }
}

struct Index<'a> {
    dimension: usize,
    docs: Vec<&'a CachedDocument>,
    vectors: Vec<f32>,
}

fn by_score_then_index(a: &(usize, f64), b: &(usize, f64)) -> std::cmp::Ordering {
    b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
}

impl<'a> Index<'a> {
    fn new(mut docs: Vec<&'a CachedDocument>, dimension: usize) -> Self {
        docs.sort_unstable_by(|left, right| left.id.cmp(&right.id));
        let vectors = docs
            .iter()
            .flat_map(|doc| normalized(&doc.vector))
            .collect();
        Self {
            dimension,
            docs,
            vectors,
        }
    }
    fn for_space(space: &'a Space, include: impl Fn(&Case) -> bool) -> BTreeMap<&'a str, Self> {
        let requested: BTreeSet<_> = space
            .cases
            .iter()
            .filter(|case| include(case))
            .map(|case| case.kb.as_str())
            .collect();
        let mut by_kb = BTreeMap::<&str, Vec<&CachedDocument>>::new();
        for doc in space
            .documents
            .iter()
            .filter(|doc| requested.contains(doc.kb.as_str()))
        {
            by_kb.entry(&doc.kb).or_default().push(doc);
        }
        by_kb
            .into_iter()
            .map(|(kb, docs)| (kb, Self::new(docs, space.dimension)))
            .collect()
    }
    fn rank_ids(&self, vector: &[f32]) -> Vec<&'a str> {
        rank(&self.vectors, self.dimension, vector, 10)
            .into_iter()
            .map(|idx| self.docs[idx].id.as_str())
            .collect()
    }
    fn mine(&self, case: &Case, spec: &EmbeddingSpec, eligible: &[u64]) -> TrainingExample {
        let query = normalized(&case.query);
        let history: Vec<_> = case
            .turns
            .iter()
            .filter(|turn| eligible.contains(&turn.order))
            .map(|turn| normalized(&turn.vector))
            .collect();
        let mut positives = Vec::new();
        let mut negatives = Vec::new();
        for (idx, (doc, vector)) in self
            .docs
            .iter()
            .zip(self.vectors.chunks_exact(self.dimension))
            .enumerate()
        {
            if case.positive_ids.contains(&doc.id) {
                positives.push(DocumentVector {
                    embedding: doc.vector.clone(),
                    space: spec.clone(),
                });
            } else {
                let score = history
                    .iter()
                    .map(|h| dot(h, vector))
                    .fold(dot(&query, vector), f64::max);
                let same_source = case.source.is_some() && case.source == doc.source;
                negatives.push((same_source, idx, score));
            }
        }
        negatives.sort_unstable_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| by_score_then_index(&(a.1, a.2), &(b.1, b.2)))
        });
        TrainingExample {
            request: case.request(spec),
            positives,
            negatives: negatives
                .into_iter()
                .take(12)
                .map(|(_, idx, _)| DocumentVector {
                    embedding: self.docs[idx].vector.clone(),
                    space: spec.clone(),
                })
                .collect(),
        }
    }
}

fn rank(index: &[f32], dimension: usize, query: &[f32], count: usize) -> Vec<usize> {
    let query = normalized(query);
    let mut scores: Vec<_> = index
        .chunks_exact(dimension)
        .enumerate()
        .map(|(idx, doc)| (idx, dot(&query, doc)))
        .collect();
    if scores.len() > count {
        scores.select_nth_unstable_by(count, by_score_then_index);
        scores.truncate(count);
    }
    scores.sort_unstable_by(by_score_then_index);
    scores.into_iter().map(|(idx, _)| idx).collect()
}

#[derive(Clone, Copy, Debug, Default)]
struct Outcome {
    recall_at_10: f64,
    mrr_at_10: f64,
    top1: f64,
}
fn outcome(ranking: &[&str], case: &Case) -> Outcome {
    let mut found = 0;
    let mut first = None;
    for (idx, doc) in ranking.iter().enumerate() {
        if case.positive_ids.iter().any(|positive| positive == doc) {
            first.get_or_insert(idx);
            found += 1;
        }
    }
    Outcome {
        recall_at_10: f64::from(found) / case.positive_ids.len() as f64,
        mrr_at_10: first.map_or(0.0, |idx| 1.0 / (idx + 1) as f64),
        top1: f64::from(first == Some(0)),
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ExperimentConfig {
    pub train_families: Vec<String>,
    pub held_out_family: String,
    pub seeds: Vec<u64>,
}
impl ExperimentConfig {
    pub fn new(train_families: Vec<String>, held_out_family: String) -> Self {
        Self {
            train_families,
            held_out_family,
            seeds: vec![7, 23, 57],
        }
    }
}

const SELECTOR_DIM: usize = 5;
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Selector {
    pub coefficients: [f64; SELECTOR_DIM],
    /// Strict relevance preferences from the train variants, including abstention.
    pub preferences: usize,
}

fn eligible_orders(request: &Request) -> Result<Vec<u64>> {
    Ok(enrich(request, &Checkpoint::heuristic(Decay::None))
        .map_err(err)?
        .trace
        .turns
        .iter()
        .filter(|turn| turn.weight > 0.0)
        .map(|turn| turn.order)
        .collect())
}

fn selector_features(request: &Request, orders: &[u64]) -> Vec<(u64, [f64; SELECTOR_DIM])> {
    let last = request.history.last().map_or(0, |turn| turn.order);
    let query = normalized(&request.query);
    request
        .history
        .iter()
        .filter(|turn| orders.contains(&turn.order))
        .map(|turn| {
            (
                turn.order,
                [
                    1.0,
                    dot(&query, &normalized(&turn.embedding)),
                    1.0 / (last.saturating_sub(turn.order) as f64 + 1.0).sqrt(),
                    f64::from(matches!(turn.role, Role::User)),
                    f64::from(turn.corrects.is_some()),
                ],
            )
        })
        .collect()
}

fn selector_value(features: &[f64; SELECTOR_DIM], coefficients: &[f64; SELECTOR_DIM]) -> f64 {
    features
        .iter()
        .zip(coefficients)
        .map(|(&a, &b)| a * b)
        .sum()
}

fn selector_rows(
    case: &Case,
    index: &Index<'_>,
    request: &Request,
    eligible: &[u64],
) -> Vec<[f64; SELECTOR_DIM]> {
    let features = selector_features(request, eligible);
    let query_mrr = outcome(&index.rank_ids(&case.query), case).mrr_at_10;
    let options: Option<Vec<_>> = features
        .into_iter()
        .map(|(id, feature)| {
            let variant = case
                .selected_concat
                .iter()
                .find(|variant| variant.order == id)?;
            Some((
                outcome(&index.rank_ids(&variant.vector), case).mrr_at_10,
                feature,
            ))
        })
        .collect();
    let Some(mut options) = options else {
        return Vec::new();
    };
    options.push((query_mrr, [0.0; SELECTOR_DIM]));
    let best = options
        .iter()
        .map(|(relevance, _)| *relevance)
        .fold(0.0, f64::max);
    let mut rows = Vec::new();
    for &(a, left) in &options {
        if a < best {
            continue;
        }
        for &(b, right) in &options {
            if b < a {
                rows.push(std::array::from_fn(|feature| {
                    left[feature] - right[feature]
                }));
            }
        }
    }
    rows
}

fn fit_selector(rows: &[[f64; SELECTOR_DIM]]) -> Option<Selector> {
    if rows.is_empty() {
        return None;
    }
    let mut coefficients = [0.0; SELECTOR_DIM];
    for _ in 0..120 {
        let mut gradients = [0.0; SELECTOR_DIM];
        for features in rows {
            let loss_gradient = -1.0 / (1.0 + selector_value(features, &coefficients).exp());
            for (gradient, feature) in gradients.iter_mut().zip(features) {
                *gradient += loss_gradient * feature;
            }
        }
        for (weight, gradient) in coefficients.iter_mut().zip(gradients) {
            *weight -= 0.3 * (gradient / rows.len() as f64 + 0.02 * *weight);
        }
    }
    Some(Selector {
        coefficients,
        preferences: rows.len(),
    })
}

impl Selector {
    /// Pick a single eligible raw history turn, or abstain to query-only.
    /// The caller embeds the selected turn plus current text with its frozen encoder.
    pub fn select_order(&self, request: &Request) -> Result<Option<u64>> {
        if !self.coefficients.iter().all(|value| value.is_finite()) {
            return Err(err("nonfinite extractive selector coefficients"));
        }
        let eligible = eligible_orders(request)?;
        Ok(self.best_order(selector_features(request, &eligible)))
    }

    fn best_order(&self, features: Vec<(u64, [f64; SELECTOR_DIM])>) -> Option<u64> {
        let mut chosen = None;
        let mut best = 0.0;
        for (id, features) in features {
            let score = selector_value(&features, &self.coefficients);
            if score > best {
                best = score;
                chosen = Some(id);
            }
        }
        chosen
    }

    fn vector<'a>(&self, case: &'a Case, request: &Request) -> Result<Option<&'a [f32]>> {
        let eligible = eligible_orders(request)?;
        if eligible.iter().any(|id| {
            !case
                .selected_concat
                .iter()
                .any(|variant| variant.order == *id)
        }) {
            return Ok(None);
        }
        let chosen = self.best_order(selector_features(request, &eligible));
        Ok(Some(
            chosen
                .and_then(|id| {
                    case.selected_concat
                        .iter()
                        .find(|variant| variant.order == id)
                })
                .map_or(case.query.as_slice(), |item| item.vector.as_slice()),
        ))
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SeedFit {
    pub seed: u64,
    pub checkpoint: Checkpoint,
    pub epoch_losses: Vec<f64>,
    pub dev_recall_at_10: f64,
    pub dev_mrr_at_10: f64,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DevFit {
    pub decay: Decay,
    pub epochs: usize,
    pub learning_rate: f64,
    pub temperature: f64,
    pub l2: f64,
    pub dev_recall_at_10: f64,
    pub dev_mrr_at_10: f64,
    pub seeds: Vec<SeedFit>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FitReport {
    pub version: u32,
    pub source: String,
    pub config: ExperimentConfig,
    pub checkpoint: Checkpoint,
    pub selector: Option<Selector>,
    pub train_examples: usize,
    pub trainable_examples: usize,
    pub dev_examples: usize,
    pub selected_candidate: usize,
    pub dev_candidates: Vec<DevFit>,
}

impl FitReport {
    pub fn from_json(json: &str) -> Result<Self> {
        let report: Self = serde_json::from_str(json).map_err(err)?;
        report.validate()?;
        Ok(report)
    }
    fn validate(&self) -> Result<()> {
        if self.version != 1
            || self
                .dev_candidates
                .get(self.selected_candidate)
                .is_none_or(|candidate| candidate.seeds.is_empty())
        {
            return Err(err("unsupported or malformed fit report"));
        }
        if self.selector.as_ref().is_some_and(|selector| {
            selector.preferences == 0
                || !selector.coefficients.iter().all(|value| value.is_finite())
        }) {
            return Err(err("malformed selector in fit report"));
        }
        Ok(())
    }
}

pub fn train_corpus(corpus: &Corpus, config: &ExperimentConfig) -> Result<FitReport> {
    corpus.validate()?;
    if config.train_families.len() != 2
        || config.train_families[0] == config.train_families[1]
        || config.train_families.contains(&config.held_out_family)
        || config.seeds.is_empty()
        || config.seeds.len() > 20
        || config.seeds.iter().collect::<BTreeSet<_>>().len() != config.seeds.len()
    {
        return Err(err("specify two distinct train families, one distinct held-out family and 1–20 unique seeds"));
    }
    if !corpus.spaces.iter().any(|space| {
        space.family == config.held_out_family
            && space.cases.iter().any(|case| case.split == Split::Test)
    }) {
        return Err(err("held-out family needs its own test cases and index"));
    }
    let mut indexes = Vec::new();
    let mut train_examples = Vec::new();
    let mut selector_examples = Vec::new();
    let mut dev_cases = Vec::new();
    let mut previous_ids = None;
    for family in &config.train_families {
        let space = corpus
            .spaces
            .iter()
            .find(|space| &space.family == family)
            .ok_or_else(|| err(format!("missing train family {family}")))?;
        let ids: BTreeSet<_> = space
            .cases
            .iter()
            .filter(|case| case.split != Split::Test)
            .map(|case| &case.id)
            .collect();
        if previous_ids
            .replace(ids.clone())
            .is_some_and(|previous| previous != ids)
        {
            return Err(err(
                "both train families need the same train and dev case IDs",
            ));
        }
        let index = Index::for_space(space, |case| case.split != Split::Test);
        let spec = space.spec();
        let mut count_train = 0;
        let mut count_dev = 0;
        for case in &space.cases {
            match case.split {
                Split::Train => {
                    let request = case.request(&spec);
                    let eligible = eligible_orders(&request)?;
                    let sample = index[case.kb.as_str()].mine(case, &spec, &eligible);
                    if !eligible.is_empty() && !sample.negatives.is_empty() {
                        count_train += 1;
                    }
                    if !sample.negatives.is_empty() {
                        train_examples.push(sample);
                    }
                    selector_examples.extend(selector_rows(
                        case,
                        &index[case.kb.as_str()],
                        &request,
                        &eligible,
                    ));
                }
                Split::Dev => {
                    count_dev += 1;
                    dev_cases.push((indexes.len(), case, case.request(&spec)));
                }
                Split::Test => {}
            }
        }
        if count_train == 0 || count_dev == 0 {
            return Err(err(format!(
                "family {family} needs trainable labeled train and dev cases"
            )));
        }
        indexes.push(index);
    }
    let selector = fit_selector(&selector_examples);
    let mut dev_candidates: Vec<DevFit> = Vec::new();
    let mut trainable_examples = 0;
    for decay in [Decay::None, Decay::Recency, Decay::PowerLaw] {
        for learning_rate in [0.035, 0.12] {
            let epochs = 20;
            let mut seeds = Vec::new();
            for &seed in &config.seeds {
                let fit = train(
                    &train_examples,
                    &Checkpoint::heuristic(decay),
                    &TrainConfig {
                        epochs,
                        learning_rate,
                        seed,
                        ..TrainConfig::default()
                    },
                )
                .map_err(err)?;
                trainable_examples = fit.trainable_examples;
                let mut totals = [Outcome::default(); 2];
                let mut counts = [0; 2];
                for (idx, case, request) in &dev_cases {
                    let adapted = enrich(request, &fit.checkpoint).map_err(err)?;
                    let ranks = indexes[*idx][case.kb.as_str()].rank_ids(&adapted.vector);
                    let metrics = outcome(&ranks, case);
                    totals[*idx].mrr_at_10 += metrics.mrr_at_10;
                    totals[*idx].recall_at_10 += metrics.recall_at_10;
                    counts[*idx] += 1;
                }
                let mrr = (0..2)
                    .map(|i| totals[i].mrr_at_10 / f64::from(counts[i]))
                    .sum::<f64>()
                    / 2.0;
                let recall = (0..2)
                    .map(|i| totals[i].recall_at_10 / f64::from(counts[i]))
                    .sum::<f64>()
                    / 2.0;
                seeds.push(SeedFit {
                    seed,
                    checkpoint: fit.checkpoint,
                    epoch_losses: fit.epoch_losses,
                    dev_recall_at_10: recall,
                    dev_mrr_at_10: mrr,
                });
            }
            let count = seeds.len() as f64;
            dev_candidates.push(DevFit {
                decay,
                epochs,
                learning_rate,
                temperature: TrainConfig::default().temperature,
                l2: TrainConfig::default().l2,
                dev_recall_at_10: seeds.iter().map(|seed| seed.dev_recall_at_10).sum::<f64>()
                    / count,
                dev_mrr_at_10: seeds.iter().map(|seed| seed.dev_mrr_at_10).sum::<f64>() / count,
                seeds,
            });
        }
    }
    let selected_candidate = (0..dev_candidates.len())
        .max_by(|&a, &b| {
            let l = &dev_candidates[a];
            let r = &dev_candidates[b];
            l.dev_mrr_at_10
                .total_cmp(&r.dev_mrr_at_10)
                .then_with(|| l.dev_recall_at_10.total_cmp(&r.dev_recall_at_10))
                .then_with(|| b.cmp(&a))
        })
        .expect("fixed nonempty grid");
    Ok(FitReport {
        version: 1,
        source: corpus.source.clone(),
        config: config.clone(),
        checkpoint: dev_candidates[selected_candidate].seeds[0]
            .checkpoint
            .clone(),
        selector,
        train_examples: train_examples.len(),
        trainable_examples,
        dev_examples: dev_cases.len(),
        selected_candidate,
        dev_candidates,
    })
}

#[derive(Clone, Debug, Serialize)]
pub struct Metrics {
    pub cases: usize,
    pub possible_cases: usize,
    pub independent_source_or_topic_clusters: usize,
    pub conversation_clusters: usize,
    pub recall_at_10: Option<f64>,
    pub recall_at_10_ci95: Option<[f64; 2]>,
    pub mrr_at_10: Option<f64>,
    pub mrr_at_10_ci95: Option<[f64; 2]>,
    pub top1: Option<f64>,
    pub delta_mrr_vs_query_only: Option<f64>,
    pub delta_mrr_vs_query_only_ci95: Option<[f64; 2]>,
    pub delta_mrr_vs_query_only_conversation_ci95: Option<[f64; 2]>,
    pub delta_recall_vs_query_only: Option<f64>,
    pub delta_recall_vs_query_only_ci95: Option<[f64; 2]>,
    pub delta_recall_vs_query_only_conversation_ci95: Option<[f64; 2]>,
    pub recent_concat_overlap_cases: usize,
    pub recent_concat_overlap_clusters: usize,
    pub recent_concat_overlap_conversations: usize,
    pub delta_recall_vs_recent_concat: Option<f64>,
    pub delta_recall_vs_recent_concat_ci95: Option<[f64; 2]>,
    pub delta_recall_vs_recent_concat_conversation_ci95: Option<[f64; 2]>,
    pub delta_mrr_vs_recent_concat: Option<f64>,
    pub delta_mrr_vs_recent_concat_ci95: Option<[f64; 2]>,
    pub delta_mrr_vs_recent_concat_conversation_ci95: Option<[f64; 2]>,
    pub top1_regressions_vs_query_only: usize,
    pub top1_improvements_vs_query_only: usize,
    pub complete_pairs: usize,
    pub possible_pairs: usize,
    pub paired_joint_top1: Option<f64>,
    pub paired_joint_top1_ci95: Option<[f64; 2]>,
}
#[derive(Clone, Debug, Serialize)]
pub struct SpaceEvaluation {
    pub family: String,
    pub space_id: String,
    pub dimension: usize,
    pub held_out_during_fit: bool,
    pub seen_family_during_fit: bool,
    /// Explicitly separate the preregistered holdout from additional unseen families.
    pub additional_unseen_family: bool,
    pub cases: usize,
    pub same_source_as_fit: bool,
    pub overall: BTreeMap<String, Metrics>,
    pub slices: BTreeMap<String, BTreeMap<String, Metrics>>,
}
#[derive(Clone, Debug, Serialize)]
pub struct Evaluation {
    pub source: String,
    pub fit_source: String,
    pub split: Split,
    pub families: Vec<SpaceEvaluation>,
    pub confidence_interval: &'static str,
}

struct Row<'a> {
    case: &'a Case,
    results: BTreeMap<String, Option<Outcome>>,
}

fn mean(sum: f64, n: usize) -> Option<f64> {
    (n > 0).then(|| sum / n as f64)
}

struct Deterministic(u64);
impl Deterministic {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut n = self.0;
        n = (n ^ (n >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        n = (n ^ (n >> 27)).wrapping_mul(0x94d049bb133111eb);
        n ^ (n >> 31)
    }
}

fn accumulate_delta(group: &mut [f64; 4], recall: f64, mrr: f64) {
    group[0] += recall;
    group[1] += mrr;
    group[3] += 1.0;
}

fn aggregate(rows: &[&Row<'_>], method: &str, expected_pairs: &BTreeMap<&str, usize>) -> Metrics {
    let mut n = 0;
    let mut totals = [0.0; 4];
    let mut grouped = BTreeMap::<&str, [f64; 4]>::new();
    let mut query_grouped = BTreeMap::<&str, [f64; 4]>::new();
    let mut query_by_conversation = BTreeMap::<&str, [f64; 4]>::new();
    let mut query_recall_delta = 0.0;
    let mut recent_grouped = BTreeMap::<&str, [f64; 4]>::new();
    let mut recent_by_conversation = BTreeMap::<&str, [f64; 4]>::new();
    let mut recent_count = 0;
    let mut recent_deltas = [0.0; 2];
    let mut pairs = BTreeMap::<&str, (&str, Vec<Option<bool>>)>::new();
    let mut regressions = 0;
    let mut gains = 0;
    for row in rows {
        let cluster = row.case.source.as_deref().unwrap_or(&row.case.topic);
        let value = row.results.get(method).copied().flatten();
        if let Some(pair) = &row.case.pair {
            pairs
                .entry(pair)
                .or_insert_with(|| (cluster, Vec::new()))
                .1
                .push(value.map(|metric| metric.top1 == 1.0));
        }
        if let Some(metric) = value {
            let query = row.results["query_only"].expect("always available");
            let recall_delta = metric.recall_at_10 - query.recall_at_10;
            let mrr_delta = metric.mrr_at_10 - query.mrr_at_10;
            query_recall_delta += recall_delta;
            accumulate_delta(
                query_grouped.entry(cluster).or_default(),
                recall_delta,
                mrr_delta,
            );
            accumulate_delta(
                query_by_conversation
                    .entry(&row.case.conversation)
                    .or_default(),
                recall_delta,
                mrr_delta,
            );
            n += 1;
            let values = [
                metric.recall_at_10,
                metric.mrr_at_10,
                metric.top1,
                mrr_delta,
            ];
            let group = grouped.entry(cluster).or_default();
            group[0] += values[0];
            group[1] += values[1];
            group[3] += 1.0;
            for (total, value) in totals.iter_mut().zip(values) {
                *total += value;
            }
            regressions += usize::from(metric.top1 < query.top1);
            gains += usize::from(metric.top1 > query.top1);
            if let Some(recent) = row.results["recent_concat"] {
                let deltas = [
                    metric.recall_at_10 - recent.recall_at_10,
                    metric.mrr_at_10 - recent.mrr_at_10,
                ];
                recent_count += 1;
                accumulate_delta(
                    recent_grouped.entry(cluster).or_default(),
                    deltas[0],
                    deltas[1],
                );
                accumulate_delta(
                    recent_by_conversation
                        .entry(&row.case.conversation)
                        .or_default(),
                    deltas[0],
                    deltas[1],
                );
                for (idx, delta) in deltas.into_iter().enumerate() {
                    recent_deltas[idx] += delta;
                }
            }
        }
    }
    let grouped: Vec<_> = grouped.into_values().collect();
    let ci = bootstrap(&grouped);
    let query_ci = bootstrap(&query_grouped.into_values().collect::<Vec<_>>());
    let conversation_clusters = query_by_conversation.len();
    let query_conversation_ci = bootstrap(&query_by_conversation.into_values().collect::<Vec<_>>());
    let recent_groups: Vec<_> = recent_grouped.into_values().collect();
    let recent_ci = bootstrap(&recent_groups);
    let recent_concat_overlap_conversations = recent_by_conversation.len();
    let recent_conversation_ci =
        bootstrap(&recent_by_conversation.into_values().collect::<Vec<_>>());
    let mut possible_pairs = 0;
    let mut complete_pairs = 0;
    let mut pair_hits = 0;
    let mut pair_clusters = BTreeMap::<&str, [f64; 4]>::new();
    for (pair, (cluster, members)) in pairs {
        if members.len() != expected_pairs[pair] {
            continue;
        }
        possible_pairs += 1;
        if members.iter().all(Option::is_some) {
            complete_pairs += 1;
            let hit = members.iter().all(|entry| *entry == Some(true));
            pair_hits += usize::from(hit);
            let sums = pair_clusters.entry(cluster).or_default();
            sums[0] += f64::from(hit);
            sums[3] += 1.0;
        }
    }
    let pair_ci = bootstrap(&pair_clusters.into_values().collect::<Vec<_>>());
    Metrics {
        cases: n,
        possible_cases: rows.len(),
        independent_source_or_topic_clusters: grouped.len(),
        conversation_clusters,
        recall_at_10: mean(totals[0], n),
        recall_at_10_ci95: ci.map(|intervals| intervals[0]),
        mrr_at_10: mean(totals[1], n),
        mrr_at_10_ci95: ci.map(|intervals| intervals[1]),
        top1: mean(totals[2], n),
        delta_mrr_vs_query_only: mean(totals[3], n),
        delta_mrr_vs_query_only_ci95: query_ci.map(|intervals| intervals[1]),
        delta_mrr_vs_query_only_conversation_ci95: query_conversation_ci
            .map(|intervals| intervals[1]),
        delta_recall_vs_query_only: mean(query_recall_delta, n),
        delta_recall_vs_query_only_ci95: query_ci.map(|intervals| intervals[0]),
        delta_recall_vs_query_only_conversation_ci95: query_conversation_ci
            .map(|intervals| intervals[0]),
        recent_concat_overlap_cases: recent_count,
        recent_concat_overlap_clusters: recent_groups.len(),
        recent_concat_overlap_conversations,
        delta_recall_vs_recent_concat: mean(recent_deltas[0], recent_count),
        delta_recall_vs_recent_concat_ci95: recent_ci.map(|intervals| intervals[0]),
        delta_recall_vs_recent_concat_conversation_ci95: recent_conversation_ci
            .map(|intervals| intervals[0]),
        delta_mrr_vs_recent_concat: mean(recent_deltas[1], recent_count),
        delta_mrr_vs_recent_concat_ci95: recent_ci.map(|intervals| intervals[1]),
        delta_mrr_vs_recent_concat_conversation_ci95: recent_conversation_ci
            .map(|intervals| intervals[1]),
        top1_regressions_vs_query_only: regressions,
        top1_improvements_vs_query_only: gains,
        complete_pairs,
        possible_pairs,
        paired_joint_top1: mean(pair_hits as f64, complete_pairs),
        paired_joint_top1_ci95: pair_ci.map(|intervals| intervals[0]),
    }
}

fn bootstrap(groups: &[[f64; 4]]) -> Option<[[f64; 2]; 3]> {
    if groups.len() < 3 {
        return None;
    }
    const REPLICATES: usize = 1000;
    let mut rng = Deterministic(0xcc72_2a4f_102b_976b);
    let mut columns: [Vec<f64>; 3] = std::array::from_fn(|_| Vec::with_capacity(REPLICATES));
    for _ in 0..REPLICATES {
        let mut sums = [0.0; 4];
        for _ in groups {
            let sample = &groups[(rng.next() % groups.len() as u64) as usize];
            for (sum, &value) in sums.iter_mut().zip(sample) {
                *sum += value;
            }
        }
        for (column, sum) in columns.iter_mut().zip(sums) {
            column.push(sum / sums[3]);
        }
    }
    Some(columns.map(|mut column| {
        column.sort_unstable_by(f64::total_cmp);
        [column[24], column[974]]
    }))
}

pub fn evaluate(corpus: &Corpus, fit: &FitReport, split: Split) -> Result<Evaluation> {
    corpus.validate()?;
    fit.validate()?;
    let mut families = Vec::new();
    let fixed = [
        ("weighted_recency", Checkpoint::weighted(Decay::Recency)),
        ("heuristic_no_decay", Checkpoint::heuristic(Decay::None)),
        (
            "heuristic_fixed_recency",
            Checkpoint::heuristic(Decay::Recency),
        ),
        (
            "heuristic_power_law",
            Checkpoint::heuristic(Decay::PowerLaw),
        ),
        ("learned", fit.checkpoint.clone()),
    ];
    let seeds = &fit.dev_candidates[fit.selected_candidate].seeds;
    for space in &corpus.spaces {
        let cases: Vec<_> = space
            .cases
            .iter()
            .filter(|case| case.split == split)
            .collect();
        if cases.is_empty() {
            continue;
        }
        let spec = space.spec();
        let index = Index::for_space(space, |case| case.split == split);
        let mut rows = Vec::new();
        for case in cases {
            let idx = &index[case.kb.as_str()];
            let score = |vector: &[f32]| outcome(&idx.rank_ids(vector), case);
            let request = case.request(&spec);
            let mut results = BTreeMap::new();
            results.insert("query_only".into(), Some(score(&case.query)));
            results.insert(
                "recent_concat".into(),
                case.recent_concat
                    .as_deref()
                    .or_else(|| case.turns.is_empty().then_some(case.query.as_slice()))
                    .map(score),
            );
            results.insert(
                "learned_extractive_concat".into(),
                match &fit.selector {
                    Some(selector) => selector.vector(case, &request)?.map(score),
                    None => None,
                },
            );
            for (name, checkpoint) in &fixed {
                let enriched = enrich(&request, checkpoint).map_err(err)?;
                results.insert((*name).into(), Some(score(&enriched.vector)));
            }
            for seed in seeds {
                let enriched = enrich(&request, &seed.checkpoint).map_err(err)?;
                results.insert(
                    format!("learned_seed_{}", seed.seed),
                    Some(score(&enriched.vector)),
                );
            }
            rows.push(Row { case, results });
        }
        let all: Vec<_> = rows.iter().collect();
        let mut expected_pairs = BTreeMap::<&str, usize>::new();
        for row in &rows {
            if let Some(pair) = &row.case.pair {
                *expected_pairs.entry(pair).or_default() += 1;
            }
        }
        let mut by_slice = BTreeMap::<&str, Vec<&Row<'_>>>::new();
        for row in &rows {
            for slice in row
                .case
                .slices
                .iter()
                .map(String::as_str)
                .collect::<BTreeSet<_>>()
            {
                by_slice.entry(slice).or_default().push(row);
            }
        }
        let aggregate_methods = |group: &[&Row<'_>]| {
            rows[0]
                .results
                .keys()
                .map(|method| (method.clone(), aggregate(group, method, &expected_pairs)))
                .collect()
        };
        families.push(SpaceEvaluation {
            family: space.family.clone(),
            space_id: space.id.clone(),
            dimension: space.dimension,
            held_out_during_fit: fit.config.held_out_family == space.family,
            seen_family_during_fit: fit.config.train_families.contains(&space.family),
            additional_unseen_family: fit.config.held_out_family != space.family
                && !fit.config.train_families.contains(&space.family),
            cases: rows.len(),
            same_source_as_fit: corpus.source == fit.source,
            overall: aggregate_methods(&all),
            slices: by_slice
                .into_iter()
                .map(|(slice, group)| (slice.to_string(), aggregate_methods(&group)))
                .collect(),
        });
    }
    if families.is_empty() {
        return Err(err(format!("no cases for split {split:?}")));
    }
    Ok(Evaluation {
        source: corpus.source.clone(), fit_source: fit.source.clone(), split, families,
        confidence_interval: "1000 deterministic percentile bootstrap replicates clustered by provenance source ID, or topic if unavailable. Secondary paired delta intervals cluster by conversation ID. Null for fewer than 3 relevant clusters. Comparisons use overlapping labeled cases.",
    })
}

#[derive(Clone, Debug)]
pub struct BenchmarkConfig {
    pub iterations: usize,
    pub index_docs: usize,
    pub family: Option<String>,
}
impl Default for BenchmarkConfig {
    fn default() -> Self {
        Self {
            iterations: 100,
            index_docs: 10_000,
            family: None,
        }
    }
}
#[derive(Clone, Debug, Serialize)]
pub struct Latency {
    pub p50_us: f64,
    pub p95_us: f64,
}
#[derive(Clone, Debug, Serialize)]
pub struct Benchmark {
    pub source: String,
    pub family: String,
    pub space_id: String,
    pub case: String,
    pub kb: String,
    pub dimension: usize,
    pub history_turns: usize,
    pub iterations: usize,
    pub warmups: usize,
    pub original_kb_docs: usize,
    pub timed_index_docs: usize,
    pub repeated_vectors: bool,
    pub cpu: Option<String>,
    pub platform: String,
    pub debug_build: bool,
    pub adapter: Latency,
    pub learned_pipeline: Latency,
    pub query_only_pipeline: Latency,
    pub weighted_pipeline: Latency,
    pub scope: &'static str,
}
fn latency(mut durations: Vec<f64>) -> Latency {
    durations.sort_unstable_by(f64::total_cmp);
    let nearest_rank = |percent: usize| durations[(durations.len() * percent).div_ceil(100) - 1];
    Latency {
        p50_us: nearest_rank(50),
        p95_us: nearest_rank(95),
    }
}

pub fn benchmark(corpus: &Corpus, fit: &FitReport, config: BenchmarkConfig) -> Result<Benchmark> {
    corpus.validate()?;
    fit.validate()?;
    if config.iterations == 0 || config.iterations > 100_000 || config.index_docs == 0 {
        return Err(err(
            "benchmark requires 1–100,000 iterations and a nonzero index size",
        ));
    }
    let family = config
        .family
        .as_deref()
        .unwrap_or(&fit.config.held_out_family);
    let candidate = corpus.spaces.iter().find(|space| space.family == family);
    let space = match (&config.family, candidate) {
        (_, Some(space)) => space,
        (None, None) => &corpus.spaces[0],
        (Some(_), None) => {
            return Err(err(format!(
                "benchmark family {family} not present in corpus"
            )))
        }
    };
    if config
        .index_docs
        .checked_mul(space.dimension)
        .is_none_or(|n| n > 128 * 1024 * 1024)
    {
        return Err(err("benchmark normalized index limited to 512 MiB"));
    }
    let case = space
        .cases
        .iter()
        .filter(|case| case.split == Split::Test)
        .max_by_key(|case| case.turns.len())
        .or_else(|| space.cases.iter().max_by_key(|case| case.turns.len()))
        .expect("validated nonempty space");
    let request = case.request(&space.spec());
    let docs: Vec<_> = space
        .documents
        .iter()
        .filter(|doc| doc.kb == case.kb)
        .collect();
    let index = Index::new(docs, space.dimension);
    let matrix: Vec<_> = index
        .vectors
        .chunks_exact(space.dimension)
        .cycle()
        .take(config.index_docs)
        .flatten()
        .copied()
        .collect();
    let mut adapter = Vec::with_capacity(config.iterations);
    let mut pipeline = Vec::with_capacity(config.iterations);
    let mut single = Vec::with_capacity(config.iterations);
    let mut weighted = Vec::with_capacity(config.iterations);
    let baseline_checkpoint = Checkpoint::weighted(Decay::Recency);
    let warmups = config.iterations.min(12);
    for i in 0..warmups + config.iterations {
        let timer = Instant::now();
        let enriched = enrich(black_box(&request), black_box(&fit.checkpoint)).map_err(err)?;
        let elapsed_adapter = timer.elapsed().as_secs_f64() * 1e6;
        black_box(rank(
            black_box(&matrix),
            space.dimension,
            black_box(&enriched.vector),
            10,
        ));
        let elapsed_pipeline = timer.elapsed().as_secs_f64() * 1e6;
        let baseline_timer = Instant::now();
        black_box(rank(
            black_box(&matrix),
            space.dimension,
            black_box(&request.query),
            10,
        ));
        let elapsed_single = baseline_timer.elapsed().as_secs_f64() * 1e6;
        let weighted_timer = Instant::now();
        let weighted_query =
            enrich(black_box(&request), black_box(&baseline_checkpoint)).map_err(err)?;
        black_box(rank(
            black_box(&matrix),
            space.dimension,
            black_box(&weighted_query.vector),
            10,
        ));
        let elapsed_weighted = weighted_timer.elapsed().as_secs_f64() * 1e6;
        if i >= warmups {
            adapter.push(elapsed_adapter);
            pipeline.push(elapsed_pipeline);
            single.push(elapsed_single);
            weighted.push(elapsed_weighted);
        }
    }
    let cpu = std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|data| {
            data.lines().find_map(|line| {
                let (key, value) = line.split_once(':')?;
                (key.trim() == "model name").then(|| value.trim().to_owned())
            })
        });
    Ok(Benchmark {
        source: corpus.source.clone(), family: space.family.clone(), space_id: space.id.clone(),
        case: case.id.clone(), kb: case.kb.clone(), dimension: space.dimension,
        history_turns: case.turns.len(), iterations: config.iterations, warmups,
        original_kb_docs: index.docs.len(), timed_index_docs: config.index_docs,
        repeated_vectors: config.index_docs > index.docs.len(), cpu,
        platform: format!("{}-{}", std::env::consts::OS, std::env::consts::ARCH),
        debug_build: cfg!(debug_assertions), adapter: latency(adapter),
        learned_pipeline: latency(pipeline), query_only_pipeline: latency(single), weighted_pipeline: latency(weighted),
        scope: "Hot-cache in-process exact cosine top-10. Pipeline excludes external embedding, index build, file I/O, networking and service overhead. Repeated vectors only exercise scan size.",
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn corpus() -> Corpus {
        let spaces = ["family-a", "family-b", "family-c"]
            .into_iter()
            .enumerate()
            .map(|(i, family)| {
                let dimension = i + 3;
                let vector = |a: f32, b: f32, c: f32| {
                    let mut data = vec![a, b, c];
                    data.resize(dimension, 0.0);
                    data
                };
                let mut documents = Vec::new();
                let mut cases = Vec::new();
                for (name, split) in [
                    ("train", Split::Train),
                    ("dev", Split::Dev),
                    ("test", Split::Test),
                ] {
                    let source = Some(format!("{name}-manual"));
                    let kb = format!("{name}-index");
                    let topic = format!("{name}-topic");
                    for n in 0..2 {
                        let label = format!("{name}-{n}");
                        let gold = if n == 0 {
                            vector(1.0, 0.0, 0.0)
                        } else {
                            vector(0.0, 1.0, 0.0)
                        };
                        documents.push(CachedDocument {
                            id: label.clone(),
                            kb: kb.clone(),
                            source: source.clone(),
                            vector: gold.clone(),
                        });
                        cases.push(Case {
                            id: label.clone(),
                            split,
                            kb: kb.clone(),
                            source: source.clone(),
                            topic: topic.clone(),
                            conversation: label.clone(),
                            pair: Some(format!("{name}-contrast")),
                            slices: vec!["ambiguous".into()],
                            positive_ids: vec![label],
                            query: vector(0.0, 0.0, 1.0),
                            turns: vec![CachedTurn {
                                order: 1,
                                role: Role::User,
                                corrects: None,
                                vector: gold.clone(),
                            }],
                            recent_concat: Some(gold.clone()),
                            selected_concat: vec![CachedVariant {
                                order: 1,
                                vector: gold,
                            }],
                        });
                    }
                }
                Space {
                    id: format!("{family}/rev-1"),
                    family: family.into(),
                    dimension,
                    documents,
                    cases,
                }
            })
            .collect();
        Corpus {
            version: 1,
            source: "unit-fixture".into(),
            spaces,
        }
    }

    #[test]
    fn reports_held_out_pair_and_ignores_test_vectors_during_fit() {
        let mut corpus = corpus();
        let mut cfg = ExperimentConfig::new(
            vec!["family-a".into(), "family-b".into()],
            "family-c".into(),
        );
        cfg.seeds = vec![7, 23];
        let fit = train_corpus(&corpus, &cfg).unwrap();
        let roundtripped = FitReport::from_json(&serde_json::to_string(&fit).unwrap()).unwrap();
        let metrics = evaluate(&corpus, &roundtripped, Split::Test).unwrap();
        let holdout = &metrics.families[2];
        assert!(holdout.held_out_during_fit);
        assert!(!holdout.seen_family_during_fit);
        assert_eq!(holdout.overall["query_only"].paired_joint_top1, Some(0.0));
        assert_eq!(holdout.overall["learned"].paired_joint_top1, Some(1.0));
        assert_eq!(holdout.overall["learned_extractive_concat"].cases, 2);
        assert_eq!(
            holdout.overall["learned_extractive_concat"].paired_joint_top1,
            Some(1.0)
        );
        assert_eq!(holdout.overall["learned"].mrr_at_10_ci95, None);
        for space in &mut corpus.spaces {
            for doc in space
                .documents
                .iter_mut()
                .filter(|doc| doc.kb == "test-index")
            {
                doc.vector.swap(0, 1);
            }
        }
        let second = train_corpus(&corpus, &cfg).unwrap();
        assert_eq!(
            serde_json::to_string(&fit).unwrap(),
            serde_json::to_string(&second).unwrap()
        );
        corpus.source = "independent-casebank".into();
        corpus.spaces.truncate(1);
        let space = &mut corpus.spaces[0];
        space.documents.retain(|doc| doc.kb == "test-index");
        space.cases.retain(|case| case.split == Split::Test);
        space.cases[0].recent_concat = None;
        space.cases[0].selected_concat.clear();
        let external = evaluate(&corpus, &fit, Split::Test).unwrap();
        let results = &external.families[0].overall;
        assert!(!external.families[0].same_source_as_fit);
        assert_eq!(results["recent_concat"].cases, 1);
        assert_eq!(results["recent_concat"].complete_pairs, 0);
        assert_eq!(results["learned_extractive_concat"].cases, 1);
        assert_eq!(results["learned"].recent_concat_overlap_cases, 1);
        assert_eq!(
            results["recent_concat"].delta_mrr_vs_recent_concat,
            Some(0.0)
        );
        assert_eq!(results["learned"].delta_mrr_vs_recent_concat_ci95, None);
        assert_eq!(
            benchmark(
                &corpus,
                &fit,
                BenchmarkConfig {
                    iterations: 3,
                    index_docs: 11,
                    family: None
                }
            )
            .unwrap()
            .timed_index_docs,
            11
        );
    }

    #[test]
    fn rejects_bad_provenance_and_paired_query_claim() {
        let original = corpus();
        let mut contaminated = original.clone();
        contaminated.spaces[0].cases[2].conversation = "train-0".into();
        assert!(contaminated
            .validate()
            .unwrap_err()
            .to_string()
            .contains("split-leaking conversation"));
        let mut contaminated = original.clone();
        for space in &mut contaminated.spaces {
            space.documents[2].source = Some("train-manual".into());
            space.cases[2].source = Some("train-manual".into());
        }
        assert!(contaminated
            .validate()
            .unwrap_err()
            .to_string()
            .contains("split-leaking source"));
        let mut contaminated = original.clone();
        contaminated.spaces[0].cases[0].query.swap(0, 2);
        assert!(contaminated
            .validate()
            .unwrap_err()
            .to_string()
            .contains("identical query vectors"));
        let mut contaminated = original;
        contaminated.spaces[0].cases[0].query[0] = f32::NAN;
        assert!(contaminated
            .validate()
            .unwrap_err()
            .to_string()
            .contains("invalid vector"));
    }

    #[test]
    fn recall_ties_and_cluster_bootstrap_are_deterministic() {
        let cache = corpus();
        let mut case = cache.spaces[0].cases[0].clone();
        case.positive_ids.push("train-1".into());
        assert_eq!(outcome(&["train-0", "other"], &case).recall_at_10, 0.5);
        assert_eq!(outcome(&["other", "train-1"], &case).mrr_at_10, 0.5);
        let ties: Vec<_> = std::iter::repeat_n([1.0, 0.0], 14).flatten().collect();
        assert_eq!(rank(&ties, 2, &[1.0, 0.0], 10), (0..10).collect::<Vec<_>>());
        let groups = [
            [1.0, 1.0, 0.1, 1.0],
            [1.0, 1.0, 0.1, 1.0],
            [1.0, 1.0, 0.1, 1.0],
        ];
        assert_eq!(bootstrap(&groups).unwrap()[0], [1.0, 1.0]);
        assert_eq!(bootstrap(&groups), bootstrap(&groups));
    }

    #[test]
    fn paired_concat_delta_uses_only_overlapping_source_clusters() {
        let cache = corpus();
        let cases: Vec<_> = (0..4)
            .map(|idx| {
                let mut case = cache.spaces[0].cases[idx].clone();
                case.source = Some("single-source".into());
                case.pair = None;
                case
            })
            .collect();
        let rows: Vec<_> = cases
            .iter()
            .enumerate()
            .map(|(idx, case)| {
                let empty = Outcome::default();
                let good = Outcome {
                    recall_at_10: 1.0,
                    mrr_at_10: 0.5,
                    top1: 0.0,
                };
                let results = BTreeMap::from([
                    ("query_only".into(), Some(empty)),
                    ("learned".into(), Some(good)),
                    ("recent_concat".into(), (idx != 3).then_some(empty)),
                ]);
                Row { case, results }
            })
            .collect();
        let report = aggregate(
            &rows.iter().collect::<Vec<_>>(),
            "learned",
            &BTreeMap::new(),
        );
        assert_eq!(report.recent_concat_overlap_cases, 3);
        assert_eq!(report.recent_concat_overlap_clusters, 1);
        assert_eq!(report.recent_concat_overlap_conversations, 3);
        assert_eq!(report.delta_recall_vs_recent_concat, Some(1.0));
        assert_eq!(report.delta_mrr_vs_recent_concat, Some(0.5));
        assert_eq!(report.delta_mrr_vs_recent_concat_ci95, None);
        assert_eq!(
            report.delta_mrr_vs_recent_concat_conversation_ci95,
            Some([0.5, 0.5])
        );
        assert_eq!(
            report.delta_recall_vs_query_only_conversation_ci95,
            Some([1.0, 1.0])
        );
    }
}
