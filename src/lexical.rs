//! Lexical reference over the exact same KB groups and qrels as dense evaluation.
use hintweave::eval::Split;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Deserialize)]
pub struct TextInput {
    docs: Vec<Doc>,
    cases: Vec<Case>,
}
#[derive(Deserialize)]
struct Doc {
    id: String,
    kb: String,
    text: String,
}
#[derive(Deserialize)]
struct Case {
    split: Split,
    kb: String,
    query: String,
    gold: Vec<String>,
    history: Vec<Turn>,
}
#[derive(Deserialize)]
struct Turn {
    text: String,
}

fn tokens(text: &str) -> impl Iterator<Item = String> + '_ {
    // Preserve Devanagari vowel signs and virama inside tokens.
    text.split(|c: char| !c.is_alphanumeric() && !('\u{0900}'..='\u{0963}').contains(&c))
        .filter(|s| !s.is_empty())
        .map(str::to_lowercase)
}
struct Index {
    ids: Vec<String>,
    lengths: Vec<usize>,
    avg_len: f64,
    postings: BTreeMap<String, Vec<(usize, usize)>>,
}
impl Index {
    fn build(mut docs: Vec<Doc>) -> Result<Self, String> {
        docs.sort_by(|a, b| a.id.cmp(&b.id));
        if docs.windows(2).any(|w| w[0].id == w[1].id) {
            return Err("duplicate document ID".into());
        }
        let mut ids = Vec::new();
        let mut lengths = Vec::new();
        let mut postings = BTreeMap::<String, Vec<(usize, usize)>>::new();
        for (i, doc) in docs.into_iter().enumerate() {
            let mut counts = BTreeMap::new();
            let mut n = 0;
            for word in tokens(&doc.text) {
                *counts.entry(word).or_insert(0usize) += 1;
                n += 1;
            }
            for (word, count) in counts {
                postings.entry(word).or_default().push((i, count));
            }
            lengths.push(n);
            ids.push(doc.id);
        }
        let avg_len = lengths.iter().sum::<usize>() as f64 / ids.len() as f64;
        if avg_len == 0. {
            return Err("empty lexical index".into());
        }
        Ok(Self {
            ids,
            lengths,
            avg_len,
            postings,
        })
    }

    fn rank(&self, query: &str) -> Vec<usize> {
        let mut scores = vec![0.; self.ids.len()];
        for token in tokens(query).collect::<BTreeSet<_>>() {
            if let Some(hits) = self.postings.get(&token) {
                let idf = (1.
                    + (self.ids.len() as f64 - hits.len() as f64 + 0.5)
                        / (hits.len() as f64 + 0.5))
                    .ln();
                for &(idx, tf) in hits {
                    let tf = tf as f64;
                    let length = 0.25 + 0.75 * self.lengths[idx] as f64 / self.avg_len;
                    scores[idx] += idf * tf * 2.2 / (tf + 1.2 * length);
                }
            }
        }
        let mut ranked = (0..scores.len()).collect::<Vec<_>>();
        ranked.sort_by(|a, b| scores[*b].total_cmp(&scores[*a]).then(a.cmp(b)));
        ranked.truncate(10);
        ranked
    }
}
#[derive(Serialize, Default)]
pub struct Metrics {
    cases: usize,
    recall_at_10: f64,
    mrr_at_10: f64,
    top1: f64,
}
impl Metrics {
    fn add(&mut self, index: &Index, rank: Vec<usize>, positives: &BTreeSet<&String>) {
        self.cases += 1;
        let mut first = None;
        for (position, id) in rank.into_iter().enumerate() {
            if positives.contains(&index.ids[id]) {
                self.recall_at_10 += 1. / positives.len() as f64;
                first.get_or_insert(position);
            }
        }
        self.mrr_at_10 += first.map_or(0., |p| 1. / (p + 1) as f64);
        self.top1 += if first == Some(0) { 1. } else { 0. };
    }
    fn finish(mut self) -> Self {
        let n = self.cases as f64;
        self.recall_at_10 /= n;
        self.mrr_at_10 /= n;
        self.top1 /= n;
        self
    }
}
pub fn evaluate(input: TextInput, split: Split) -> Result<BTreeMap<&'static str, Metrics>, String> {
    let mut groups = BTreeMap::<_, Vec<_>>::new();
    for doc in input.docs {
        groups.entry(doc.kb.clone()).or_default().push(doc);
    }
    let mut indexes = BTreeMap::new();
    for (id, docs) in groups {
        indexes.insert(id, Index::build(docs)?);
    }
    let mut query = Metrics::default();
    let mut recent = Metrics::default();
    for case in input.cases.iter().filter(|c| c.split == split) {
        let idx = indexes.get(&case.kb).ok_or("missing candidate KB")?;
        let positives = case.gold.iter().collect::<BTreeSet<_>>();
        if positives.is_empty()
            || positives
                .iter()
                .any(|id| idx.ids.binary_search(id).is_err())
        {
            return Err("missing gold in candidate set".into());
        }
        query.add(idx, idx.rank(&case.query), &positives);
        let text = case.history[case.history.len().saturating_sub(4)..]
            .iter()
            .map(|t| t.text.as_str())
            .chain(std::iter::once(case.query.as_str()))
            .collect::<Vec<_>>()
            .join("\n");
        recent.add(idx, idx.rank(&text), &positives);
    }
    if query.cases == 0 {
        return Err("no cases for split".into());
    }
    Ok(BTreeMap::from([
        ("bm25_query", query.finish()),
        ("bm25_recent_concat", recent.finish()),
    ]))
}
