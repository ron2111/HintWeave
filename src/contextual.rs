//! Contextual pooling: one encoder pass over the history text and the question, pooled over the
//! question's tokens only. History reaches those tokens through attention without diluting the
//! mean, which beat literal concatenation in docs/contextual-pooling.md.
//!
//! No model runs here. Build an [`Input`], tokenize [`Input::text`] and run the encoder once, then
//! give [`Input::pool`] each token's last byte offset and the token states. Offsets are byte
//! offsets because Rust tokenizers report bytes, where Python's report characters. When only
//! cached turn vectors exist, use [`crate::enrich`] instead.

use crate::MAX_DENSE_DIMENSION;
use serde::{Deserialize, Serialize};
use std::{error, fmt, ops::Range};

/// Joins the history texts and the question, as the published TopiOCQA full-history string does.
pub const SEPARATOR: &str = " [SEP] ";

/// History texts and the question joined by [`SEPARATOR`], with the byte range of each.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Input {
    text: String,
    spans: Vec<Range<usize>>,
}

/// Token counts by segment. History tokens shape the question's states but are not pooled.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Trace {
    /// Tokens from each history text, oldest first. Zero means the token window cut the text
    /// away, or the text has no tokens.
    pub history_tokens: Vec<usize>,
    pub question_tokens: usize,
    /// Special and prompt prefix tokens, pooled with the question as ZeCo keeps `[CLS]`.
    pub special_tokens: usize,
    /// Tokens of the separators between texts, never pooled.
    pub separator_tokens: usize,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Pooled {
    /// Unit-length query vector for the caller's index.
    pub vector: Vec<f32>,
    pub trace: Trace,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    EmptyQuestion,
    /// History text `index`, counted from the oldest, contains `[SEP]`.
    SeparatorInHistory {
        index: usize,
    },
    SeparatorInQuestion,
    OffsetOutOfRange,
    NoQuestionTokens,
    InvalidStates,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyQuestion => write!(f, "the question is empty"),
            Self::SeparatorInHistory { index } => write!(
                f,
                "history text {index} contains [SEP]; remove it, since it would blur where one text ends and the next begins"
            ),
            Self::SeparatorInQuestion => write!(
                f,
                "the question contains [SEP]; remove it, since it would blur where the history ends and the question begins"
            ),
            Self::OffsetOutOfRange => write!(
                f,
                "a token offset lies outside the input text; pass byte offsets into Input::text without the prompt prefix"
            ),
            Self::NoQuestionTokens => write!(f, "no question token reached the encoder"),
            Self::InvalidStates => write!(
                f,
                "token states must be tokens times dimension finite values with a nonzero pooled sum"
            ),
        }
    }
}

impl error::Error for Error {}

impl Input {
    /// History texts are oldest first. Rejects a blank question, which leaves nothing to pool, and
    /// any text containing `[SEP]`: two conversations could then join to the same text, and
    /// MiniLM's tokenizer reads `[SEP]` as its separator token.
    pub fn new<S: AsRef<str>>(history: &[S], question: &str) -> Result<Self, Error> {
        if question.trim().is_empty() {
            return Err(Error::EmptyQuestion);
        }
        let mut text = String::new();
        let mut spans = Vec::with_capacity(history.len() + 1);
        for (index, part) in history
            .iter()
            .map(AsRef::as_ref)
            .chain([question])
            .enumerate()
        {
            if part.contains("[SEP]") {
                return Err(if index < history.len() {
                    Error::SeparatorInHistory { index }
                } else {
                    Error::SeparatorInQuestion
                });
            }
            if index > 0 {
                text.push_str(SEPARATOR);
            }
            spans.push(text.len()..text.len() + part.len());
            text.push_str(part);
        }
        Ok(Self { text, spans })
    }

    /// The text to tokenize. An encoder prompt prefix such as `query: ` goes in front of it.
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Mean of the states of the question's tokens and the special tokens, L2-normalized, as
    /// `pooled()` in experiments/contextual-pooling/ctxpool_v5.py computes it.
    ///
    /// `last_bytes[i]` is the offset in [`Self::text`] of token `i`'s last byte (its end offset
    /// minus one, minus the prompt prefix length), or `None` for special and prefix tokens. The
    /// last byte decides a token's text because sentencepiece offsets include the leading space,
    /// which belongs to the separator. `states` holds one row of `dimension` values per token.
    pub fn pool(
        &self,
        last_bytes: &[Option<usize>],
        states: &[f32],
        dimension: usize,
    ) -> Result<Pooled, Error> {
        if !(1..=MAX_DENSE_DIMENSION).contains(&dimension)
            || states.len() != last_bytes.len() * dimension
            || states.iter().any(|value| !value.is_finite())
        {
            return Err(Error::InvalidStates);
        }
        let question = self.spans.len() - 1;
        let mut trace = Trace {
            history_tokens: vec![0; question],
            question_tokens: 0,
            special_tokens: 0,
            separator_tokens: 0,
        };
        let mut sum = vec![0.0_f64; dimension];
        for (&last, row) in last_bytes.iter().zip(states.chunks_exact(dimension)) {
            match last {
                None => trace.special_tokens += 1,
                Some(byte) if byte >= self.text.len() => return Err(Error::OffsetOutOfRange),
                Some(byte) => {
                    // The question's span ends the text, so the index stays in range.
                    let index = self.spans.partition_point(|span| span.end <= byte);
                    if byte < self.spans[index].start {
                        trace.separator_tokens += 1;
                        continue;
                    }
                    if index < question {
                        trace.history_tokens[index] += 1;
                        continue;
                    }
                    trace.question_tokens += 1;
                }
            }
            for (total, &value) in sum.iter_mut().zip(row) {
                *total += f64::from(value);
            }
        }
        if trace.question_tokens == 0 {
            return Err(Error::NoQuestionTokens);
        }
        // The mean's 1/n scale cancels under L2 normalization, so only the sum is kept.
        let norm = sum.iter().map(|value| value * value).sum::<f64>().sqrt();
        if norm == 0.0 {
            return Err(Error::InvalidStates);
        }
        Ok(Pooled {
            vector: sum.iter().map(|value| (value / norm) as f32).collect(),
            trace,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit(rows: &[[f32; 2]]) -> Vec<f32> {
        let sum = rows.iter().fold([0.0_f64; 2], |a, r| {
            [a[0] + f64::from(r[0]), a[1] + f64::from(r[1])]
        });
        let norm = (sum[0] * sum[0] + sum[1] * sum[1]).sqrt();
        sum.iter().map(|value| (value / norm) as f32).collect()
    }

    #[test]
    fn joins_texts_with_byte_spans_and_rejects_ambiguous_input() {
        let input = Input::new(&["Café", "नमस्ते"], "why?").unwrap();
        assert_eq!(input.text(), "Café [SEP] नमस्ते [SEP] why?");
        assert_eq!(input.spans, [0..5, 12..30, 37..41]);
        assert_eq!(Input::new::<&str>(&[], "why?").unwrap().text(), "why?");
        assert_eq!(Input::new(&[""], "a").unwrap().spans, [0..0, 7..8]);
        assert_eq!(Input::new(&["a"], " \n"), Err(Error::EmptyQuestion));
        assert_eq!(
            Input::new(&["a", "b [SEP] c"], "d"),
            Err(Error::SeparatorInHistory { index: 1 })
        );
        assert_eq!(
            Input::new(&["a [SEP]"], "b"),
            Err(Error::SeparatorInHistory { index: 0 })
        );
        assert_eq!(
            Input::new(&["a"], "b[SEP]"),
            Err(Error::SeparatorInQuestion)
        );
    }

    #[test]
    fn pools_question_and_special_tokens_by_last_byte() {
        // "ab [SEP] cd [SEP] ef": spans 0..2, 9..11 and 18..20.
        let input = Input::new(&["ab", "cd"], "ef").unwrap();
        // Byte 18 stands for a sentencepiece token that starts on the separator's space.
        let last = [
            None,
            Some(1),
            Some(7),
            Some(10),
            Some(16),
            Some(18),
            Some(19),
            None,
        ];
        let rows = [
            [1.0, 0.0],
            [50.0, 50.0],
            [-50.0, 50.0],
            [50.0, -50.0],
            [9.0, 9.0],
            [0.0, 2.0],
            [0.0, 1.0],
            [1.0, 0.0],
        ];
        let states = rows.concat();
        let pooled = input.pool(&last, &states, 2).unwrap();
        assert_eq!(pooled.vector, unit(&[rows[0], rows[5], rows[6], rows[7]]));
        assert_eq!(
            pooled.trace,
            Trace {
                history_tokens: vec![1, 1],
                question_tokens: 2,
                special_tokens: 2,
                separator_tokens: 2,
            }
        );

        let cut = [None, Some(10), Some(19), None];
        let cut_states = [rows[0], rows[3], rows[6], rows[7]].concat();
        assert_eq!(
            input
                .pool(&cut, &cut_states, 2)
                .unwrap()
                .trace
                .history_tokens,
            [0, 1]
        );

        let alone = Input::new::<&str>(&[], "ef").unwrap();
        let plain = [None, Some(0), Some(1), None];
        assert_eq!(
            alone.pool(&plain, &cut_states, 2).unwrap().vector,
            unit(&[rows[0], rows[3], rows[6], rows[7]]),
            "with no history every token is pooled, which is plain mean pooling"
        );
    }

    #[test]
    fn rejects_offsets_and_states_that_do_not_fit() {
        let input = Input::new(&["ab"], "ef").unwrap();
        let states = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0];
        let last = [None, Some(9), None];
        assert!(input.pool(&last, &states, 2).is_ok());
        let fails = |last: &[Option<usize>], states: &[f32], dimension| {
            input.pool(last, states, dimension).unwrap_err()
        };
        assert_eq!(fails(&last, &states[..4], 2), Error::InvalidStates);
        assert_eq!(fails(&last, &states, 0), Error::InvalidStates);
        assert_eq!(fails(&last, &[f32::NAN; 6], 2), Error::InvalidStates);
        assert_eq!(fails(&last, &[0.0; 6], 2), Error::InvalidStates);
        assert_eq!(
            fails(&[None, Some(11), None], &states, 2),
            Error::OffsetOutOfRange
        );
        assert_eq!(
            fails(&[None, Some(1), None], &states, 2),
            Error::NoQuestionTokens
        );
    }
}
