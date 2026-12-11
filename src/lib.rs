//! HintWeave builds one contextual dense-cosine query without changing the index.
//!
//! The caller owns the embeddings and supplies an exact embedding-configuration
//! identity. No text, network, native encoder, or retrieval service is required.
//! When the history text is available, [`contextual`] pools one encoder pass that
//! the caller runs; it loads no model either.

pub mod contextual;
pub mod eval;
pub mod fixture;
mod scorer;
mod train;

pub use scorer::{
    cosine, enrich, Checkpoint, CorrectionDisposition, Decay, EmbeddingSpec, Enriched, Error,
    Fallback, Request, Role, Trace, Turn, TurnDisposition, TurnTrace, MAX_DENSE_DIMENSION,
    MAX_HISTORY,
};
pub use train::{train, DocumentVector, TrainConfig, TrainingExample, TrainingReport};
