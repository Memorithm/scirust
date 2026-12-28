use crate::certify::CertifiedBounds;
use serde::{Deserialize, Serialize};

/// The action the agent can take.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub enum Action {
    Long,
    Short,
    Flat,
}

impl Action {
    pub fn from_prediction(pred: f32, threshold: f32) -> Self {
        if pred > threshold
        {
            Action::Long
        }
        else if pred < -threshold
        {
            Action::Short
        }
        else
        {
            Action::Flat
        }
    }

    pub fn label(&self) -> &'static str {
        match self
        {
            Action::Long => "LONG",
            Action::Short => "SHORT",
            Action::Flat => "FLAT",
        }
    }
}

/// A certified prediction — produced by SciRust, before any LLM involvement.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CertifiedPrediction {
    pub symbol: String,
    pub action: Action,
    pub raw_prediction: f32,
    pub bounds: CertifiedBounds,
    pub feature_attribution: std::collections::BTreeMap<String, f32>,
    pub snapshot_fingerprint: String,
    pub weights_fingerprint: String,
    pub last_close: f32,
}
