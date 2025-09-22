// src/error.rs

use thiserror::Error;

pub type PaddleOcrResult<T> = Result<T, PaddleOcrError>;

#[derive(Debug, Error)]
pub enum PaddleOcrError {
    #[error(transparent)]
    IoError(#[from] std::io::Error),

    #[error(transparent)]
    OrtError(#[from] ort::Error),

    #[error(transparent)]
    ShapeError(#[from] ndarray::ShapeError),

    #[error("{0}")]
    Custom(String),
}

impl PaddleOcrError {
    pub fn custom(s: impl Into<String>) -> Self {
        Self::Custom(s.into())
    }
}