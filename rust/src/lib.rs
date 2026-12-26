//! Motion and deformation in biomedical images, with a confidence for every result.
//!
//! - [`motion`]: movement between two images
//! - [`strain`]: how much tissue is deformed, from one or many pairs of frames
//! - [`approach`]: is an object coming closer, and when would it arrive
//! - [`measure`]: agreement between an area that was found and the true area
//!
//! This is research code. It is not a medical device and not a safety system.

pub mod approach;
mod filter;
pub mod measure;
pub mod motion;
pub mod strain;

/// Values on a regular grid. Point (i, j) lies at pixel (i * step, j * step).
#[derive(Clone, Debug, PartialEq)]
pub struct Grid<T> {
    pub rows: usize,
    pub cols: usize,
    pub step: usize,
    /// Row by row, `rows * cols` values.
    pub values: Vec<T>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The sizes do not fit each other.
    Shape,
    /// An option is outside its allowed range.
    Options,
    /// There are too few trusted points for an answer.
    TooFewPoints,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::Shape => "the sizes do not fit each other",
            Error::Options => "an option is outside its allowed range",
            Error::TooFewPoints => "too few trusted points",
        })
    }
}

impl std::error::Error for Error {}
