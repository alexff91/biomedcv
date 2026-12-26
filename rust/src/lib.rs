//! Computer vision for biomedical images, with a confidence for the results.
//!
//! - [`motion`]: movement between two images
//! - [`strain`]: how much tissue is deformed, from one or many pairs of frames
//! - [`approach`]: is an object coming closer, and when would it arrive
//! - [`filter`]: noise, speckle and contrast
//! - [`segment`]: threshold, areas, touching cells
//! - [`register`]: align two images of the same thing
//! - [`volume`]: CT and MRI in three dimensions, in millimetres
//! - [`measure`]: agreement between an area that was found and the true area, image quality
//!
//! This is research code. It is not a medical device and not a safety system.

pub mod approach;
pub mod filter;
pub mod measure;
pub mod motion;
pub mod register;
pub mod segment;
pub mod strain;
pub mod volume;

/// An image or a mask, stored row by row.
#[derive(Clone, Debug, PartialEq)]
pub struct Image<T> {
    pub rows: usize,
    pub cols: usize,
    pub values: Vec<T>,
}

impl<T> Image<T> {
    pub fn new(rows: usize, cols: usize, values: Vec<T>) -> Result<Self, Error> {
        if rows == 0 || cols == 0 || rows.checked_mul(cols) != Some(values.len()) {
            return Err(Error::Shape);
        }
        Ok(Self { rows, cols, values })
    }

    /// A new image of the same size.
    pub fn map<U>(&self, f: impl FnMut(&T) -> U) -> Image<U> {
        Image { rows: self.rows, cols: self.cols, values: self.values.iter().map(f).collect() }
    }

    fn same_size<U>(&self, other: &Image<U>) -> Result<(), Error> {
        if (self.rows, self.cols) == (other.rows, other.cols) { Ok(()) } else { Err(Error::Shape) }
    }
}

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
    /// The two images could not be aligned.
    NoAlignment,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::Shape => "the sizes do not fit each other",
            Error::Options => "an option is outside its allowed range",
            Error::TooFewPoints => "too few trusted points",
            Error::NoAlignment => "the two images could not be aligned",
        })
    }
}

impl std::error::Error for Error {}
