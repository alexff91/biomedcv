//! Noise, speckle and contrast. The border of the image is repeated.

use crate::{Error, Image};
use rayon::prelude::*;

/// Index of a neighbour, kept inside the image.
fn near(k: usize, offset: isize, n: usize) -> usize {
    (k as isize + offset).clamp(0, n as isize - 1) as usize
}

/// Weighted sum of neighbours along columns, then along rows.
pub(crate) fn separable(image: &[f32], rows: usize, cols: usize, along_rows: &[f32], along_cols: &[f32]) -> Vec<f32> {
    let half = |k: &[f32]| (k.len() / 2) as isize;
    let mut middle = vec![0f32; image.len()];
    for r in 0..rows {
        for (d, w) in along_rows.iter().enumerate() {
            let from = near(r, d as isize - half(along_rows), rows) * cols;
            for c in 0..cols {
                middle[r * cols + c] += w * image[from + c];
            }
        }
    }
    let mut out = vec![0f32; image.len()];
    for r in 0..rows {
        for c in 0..cols {
            out[r * cols + c] = along_cols.iter().enumerate()
                .map(|(d, w)| w * middle[r * cols + near(c, d as isize - half(along_cols), cols)]).sum();
        }
    }
    out
}

pub(crate) fn gaussian(image: &[f32], rows: usize, cols: usize, sigma: f32) -> Vec<f32> {
    let half = (4.0 * sigma + 0.5) as isize;
    let mut kernel: Vec<f32> = (-half..=half).map(|x| (-(x * x) as f32 / (2.0 * sigma * sigma)).exp()).collect();
    let total: f32 = kernel.iter().sum();
    kernel.iter_mut().for_each(|v| *v /= total);
    separable(image, rows, cols, &kernel, &kernel)
}

/// Median of the 3 x 3 neighbourhood.
pub(crate) fn median3(image: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(image.len());
    for r in 0..rows {
        for c in 0..cols {
            let mut v = [0f32; 9];
            for (k, slot) in v.iter_mut().enumerate() {
                *slot = image[near(r, k as isize / 3 - 1, rows) * cols + near(c, k as isize % 3 - 1, cols)];
            }
            v.sort_by(f32::total_cmp);
            out.push(v[4]);
        }
    }
    out
}

/// Middle value. The input is reordered.
pub(crate) fn median(values: &mut [f32]) -> f32 {
    let n = values.len();
    if n == 0 {
        return 0.0;
    }
    values.sort_by(f32::total_cmp);
    if n % 2 == 1 { values[n / 2] } else { 0.5 * (values[n / 2 - 1] + values[n / 2]) }
}

/// Gaussian blur. `sigma` is the width of the blur in pixels.
pub fn blur(image: &Image<f32>, sigma: f32) -> Result<Image<f32>, Error> {
    if !(sigma > 0.0 && sigma < 1000.0) {
        return Err(Error::Options);
    }
    Ok(Image { values: gaussian(&image.values, image.rows, image.cols, sigma), ..*image })
}

/// Median of a square of 2 * radius + 1 pixels. Removes single wrong pixels and keeps edges.
pub fn median_filter(image: &Image<u8>, radius: usize) -> Result<Image<u8>, Error> {
    if radius == 0 || radius > 100 {
        return Err(Error::Options);
    }
    let (rows, cols, side) = (image.rows, image.cols, radius as isize);
    let half = ((2 * radius + 1) * (2 * radius + 1)) as u32 / 2;
    let mut values = vec![0u8; rows * cols];
    values.par_chunks_mut(cols).enumerate().for_each(|(r, line)| {
        // A histogram slides along the row: one column of pixels leaves, one comes in.
        let mut count = [0u32; 256];
        let column = |c: isize, count: &mut [u32; 256], add: bool| {
            let c = c.clamp(0, cols as isize - 1) as usize;
            for d in -side..=side {
                let slot = &mut count[image.values[near(r, d, rows) * cols + c] as usize];
                *slot = if add { *slot + 1 } else { *slot - 1 };
            }
        };
        (-side..=side).for_each(|c| column(c, &mut count, true));
        for (c, out) in line.iter_mut().enumerate() {
            if c > 0 {
                column(c as isize - side - 1, &mut count, false);
                column(c as isize + side, &mut count, true);
            }
            let mut seen = 0;
            *out = count.iter().position(|n| { seen += n; seen > half }).unwrap_or(255) as u8;
        }
    });
    Ok(Image { values, ..*image })
}

/// Reduces speckle and noise but keeps edges (local Wiener filter).
///
/// Flat areas are smoothed. Areas that vary more than the noise stay as they are.
/// `noise` is the variance of the noise. Without it, the mean local variance is used.
/// For ultrasound, use it on the usual log-compressed image, where speckle is additive.
pub fn despeckle(image: &Image<f32>, radius: usize, noise: Option<f32>) -> Result<Image<f32>, Error> {
    if radius == 0 || radius > 100 || noise.is_some_and(|n| n.is_nan() || n < 0.0) {
        return Err(Error::Options);
    }
    let size = 2 * radius + 1;
    let flat = vec![1.0 / size as f32; size];
    // The mean of the image is removed first, so that squares stay small and exact.
    let shift = image.values.iter().sum::<f32>() / image.values.len() as f32;
    let moved: Vec<f32> = image.values.iter().map(|v| v - shift).collect();
    let square: Vec<f32> = moved.iter().map(|v| v * v).collect();
    let mean = separable(&moved, image.rows, image.cols, &flat, &flat);
    let mut spread = separable(&square, image.rows, image.cols, &flat, &flat);
    spread.iter_mut().zip(&mean).for_each(|(s, m)| *s = (*s - m * m).max(0.0));
    let noise = noise.unwrap_or_else(|| spread.iter().sum::<f32>() / spread.len() as f32);
    let values = moved.iter().zip(&mean).zip(&spread)
        .map(|((v, m), s)| shift + if *s > noise { m + (s - noise) / s * (v - m) } else { *m }).collect();
    Ok(Image { values, ..*image })
}

/// Stretches the contrast to 8 bits. `low` and `high` are percentiles, for example 1 and 99.
///
/// Values that are not finite numbers become 0.
pub fn stretch(image: &Image<f32>, low: f32, high: f32) -> Result<Image<u8>, Error> {
    if !(0.0 <= low && low < high && high <= 100.0) {
        return Err(Error::Options);
    }
    let mut sorted: Vec<f32> = image.values.iter().copied().filter(|v| v.is_finite()).collect();
    if sorted.is_empty() {
        return Ok(image.map(|_| 0));
    }
    sorted.sort_by(f32::total_cmp);
    let at = |p: f32| {
        let place = p as f64 / 100.0 * (sorted.len() - 1) as f64;
        let (k, part) = (place as usize, (place % 1.0) as f32);
        sorted[k] + part * (sorted[(k + 1).min(sorted.len() - 1)] - sorted[k])
    };
    let (from, to) = (at(low), at(high));
    Ok(image.map(|v| {
        if !v.is_finite() || to <= from { 0 } else { ((v - from) / (to - from) * 255.0).clamp(0.0, 255.0).round() as u8 }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noisy(rows: usize, cols: usize) -> Image<f32> {
        let mut state = 7u32;
        let values = (0..rows * cols).map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            100.0 + (state >> 24) as f32 / 16.0
        }).collect();
        Image::new(rows, cols, values).unwrap()
    }

    #[test]
    fn blur_keeps_the_sum_of_a_point() {
        let mut image = Image::new(41, 41, vec![0f32; 41 * 41]).unwrap();
        image.values[20 * 41 + 20] = 1.0;
        let out = blur(&image, 2.0).unwrap();
        assert!((out.values.iter().sum::<f32>() - 1.0).abs() < 1e-4);
        assert_eq!(blur(&image, 0.0), Err(Error::Options));
        assert_eq!(blur(&image, f32::NAN), Err(Error::Options));
    }

    #[test]
    fn median_removes_one_wrong_pixel() {
        let mut image = Image::new(9, 9, vec![50u8; 81]).unwrap();
        image.values[40] = 255;
        assert!(median_filter(&image, 1).unwrap().values.iter().all(|v| *v == 50));
        assert_eq!(median_filter(&image, 0), Err(Error::Options));
    }

    #[test]
    fn despeckle_smooths_flat_areas_and_keeps_edges() {
        let mut image = noisy(40, 40);
        image.values.iter_mut().enumerate().for_each(|(k, v)| if k % 40 >= 20 { *v += 200.0 });
        let out = despeckle(&image, 2, Some(25.0)).unwrap();
        let spread = |i: &Image<f32>| (0..10).map(|c| (i.values[20 * 40 + c] - 108.0).powi(2)).sum::<f32>();
        assert!(spread(&out) < 0.3 * spread(&image));
        assert!(out.values[20 * 40 + 20] - out.values[20 * 40 + 19] > 150.0);
    }

    #[test]
    fn stretch_uses_the_full_range_and_accepts_bad_values() {
        let image = Image::new(1, 5, vec![1.0, 2.0, 3.0, f32::NAN, f32::INFINITY]).unwrap();
        assert_eq!(stretch(&image, 0.0, 100.0).unwrap().values, [0, 128, 255, 0, 0]);
        assert!(stretch(&image.map(|_| 4.0), 1.0, 99.0).unwrap().values.iter().all(|v| *v == 0));
        assert_eq!(stretch(&image, 99.0, 1.0), Err(Error::Options));
    }
}
