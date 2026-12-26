//! Agreement between an area that was found and the true area, and image quality.

use crate::{segment, Error, Image};

/// Dice score: 1 means the same area, 0 means nothing in common. Two empty areas give 1.
pub fn dice(found: &[bool], truth: &[bool]) -> Result<f64, Error> {
    if found.len() != truth.len() {
        return Err(Error::Shape);
    }
    let both = found.iter().zip(truth).filter(|(a, b)| **a && **b).count();
    let sum = found.iter().chain(truth).filter(|v| **v).count();
    Ok(if sum == 0 { 1.0 } else { 2.0 * both as f64 / sum as f64 })
}

/// Chance that a random point inside the true area has a higher score than a random point outside.
///
/// 0.5 is a guess and 1 is perfect. Returns nothing if one of the two groups is empty.
pub fn auc(score: &[f32], truth: &[bool]) -> Result<Option<f64>, Error> {
    if score.len() != truth.len() {
        return Err(Error::Shape);
    }
    let mut order: Vec<usize> = (0..score.len()).collect();
    order.sort_by(|a, b| score[*a].total_cmp(&score[*b]));
    let (mut ranks, mut i) = (0.0, 0);
    while i < order.len() {
        // Equal scores share their mean rank.
        let mut j = i;
        while j < order.len() && score[order[j]] == score[order[i]] {
            j += 1;
        }
        let inside = order[i..j].iter().filter(|k| truth[**k]).count();
        ranks += inside as f64 * (i + j + 1) as f64 / 2.0;
        i = j.max(i + 1);
    }
    let inside = truth.iter().filter(|v| **v).count() as f64;
    let outside = truth.len() as f64 - inside;
    Ok((inside > 0.0 && outside > 0.0).then(|| (ranks - inside * (inside + 1.0) / 2.0) / (inside * outside)))
}

/// Counts of right and wrong pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Counts {
    pub true_positive: usize,
    pub false_positive: usize,
    pub false_negative: usize,
    pub true_negative: usize,
}

impl Counts {
    pub fn new(found: &[bool], truth: &[bool]) -> Result<Self, Error> {
        if found.len() != truth.len() {
            return Err(Error::Shape);
        }
        let count = |f: bool, t: bool| found.iter().zip(truth).filter(|(a, b)| **a == f && **b == t).count();
        Ok(Self { true_positive: count(true, true), false_positive: count(true, false),
                  false_negative: count(false, true), true_negative: count(false, false) })
    }

    /// Share of the true area that was found. Nothing if there is no true area.
    pub fn sensitivity(&self) -> Option<f64> {
        share(self.true_positive, self.false_negative)
    }

    /// Share of the rest that was left out correctly. Nothing if there is no rest.
    pub fn specificity(&self) -> Option<f64> {
        share(self.true_negative, self.false_positive)
    }

    /// Share of the found area that is right. Nothing if nothing was found.
    pub fn precision(&self) -> Option<f64> {
        share(self.true_positive, self.false_positive)
    }

    /// Common area divided by the joint area. Two empty areas give 1.
    pub fn iou(&self) -> f64 {
        share(self.true_positive, self.false_positive + self.false_negative).unwrap_or(1.0)
    }
}

fn share(part: usize, rest: usize) -> Option<f64> {
    (part + rest > 0).then(|| part as f64 / (part + rest) as f64)
}

/// Distances between the borders of two areas, in the unit of `spacing`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BorderDistance {
    /// The largest distance (Hausdorff distance).
    pub largest: f64,
    /// 95% of the border is closer than this. Less sensitive to single wrong pixels.
    pub percentile_95: f64,
    pub mean: f64,
}

/// Compares two borders. `spacing` is the size of a pixel (height, width), for example in millimetres.
/// Returns nothing if one of the areas is empty.
pub fn border_distance(found: &Image<bool>, truth: &Image<bool>, spacing: (f64, f64)) -> Result<Option<BorderDistance>, Error> {
    found.same_size(truth)?;
    let (a, b) = (border(found), border(truth));
    let to_a = segment::distance(&a.map(|v| !v), spacing)?;
    let to_b = segment::distance(&b.map(|v| !v), spacing)?;
    let along = |line: &Image<bool>, to: &Image<f64>| -> Vec<f64> {
        line.values.iter().zip(&to.values).filter(|(v, _)| **v).map(|(_, d)| *d).collect()
    };
    Ok(BorderDistance::from_both(along(&a, &to_b), along(&b, &to_a)))
}

impl BorderDistance {
    /// From the distances in both directions. Nothing if one of the areas is empty.
    pub(crate) fn from_both(mut there: Vec<f64>, back: Vec<f64>) -> Option<Self> {
        if there.is_empty() || back.is_empty() {
            return None;
        }
        there.extend(back);
        there.sort_by(f64::total_cmp);
        let place = 0.95 * (there.len() - 1) as f64;
        let (k, part) = (place as usize, place % 1.0);
        let next = there[(k + 1).min(there.len() - 1)];
        Some(Self {
            largest: there[there.len() - 1],
            percentile_95: there[k] + part * (next - there[k]),
            mean: there.iter().sum::<f64>() / there.len() as f64,
        })
    }
}

/// Pixels of the area with a direct neighbour outside it. The edge of the image counts as outside.
fn border(mask: &Image<bool>) -> Image<bool> {
    let (rows, cols) = (mask.rows, mask.cols);
    let values = (0..rows * cols).map(|k| {
        let (r, c) = (k / cols, k % cols);
        mask.values[k] && (r == 0 || c == 0 || r + 1 == rows || c + 1 == cols
            || !mask.values[k - 1] || !mask.values[k + 1] || !mask.values[k - cols] || !mask.values[k + cols])
    }).collect();
    Image { rows, cols, values }
}

/// Peak signal-to-noise ratio in decibels. Equal images give infinity.
/// `range` is the difference between the largest and the smallest possible value, 255 for 8 bits.
pub fn psnr(image: &Image<f32>, reference: &Image<f32>, range: f64) -> Result<f64, Error> {
    image.same_size(reference)?;
    if range.is_nan() || range <= 0.0 {
        return Err(Error::Options);
    }
    let error: f64 = image.values.iter().zip(&reference.values).map(|(a, b)| (*a as f64 - *b as f64).powi(2)).sum::<f64>()
        / image.values.len() as f64;
    Ok(10.0 * (range * range / error).log10())
}

/// Structural similarity (SSIM) with windows of 7 x 7 pixels: 1 means equal images.
pub fn ssim(image: &Image<f32>, reference: &Image<f32>, range: f64) -> Result<f64, Error> {
    const SIDE: usize = 7;
    image.same_size(reference)?;
    if image.rows < SIDE || image.cols < SIDE {
        return Err(Error::Shape);
    }
    if range.is_nan() || range <= 0.0 {
        return Err(Error::Options);
    }
    let (c1, c2, n) = ((0.01 * range).powi(2), (0.03 * range).powi(2), (SIDE * SIDE) as f64);
    let (rows, cols) = (image.rows - SIDE + 1, image.cols - SIDE + 1);
    let mut total = 0.0;
    for r in 0..rows {
        for c in 0..cols {
            let (mut a, mut b, mut aa, mut bb, mut ab) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for y in r..r + SIDE {
                let line = y * image.cols + c;
                for (p, q) in image.values[line..line + SIDE].iter().zip(&reference.values[line..line + SIDE]) {
                    let (p, q) = (*p as f64, *q as f64);
                    a += p;
                    b += q;
                    aa += p * p;
                    bb += q * q;
                    ab += p * q;
                }
            }
            let (ma, mb) = (a / n, b / n);
            let (va, vb, vab) = ((aa - n * ma * ma) / (n - 1.0), (bb - n * mb * mb) / (n - 1.0), (ab - n * ma * mb) / (n - 1.0));
            total += (2.0 * ma * mb + c1) * (2.0 * vab + c2) / ((ma * ma + mb * mb + c1) * (va + vb + c2));
        }
    }
    Ok(total / (rows * cols) as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_scores() {
        assert_eq!(dice(&[true, true, false], &[true, false, false]), Ok(2.0 / 3.0));
        assert_eq!(dice(&[false], &[false]), Ok(1.0));
        assert_eq!(auc(&[0.1, 0.2, 0.3, 0.4], &[false, false, true, true]), Ok(Some(1.0)));
        assert_eq!(auc(&[1.0, 1.0], &[false, true]), Ok(Some(0.5)));
        assert_eq!(auc(&[1.0], &[true]), Ok(None));
        assert_eq!(auc(&[1.0], &[]), Err(Error::Shape));
    }

    #[test]
    fn counts_and_shares() {
        let c = Counts::new(&[true, true, false, false], &[true, false, true, false]).unwrap();
        assert_eq!((c.true_positive, c.false_positive, c.false_negative, c.true_negative), (1, 1, 1, 1));
        assert_eq!((c.sensitivity(), c.specificity(), c.precision(), c.iou()), (Some(0.5), Some(0.5), Some(0.5), 1.0 / 3.0));
        let empty = Counts::new(&[false], &[false]).unwrap();
        assert_eq!((empty.sensitivity(), empty.precision(), empty.iou()), (None, None, 1.0));
    }

    #[test]
    fn border_distance_uses_the_pixel_size() {
        let point = |k: usize| Image::new(5, 5, (0..25).map(|i| i == k).collect()).unwrap();
        let d = border_distance(&point(6), &point(17), (0.5, 2.0)).unwrap().unwrap();
        assert!((d.largest - 1f64.hypot(2.0)).abs() < 1e-12 && d.largest == d.mean);
        assert_eq!(border_distance(&point(6), &point(99), (1.0, 1.0)), Ok(None));
    }

    #[test]
    fn quality_of_equal_and_different_images() {
        let a = Image::new(9, 9, (0..81).map(|v| v as f32).collect()).unwrap();
        assert_eq!(psnr(&a, &a, 255.0), Ok(f64::INFINITY));
        assert!((ssim(&a, &a, 255.0).unwrap() - 1.0).abs() < 1e-12);
        assert!((psnr(&a.map(|v| v + 1.0), &a, 255.0).unwrap() - 48.1308).abs() < 1e-3);
        assert_eq!(ssim(&a, &a, 0.0), Err(Error::Options));
    }
}
