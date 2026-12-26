//! Movement between two images, with a confidence for every point.
//!
//! Each block of the first frame is searched for in the second frame with normalised
//! cross-correlation. The best match gives the movement. The height of the match gives
//! the confidence: a low value means that the movement should not be trusted.

use crate::filter::{gaussian, median3};
use crate::{Error, Grid};
use rayon::prelude::*;

#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// Half size of a block: 8 means blocks of 17 x 17 pixels.
    pub half: usize,
    /// Largest movement that can be found, in pixels.
    pub search: usize,
    /// Distance between tracked points.
    pub step: usize,
}

impl Default for Options {
    fn default() -> Self {
        Self { half: 8, search: 6, step: 4 }
    }
}

/// One tracked point: movement down, movement right, and match quality from 0 to 1.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Motion {
    pub down: f32,
    pub right: f32,
    pub confidence: f32,
}

/// Copies the frame and repeats its border, so that blocks near the edge stay inside.
fn pad(frame: &[u8], height: usize, width: usize, margin: usize) -> Vec<u8> {
    let clamp = |v: usize, n: usize| v.saturating_sub(margin).min(n - 1);
    let mut out = Vec::with_capacity((height + 2 * margin) * (width + 2 * margin));
    for r in 0..height + 2 * margin {
        let row = clamp(r, height) * width;
        out.extend((0..width + 2 * margin).map(|c| frame[row + clamp(c, width)]));
    }
    out
}

/// Running totals of the values and of their squares, for the sum of any block in four reads.
fn totals(frame: &[u8], stride: usize) -> Vec<(u64, u64)> {
    let rows = frame.len() / stride;
    let mut out = vec![(0u64, 0u64); (rows + 1) * (stride + 1)];
    for r in 0..rows {
        let (mut sum, mut square) = (0u64, 0u64);
        for c in 0..stride {
            let v = frame[r * stride + c] as u64;
            sum += v;
            square += v * v;
            let above = out[r * (stride + 1) + c + 1];
            out[(r + 1) * (stride + 1) + c + 1] = (above.0 + sum, above.1 + square);
        }
    }
    out
}

/// Sum and sum of squares of the block that starts at (row, column).
fn block_sums(t: &[(u64, u64)], stride: usize, row: usize, col: usize, size: usize) -> (i64, i64) {
    let at = |r: usize, c: usize| t[r * (stride + 1) + c];
    let (a, b, c, d) = (at(row, col), at(row, col + size), at(row + size, col), at(row + size, col + size));
    ((a.0 + d.0 - b.0 - c.0) as i64, (a.1 + d.1 - b.1 - c.1) as i64)
}

/// Position of a peak between pixels, from the values around it.
fn peak(left: f32, centre: f32, right: f32) -> f32 {
    let bottom = left - 2.0 * centre + right;
    if bottom.abs() < 1e-9 { 0.0 } else { (0.5 * (left - right) / bottom).clamp(-0.5, 0.5) }
}

/// Tracks a grid of points from `first` to `second`. Frames are stored row by row.
///
/// The result has `height.div_ceil(step)` rows and `width.div_ceil(step)` columns.
pub fn track(first: &[u8], second: &[u8], height: usize, width: usize, o: Options)
    -> Result<Grid<Motion>, Error>
{
    // Larger blocks could overflow the whole-number sums.
    if o.step == 0 || o.search == 0 || o.half > 127 {
        return Err(Error::Options);
    }
    if height == 0 || width == 0 || first.len() != height * width || second.len() != first.len() {
        return Err(Error::Shape);
    }
    let margin = o.half + o.search;
    let stride = width + 2 * margin;
    let a = pad(first, height, width, margin);
    let b = pad(second, height, width, margin);
    let (rows, cols) = (height.div_ceil(o.step), width.div_ceil(o.step));
    let size = 2 * o.half + 1;
    let range = 2 * o.search + 1;
    let count = (size * size) as i64;
    let (total_a, total_b) = (totals(&a, stride), totals(&b, stride));

    let mut out = vec![Motion::default(); rows * cols];
    out.par_chunks_mut(cols).enumerate().for_each(|(i, line)| {
        let mut score = vec![0f32; range * range];
        for (j, point) in line.iter_mut().enumerate() {
            let (top, left) = (i * o.step + o.search, j * o.step + o.search);
            let (sum_a, square_a) = block_sums(&total_a, stride, top, left, size);
            let energy = count * square_a - sum_a * sum_a;

            for (k, s) in score.iter_mut().enumerate() {
                let (y, x) = (i * o.step + k / range, j * o.step + k % range);
                let (sum_b, square_b) = block_sums(&total_b, stride, y, x, size);
                let spread = count * square_b - sum_b * sum_b;
                // An area without texture cannot be tracked: its score stays zero.
                if energy == 0 || spread == 0 {
                    *s = 0.0;
                    continue;
                }
                // Whole numbers let the compiler use vector instructions here.
                let mut cross = 0i64;
                for r in 0..size {
                    let p = &a[(top + r) * stride + left..][..size];
                    let q = &b[(y + r) * stride + x..][..size];
                    cross += p.iter().zip(q).map(|(p, q)| *p as i32 * *q as i32).sum::<i32>() as i64;
                }
                let shared = (count * cross - sum_a * sum_b) as f64;
                *s = (shared / (energy as f64 * spread as f64).sqrt()) as f32;
            }

            // Ties go to the smallest movement, so flat areas report "no movement".
            let middle = o.search * range + o.search;
            let mut best = middle;
            for k in 0..score.len() {
                if score[k] > score[best] {
                    best = k;
                }
            }
            let (y, x) = (best / range, best % range);
            let sub_y = if y > 0 && y + 1 < range {
                peak(score[best - range], score[best], score[best + range])
            } else { 0.0 };
            let sub_x = if x > 0 && x + 1 < range {
                peak(score[best - 1], score[best], score[best + 1])
            } else { 0.0 };
            *point = Motion {
                down: y as f32 + sub_y - o.search as f32,
                right: x as f32 + sub_x - o.search as f32,
                confidence: score[best].clamp(0.0, 1.0),
            };
        }
    });
    Ok(Grid { rows, cols, step: o.step, values: out })
}

/// Points with low confidence take the movement of trusted neighbours.
///
/// Near neighbours count most. Wider and wider areas are used where nothing near is trusted.
/// Points with confidence at or below `start` are not trusted at all. The confidence is not changed.
pub fn fill_unsure(found: &Grid<Motion>, start: f32) -> Grid<Motion> {
    let (rows, cols) = (found.rows, found.cols);
    let weight: Vec<f32> = found.values.iter()
        .map(|m| ((m.confidence - start) / (1.0 - start)).clamp(0.0, 1.0).powi(2)).collect();
    let moved = |pick: fn(&Motion) -> f32| -> Vec<f32> {
        let plane: Vec<f32> = found.values.iter().map(pick).collect();
        median3(&plane, rows, cols).iter().zip(&weight).map(|(v, w)| v * w).collect()
    };
    let sources = [moved(|m| m.down), moved(|m| m.right), weight];
    let mut sums = sources.clone();
    for level in 1..=5 {
        let (sigma, share) = (2f32.powi(level), 0.1f32.powi(level));
        for (sum, source) in sums.iter_mut().zip(&sources) {
            let wide = gaussian(source, rows, cols, sigma);
            sum.iter_mut().zip(wide).for_each(|(s, v)| *s += share * v);
        }
    }
    let values = found.values.iter().enumerate().map(|(k, m)| {
        let total = sums[2][k] + 1e-12;
        Motion { down: sums[0][k] / total, right: sums[1][k] / total, confidence: m.confidence }
    }).collect();
    Grid { rows, cols, step: found.step, values }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Random texture, moved by whole pixels.
    fn frame(down: i64, right: i64) -> Vec<u8> {
        (0..64i64 * 64).map(|k| {
            let (r, c) = (k / 64 - down, k % 64 - right);
            let mut v = (r.wrapping_mul(374_761_393) ^ c.wrapping_mul(668_265_263)) as u64;
            v = (v ^ (v >> 13)).wrapping_mul(1_274_126_177);
            (v >> 16) as u8
        }).collect()
    }

    #[test]
    fn finds_a_known_movement() {
        let found = track(&frame(0, 0), &frame(3, -2), 64, 64, Options::default()).unwrap().values;
        let centre = found[8 * 16 + 8];
        assert!((centre.down - 3.0).abs() < 0.1 && (centre.right + 2.0).abs() < 0.1, "{centre:?}");
        assert!(centre.confidence > 0.99);
    }

    #[test]
    fn a_flat_area_has_no_movement_and_no_confidence() {
        let flat = vec![100u8; 64 * 64];
        let found = track(&flat, &flat, 64, 64, Options::default()).unwrap();
        assert!(found.values.iter().all(|m| *m == Motion::default()));
    }

    #[test]
    fn wrong_input_is_an_error() {
        assert_eq!(track(&[0; 9], &[0; 8], 3, 3, Options::default()), Err(Error::Shape));
        let zero = Options { step: 0, ..Options::default() };
        assert_eq!(track(&[0; 9], &[0; 9], 3, 3, zero), Err(Error::Options));
    }

    #[test]
    fn unsure_points_follow_trusted_neighbours() {
        let mut values = vec![Motion { down: 2.0, right: -1.0, confidence: 0.9 }; 100];
        for v in &mut values[42..48] {
            *v = Motion { down: -5.0, right: 5.0, confidence: 0.1 };
        }
        let filled = fill_unsure(&Grid { rows: 10, cols: 10, step: 4, values }, 0.5);
        assert!(filled.values.iter().all(|m| (m.down - 2.0).abs() < 0.8 && (m.right + 1.0).abs() < 0.8));
        assert_eq!(filled.values[45].confidence, 0.1);
    }
}
