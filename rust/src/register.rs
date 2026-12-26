//! Alignment of two images of the same thing, for example two visits of one patient.

use crate::filter::gaussian;
use crate::{Error, Image};
use rayon::prelude::*;

/// Which movements are allowed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Only a shift.
    Shift,
    /// Shift and rotation.
    Rigid,
    /// Shift, rotation, scale and shear.
    Affine,
}

/// Position in the moving image for a pixel (r, c) of the fixed image:
/// row = m[0] * r + m[1] * c + m[2], column = m[3] * r + m[4] * c + m[5].
pub type Matrix = [f64; 6];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Alignment {
    pub matrix: Matrix,
    /// Correlation of the two images after the alignment, at most 1. Do not trust low values.
    /// A high value is not enough: smooth images look alike in many positions. See `error`.
    pub confidence: f64,
    /// Expected error at the worst corner of the image, in pixels (standard error).
    pub error: f64,
    /// Share of the fixed image that is covered by the moving image.
    pub overlap: f64,
}

/// Value between pixels, or nothing outside the image.
fn sample(image: &[f32], rows: usize, cols: usize, r: f64, c: f64) -> Option<f64> {
    if !(r >= 0.0 && c >= 0.0 && r <= (rows - 1) as f64 && c <= (cols - 1) as f64) {
        return None;
    }
    let (y, x) = (r as usize, c as usize);
    let (fr, fc) = (r - y as f64, c - x as f64);
    let (y1, x1) = ((y + 1).min(rows - 1), (x + 1).min(cols - 1));
    let at = |y: usize, x: usize| image[y * cols + x] as f64;
    Some((1.0 - fr) * ((1.0 - fc) * at(y, x) + fc * at(y, x1)) + fr * ((1.0 - fc) * at(y1, x) + fc * at(y1, x1)))
}

/// Moves an image: pixel (r, c) of the result comes from the position given by `matrix`.
/// Places outside the image get `outside`.
pub fn warp(image: &Image<f32>, matrix: &Matrix, rows: usize, cols: usize, outside: f32) -> Result<Image<f32>, Error> {
    if rows == 0 || cols == 0 {
        return Err(Error::Shape);
    }
    let mut values = vec![0f32; rows * cols];
    values.par_chunks_mut(cols).enumerate().for_each(|(r, line)| {
        for (c, out) in line.iter_mut().enumerate() {
            let (y, x) = place(matrix, r as f64, c as f64);
            *out = sample(&image.values, image.rows, image.cols, y, x).map_or(outside, |v| v as f32);
        }
    });
    Ok(Image { rows, cols, values })
}

fn place(m: &Matrix, r: f64, c: f64) -> (f64, f64) {
    (m[0] * r + m[1] * c + m[2], m[3] * r + m[4] * c + m[5])
}

/// Values between pixels are only an estimate. This limits the accuracy to about 5% of a pixel,
/// however clear the image is. The share was measured on images with a known movement.
pub(crate) const BETWEEN: f64 = 0.05;

/// Finds the movement that makes `moving` look like `fixed`.
///
/// The brightness may differ by a factor and an offset. The images must come from the same kind
/// of scanner: this method does not align CT with MRI. Works for shifts up to about a quarter of
/// the image and rotations up to about 15 degrees.
pub fn align(fixed: &Image<f32>, moving: &Image<f32>, kind: Kind) -> Result<Alignment, Error> {
    if fixed.rows.min(fixed.cols).min(moving.rows).min(moving.cols) < 16 {
        return Err(Error::Shape);
    }
    if fixed.values.iter().chain(&moving.values).any(|v| !v.is_finite()) {
        return Err(Error::Options);
    }
    // From a small, blurred copy to the full image.
    let mut levels = vec![(fixed.clone(), moving.clone())];
    while levels.last().is_some_and(|(f, m)| f.rows.min(f.cols).min(m.rows).min(m.cols) >= 48) {
        let (f, m) = levels.last().expect("there is at least one level");
        let next = (half(f), half(m));
        levels.push(next);
    }
    let scale = 0.5f64.powi(levels.len() as i32 - 1);
    // Start with equal centres.
    let start = |a: usize, b: usize| (b as f64 - a as f64) / 2.0 * scale;
    let mut matrix = [1.0, 0.0, start(fixed.rows, moving.rows), 0.0, 1.0, start(fixed.cols, moving.cols)];
    let mut error = f64::INFINITY;
    for (k, (f, m)) in levels.iter().enumerate().rev() {
        let blur = |i: &Image<f32>| Image { values: gaussian(&i.values, i.rows, i.cols, 1.0), ..*i };
        let (f, m) = (blur(f), blur(m));
        if k + 1 == levels.len() {
            matrix = best_shift(&f, &m, matrix);
        }
        // On the small copies fewer freedoms are safer.
        let allowed = if k + 1 == levels.len() && kind == Kind::Affine { Kind::Rigid } else { kind };
        (matrix, error) = refine(&f, &m, matrix, allowed)?;
        if k > 0 {
            // Pixel centres: position p on this level is 2 p + 0.5 on the next.
            let shift = |a: f64, b: f64, t: f64| 2.0 * t + 0.5 - 0.5 * (a + b);
            matrix[2] = shift(matrix[0], matrix[1], matrix[2]);
            matrix[5] = shift(matrix[3], matrix[4], matrix[5]);
        }
    }
    let (confidence, overlap) = agreement(fixed, moving, &matrix);
    if overlap < 0.25 || !confidence.is_finite() {
        return Err(Error::NoAlignment);
    }
    Ok(Alignment { matrix, confidence, error, overlap })
}

/// Half the size: mean of 2 x 2 pixels.
fn half(image: &Image<f32>) -> Image<f32> {
    let (rows, cols) = (image.rows / 2, image.cols / 2);
    let values = (0..rows * cols).map(|k| {
        let at = 2 * (k / cols) * image.cols + 2 * (k % cols);
        0.25 * (image.values[at] + image.values[at + 1] + image.values[at + image.cols] + image.values[at + image.cols + 1])
    }).collect();
    Image { rows, cols, values }
}

/// Correlation and overlap after the movement.
fn agreement(fixed: &Image<f32>, moving: &Image<f32>, matrix: &Matrix) -> (f64, f64) {
    let (mut n, mut a, mut b, mut aa, mut bb, mut ab) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    for (k, v) in fixed.values.iter().enumerate() {
        let (r, c) = place(matrix, (k / fixed.cols) as f64, (k % fixed.cols) as f64);
        if let Some(w) = sample(&moving.values, moving.rows, moving.cols, r, c) {
            let v = *v as f64;
            n += 1.0;
            a += v;
            b += w;
            aa += v * v;
            bb += w * w;
            ab += v * w;
        }
    }
    let spread = (aa / n - (a / n).powi(2)) * (bb / n - (b / n).powi(2));
    let same = if spread > 1e-12 { (ab / n - a / n * (b / n)) / spread.sqrt() } else { f64::NAN };
    (same, n / fixed.values.len() as f64)
}

/// Tries every shift on the smallest copy.
fn best_shift(fixed: &Image<f32>, moving: &Image<f32>, start: Matrix) -> Matrix {
    let range = (fixed.rows.min(fixed.cols) / 3) as isize;
    let tries: Vec<(isize, isize)> = (-range..=range).flat_map(|r| (-range..=range).map(move |c| (r, c))).collect();
    let moved = |d: &(isize, isize)| {
        let mut m = start;
        m[2] += d.0 as f64;
        m[5] += d.1 as f64;
        m
    };
    let score = |d: &(isize, isize)| {
        let (same, overlap) = agreement(fixed, moving, &moved(d));
        // A small overlap can look good by chance.
        if overlap < 0.4 || !same.is_finite() { f64::NEG_INFINITY } else { same * overlap.sqrt() }
    };
    let best = tries.par_iter().map(|d| (score(d), std::cmp::Reverse(d.0.abs() + d.1.abs()), *d))
        .max_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    best.map_or(start, |(_, _, d)| moved(&d))
}

/// Gauss-Newton steps with damping. Brightness factor and offset are solved together with the movement.
fn refine(fixed: &Image<f32>, moving: &Image<f32>, start: Matrix, kind: Kind) -> Result<(Matrix, f64), Error> {
    let centre = ((fixed.rows - 1) as f64 / 2.0, (fixed.cols - 1) as f64 / 2.0);
    let size = centre.0.max(centre.1);
    let freedoms = match kind { Kind::Shift => 2, Kind::Rigid => 3, Kind::Affine => 6 };
    let n = freedoms + 2;
    // Mean squared error, and the equations for the next step. Every pixel has a weight.
    let equations = |matrix: &Matrix, weight: &[f64]| -> Option<State> {
        let parts: Vec<(f64, f64, Vec<f64>, Vec<f64>)> = (0..fixed.rows).into_par_iter().map(|r| {
            let (mut ata, mut atb) = (vec![0f64; n * n], vec![0f64; n]);
            let (mut square, mut used) = (0.0, 0.0);
            for c in 0..fixed.cols {
                let w = weight[r * fixed.cols + c];
                if w <= 0.0 {
                    continue;
                }
                let (y, x) = place(matrix, r as f64, c as f64);
                let get = |y, x| sample(&moving.values, moving.rows, moving.cols, y, x);
                let (Some(v), Some(up), Some(down), Some(left), Some(right)) =
                    (get(y, x), get(y - 1.0, x), get(y + 1.0, x), get(y, x - 1.0), get(y, x + 1.0)) else { continue };
                let (gy, gx) = ((down - up) / 2.0, (right - left) / 2.0);
                let (dr, dc) = ((r as f64 - centre.0) / size, (c as f64 - centre.1) / size);
                let mut row = [0f64; 8];
                match kind {
                    Kind::Shift => row[..2].copy_from_slice(&[gy, gx]),
                    Kind::Rigid => {
                        // How the position changes when the current rotation grows.
                        let (py, px) = (matrix[1] * dr - matrix[0] * dc, matrix[4] * dr - matrix[3] * dc);
                        row[..3].copy_from_slice(&[gy, gx, gy * py + gx * px]);
                    }
                    Kind::Affine => row[..6].copy_from_slice(&[gy, gx, gy * dr, gy * dc, gx * dr, gx * dc]),
                }
                row[freedoms] = v;
                row[freedoms + 1] = 1.0;
                let target = fixed.values[r * fixed.cols + c] as f64;
                used += w;
                square += w * target * target;
                for i in 0..n {
                    atb[i] += w * row[i] * target;
                    for j in 0..n {
                        ata[i * n + j] += w * row[i] * row[j];
                    }
                }
            }
            (square, used, ata, atb)
        }).collect();
        let (mut square, mut used, mut ata, mut atb) = (0.0, 0.0, vec![0f64; n * n], vec![0f64; n]);
        for (s, u, a, b) in parts {
            square += s;
            used += u;
            ata.iter_mut().zip(a).for_each(|(x, y)| *x += y);
            atb.iter_mut().zip(b).for_each(|(x, y)| *x += y);
        }
        if used < 0.1 * fixed.values.len() as f64 {
            return None;
        }
        // Best brightness factor and offset for this position, and the error that is left.
        let k = freedoms;
        let (vv, v1, one) = (ata[k * n + k], ata[k * n + k + 1], used);
        let bottom = vv * one - v1 * v1;
        if bottom <= 1e-9 * vv * one {
            return None;
        }
        let gain = (atb[k] * one - v1 * atb[k + 1]) / bottom;
        let offset = (atb[k + 1] - gain * v1) / one;
        let error = (square - gain * atb[k] - offset * atb[k + 1]) / used;
        // From here on the unknowns are movement times gain, change of gain, change of offset.
        for i in 0..n {
            atb[i] -= gain * ata[i * n + k] + offset * ata[i * n + k + 1];
        }
        if gain.abs() < 1e-9 {
            return None;
        }
        for i in 0..freedoms {
            for j in 0..n {
                ata[i * n + j] *= gain;
            }
            atb[i] *= gain;
        }
        for i in 0..n {
            for j in 0..freedoms {
                ata[i * n + j] *= gain;
            }
        }
        Some(State { error, ata, atb, gain, offset })
    };
    let mut matrix = start;
    let mut weight = vec![1.0f64; fixed.values.len()];
    let mut now = equations(&matrix, &weight).ok_or(Error::NoAlignment)?;
    let mut calm = 0;
    for round in 0..20 {
        let before = matrix;
        if round > 0 {
            // Places that do not fit, such as a frame around the image or a real change between
            // two visits, lose their weight. Then the movement is solved again.
            let miss: Vec<f64> = fixed.values.iter().enumerate().map(|(k, v)| {
                let (y, x) = place(&matrix, (k / fixed.cols) as f64, (k % fixed.cols) as f64);
                sample(&moving.values, moving.rows, moving.cols, y, x)
                    .map_or(f64::NAN, |w| (*v as f64 - now.gain * w - now.offset).abs())
            }).collect();
            let mut sorted: Vec<f64> = miss.iter().copied().filter(|v| v.is_finite()).collect();
            sorted.sort_by(f64::total_cmp);
            let limit = 4.685 * 1.4826 * sorted.get(sorted.len() / 2).copied().unwrap_or(0.0).max(0.02 * now.error.sqrt()).max(1e-9);
            let next: Vec<f64> = miss.iter().map(|e| if *e < limit { (1.0 - (e / limit).powi(2)).powi(2) } else { 0.0 }).collect();
            match equations(&matrix, &next) {
                Some(state) => (weight, now) = (next, state),
                None => break,
            }
        }
        let mut damping = 1e-3;
        for _ in 0..40 {
            let mut left = now.ata.clone();
            (0..n).for_each(|i| left[i * n + i] *= 1.0 + damping);
            let Some(step) = solve(left, now.atb.clone(), n) else { break };
            let next = moved(&matrix, &step[..freedoms], centre, size, kind);
            match equations(&next, &weight) {
                Some(state) if state.error <= now.error => {
                    (matrix, now) = (next, state);
                    damping = (damping * 0.2f64).max(1e-9);
                    if step[..freedoms].iter().all(|v| v.abs() < 1e-4) {
                        break;
                    }
                }
                _ => {
                    damping *= 10.0;
                    if damping > 1e6 {
                        break;
                    }
                }
            }
        }
        // The corners stay where they were in three rounds: nothing is left to do.
        let still = |r: f64, c: f64| {
            let (a, b) = (place(&before, r, c), place(&matrix, r, c));
            (a.0 - b.0).hypot(a.1 - b.1) < 1e-3
        };
        let quiet = still(0.0, 0.0) && still(2.0 * centre.0, 0.0) && still(0.0, 2.0 * centre.1);
        calm = if quiet { calm + 1 } else { 0 };
        if calm == 3 {
            break;
        }
    }
    let State { error, ata, .. } = now;
    // Uncertainty of the answer, carried to the corners. The blur of one pixel makes neighbours
    // alike: about 4 pi pixels carry the information of one.
    let shared = 4.0 * std::f64::consts::PI;
    let columns: Option<Vec<Vec<f64>>> = (0..freedoms).map(|i| {
        solve(ata.clone(), (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect(), n)
    }).collect();
    let corner = columns.map_or(f64::INFINITY, |inverse| {
        [(-1.0, -1.0), (-1.0, 1.0)].iter().map(|(sr, sc)| {
            let (dr, dc) = (sr * centre.0 / size, sc * centre.1 / size);
            // How the corner moves (down, right) with every unknown.
            let (y, x): (Vec<f64>, Vec<f64>) = match kind {
                Kind::Shift => (vec![1.0, 0.0], vec![0.0, 1.0]),
                Kind::Rigid => (vec![1.0, 0.0, matrix[1] * dr - matrix[0] * dc], vec![0.0, 1.0, matrix[4] * dr - matrix[3] * dc]),
                Kind::Affine => (vec![1.0, 0.0, dr, dc, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0, dr, dc]),
            };
            // The unknowns can have either sign of correlation, so both corners of a diagonal are checked.
            [1.0, -1.0].iter().map(|sign| {
                let turn = |v: &[f64]| -> f64 {
                    let v: Vec<f64> = v.iter().enumerate().map(|(i, a)| if i < 2 { *a } else { sign * a }).collect();
                    (0..freedoms).flat_map(|i| (0..freedoms).map(move |j| (i, j))).map(|(i, j)| v[i] * v[j] * inverse[i][j]).sum()
                };
                turn(&y) + turn(&x)
            }).fold(0.0, f64::max)
        }).fold(0.0, f64::max)
    });
    Ok((matrix, (corner * error.max(0.0) * shared).sqrt().hypot(BETWEEN)))
}

/// The equations of one step, the error that is left, and the best brightness factor and offset.
struct State {
    error: f64,
    ata: Vec<f64>,
    atb: Vec<f64>,
    gain: f64,
    offset: f64,
}

fn moved(m: &Matrix, step: &[f64], centre: (f64, f64), size: f64, kind: Kind) -> Matrix {
    // Position of the centre stays the reference, so rotation and shift do not mix.
    let (y, x) = place(m, centre.0, centre.1);
    let mut out = *m;
    match kind {
        Kind::Shift => {}
        Kind::Rigid => {
            let (sin, cos) = (step[2] / size).sin_cos();
            (out[0], out[1]) = (m[0] * cos + m[1] * sin, m[1] * cos - m[0] * sin);
            (out[3], out[4]) = (m[3] * cos + m[4] * sin, m[4] * cos - m[3] * sin);
        }
        Kind::Affine => {
            out[0] += step[2] / size;
            out[1] += step[3] / size;
            out[3] += step[4] / size;
            out[4] += step[5] / size;
        }
    }
    out[2] = y + step[0] - out[0] * centre.0 - out[1] * centre.1;
    out[5] = x + step[1] - out[3] * centre.0 - out[4] * centre.1;
    out
}

/// Gauss elimination with pivoting.
pub(crate) fn solve(mut a: Vec<f64>, mut b: Vec<f64>, n: usize) -> Option<Vec<f64>> {
    for i in 0..n {
        let p = (i..n).max_by(|x, y| a[x * n + i].abs().total_cmp(&a[y * n + i].abs()))?;
        if a[p * n + i].abs() < 1e-12 {
            return None;
        }
        (0..n).for_each(|j| a.swap(i * n + j, p * n + j));
        b.swap(i, p);
        for r in i + 1..n {
            let f = a[r * n + i] / a[i * n + i];
            (i..n).for_each(|j| a[r * n + j] -= f * a[i * n + j]);
            b[r] -= f * b[i];
        }
    }
    for i in (0..n).rev() {
        b[i] = (b[i] - (i + 1..n).map(|j| a[i * n + j] * b[j]).sum::<f64>()) / a[i * n + i];
    }
    Some(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A smooth pattern that can be computed at any position.
    fn pattern(r: f64, c: f64) -> f32 {
        ((r / 7.0).sin() * (c / 9.0).cos() * 40.0 + ((r + 2.0 * c) / 23.0).sin() * 50.0 + (-((r - 60.0).powi(2) + (c - 40.0).powi(2)) / 300.0).exp() * 90.0 + 100.0) as f32
    }

    /// Fixed image, and a moving image so that `matrix` is the true answer.
    fn pair(matrix: &Matrix) -> (Image<f32>, Image<f32>) {
        let n = 128;
        let [a, b, t, c, d, u] = *matrix;
        let bottom = a * d - b * c;
        let fixed = (0..n * n).map(|k| pattern((k / n) as f64, (k % n) as f64)).collect();
        let moving = (0..n * n).map(|k| {
            let (y, x) = ((k / n) as f64 - t, (k % n) as f64 - u);
            1.3 * pattern((d * y - b * x) / bottom, (a * x - c * y) / bottom) - 20.0
        }).collect();
        (Image::new(n, n, fixed).unwrap(), Image::new(n, n, moving).unwrap())
    }

    fn worst(found: &Matrix, truth: &Matrix) -> f64 {
        [(0.0, 0.0), (0.0, 127.0), (127.0, 0.0), (127.0, 127.0)].iter().map(|(r, c)| {
            let (a, b) = (place(found, *r, *c), place(truth, *r, *c));
            (a.0 - b.0).hypot(a.1 - b.1)
        }).fold(0.0, f64::max)
    }

    #[test]
    fn shift_rigid_and_affine() {
        let (sin, cos) = 0.12f64.sin_cos();
        let cases = [
            (Kind::Shift, [1.0, 0.0, 9.4, 0.0, 1.0, -13.7]),
            (Kind::Rigid, [cos, -sin, 11.0, sin, cos, -6.5]),
            (Kind::Affine, [1.05, 0.04, -5.0, -0.03, 0.96, 4.0]),
        ];
        for (kind, truth) in cases {
            let (fixed, moving) = pair(&truth);
            let found = align(&fixed, &moving, kind).unwrap();
            assert!(worst(&found.matrix, &truth) < 0.2, "{kind:?} {found:?}");
            assert!(found.confidence > 0.99 && found.error < 0.1);
        }
    }

    #[test]
    fn a_changed_area_does_not_pull_the_answer() {
        let truth = [1.0, 0.0, 4.3, 0.0, 1.0, -3.6];
        let (fixed, mut moving) = pair(&truth);
        for k in 0..128 * 128 {
            if (70..110).contains(&(k / 128)) && (60..105).contains(&(k % 128)) || k % 128 < 8 {
                moving.values[k] = 250.0;
            }
        }
        let found = align(&fixed, &moving, Kind::Rigid).unwrap();
        assert!(worst(&found.matrix, &truth) < 0.3, "{found:?}");
    }

    #[test]
    fn warp_without_movement_changes_nothing() {
        let (image, _) = pair(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        assert_eq!(warp(&image, &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0], 128, 128, 0.0).unwrap(), image);
        assert!(warp(&image, &[1.0, 0.0, 500.0, 0.0, 1.0, 0.0], 9, 9, -1.0).unwrap().values.iter().all(|v| *v == -1.0));
    }

    #[test]
    fn impossible_pairs_are_an_error() {
        let flat = Image::new(64, 64, vec![5.0; 64 * 64]).unwrap();
        assert_eq!(align(&flat, &flat, Kind::Rigid), Err(Error::NoAlignment));
        let small = Image::new(8, 8, vec![5.0; 64]).unwrap();
        assert_eq!(align(&small, &small, Kind::Shift), Err(Error::Shape));
        assert_eq!(align(&flat.map(|_| f32::NAN), &flat, Kind::Shift), Err(Error::Options));
    }
}
