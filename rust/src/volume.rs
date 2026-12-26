//! CT and MRI in three dimensions. All lengths are in millimetres, because the distance between
//! slices is often larger than the size of a pixel.

use crate::register::{solve, Kind, BETWEEN};
use crate::segment::lower_envelope;
use crate::Error;
use rayon::prelude::*;

/// A stack of slices. The value at (i, j, k) is `values[(i * size[1] + j) * size[2] + k]` and lies
/// at the position (i * spacing[0], j * spacing[1], k * spacing[2]) in millimetres.
#[derive(Clone, Debug, PartialEq)]
pub struct Volume<T> {
    pub size: [usize; 3],
    pub spacing: [f64; 3],
    pub values: Vec<T>,
}

impl<T> Volume<T> {
    pub fn new(size: [usize; 3], spacing: [f64; 3], values: Vec<T>) -> Result<Self, Error> {
        let n = size[0].checked_mul(size[1]).and_then(|n| n.checked_mul(size[2]));
        if n != Some(values.len()) || values.is_empty() {
            return Err(Error::Shape);
        }
        if spacing.iter().any(|s| !(*s > 0.0 && s.is_finite())) {
            return Err(Error::Options);
        }
        Ok(Self { size, spacing, values })
    }

    pub fn map<U>(&self, f: impl FnMut(&T) -> U) -> Volume<U> {
        Volume { size: self.size, spacing: self.spacing, values: self.values.iter().map(f).collect() }
    }

    fn place(&self, n: usize) -> [usize; 3] {
        [n / (self.size[1] * self.size[2]), n / self.size[2] % self.size[1], n % self.size[2]]
    }

    /// Calls `f` for every neighbour inside the volume: 6 direct ones, or 26 with corners.
    fn around(&self, n: usize, corners: bool, mut f: impl FnMut(usize)) {
        let p = self.place(n);
        for d in 0..27usize {
            let step = [d / 9, d / 3 % 3, d % 3]; // 0, 1, 2 for -1, 0, 1
            let moved = step.iter().filter(|s| **s != 1).count();
            if moved == 0 || (moved > 1 && !corners) {
                continue;
            }
            if (0..3).all(|a| p[a] + step[a] >= 1 && p[a] + step[a] <= self.size[a]) {
                let q = [p[0] + step[0] - 1, p[1] + step[1] - 1, p[2] + step[2] - 1];
                f((q[0] * self.size[1] + q[1]) * self.size[2] + q[2]);
            }
        }
    }
}

/// Changes every line of values along one axis.
fn along<T: Copy + Send + Sync + Default>(size: [usize; 3], values: &mut [T], axis: usize, f: impl Fn(&[T], &mut [T]) + Sync) {
    let n = size[axis];
    let stride: usize = size[axis + 1..].iter().product();
    // A block holds `stride` lines side by side.
    let work = |block: &mut [T]| {
        let lines: Vec<Vec<T>> = (0..stride).into_par_iter().map(|s| {
            let line: Vec<T> = (0..n).map(|k| block[k * stride + s]).collect();
            let mut out = vec![T::default(); n];
            f(&line, &mut out);
            out
        }).collect();
        for (s, line) in lines.iter().enumerate() {
            line.iter().enumerate().for_each(|(k, v)| block[k * stride + s] = *v);
        }
    };
    values.par_chunks_mut(n * stride).for_each(work);
}

/// Gaussian blur. `sigma` is in millimetres. The border is repeated.
pub fn blur(volume: &Volume<f32>, sigma: f64) -> Result<Volume<f32>, Error> {
    if !(sigma > 0.0 && sigma.is_finite()) || volume.spacing.iter().any(|s| sigma / s > 1000.0) {
        return Err(Error::Options);
    }
    Ok(blur_each(volume, volume.spacing.map(|s| sigma / s)))
}

/// Blur with a separate width, in voxels, for every axis.
fn blur_each(volume: &Volume<f32>, sigma: [f64; 3]) -> Volume<f32> {
    let mut out = volume.clone();
    for (axis, width) in sigma.into_iter().enumerate() {
        let half = (4.0 * width + 0.5) as isize;
        if half == 0 {
            continue;
        }
        let mut kernel: Vec<f32> = (-half..=half).map(|x| (-((x * x) as f64) / (2.0 * width * width)).exp() as f32).collect();
        let total: f32 = kernel.iter().sum();
        kernel.iter_mut().for_each(|v| *v /= total);
        along(volume.size, &mut out.values, axis, |line, out| {
            let last = line.len() as isize - 1;
            for (k, slot) in out.iter_mut().enumerate() {
                *slot = kernel.iter().zip(-half..=half).map(|(w, d)| w * line[(k as isize + d).clamp(0, last) as usize]).sum();
            }
        });
    }
    out
}

/// Exact distance in millimetres from every voxel inside the mask to the nearest voxel outside.
/// The space around the volume is not counted. Without any outside the distance is infinite.
pub fn distance(mask: &Volume<bool>) -> Volume<f64> {
    let mut out = mask.map(|v| if *v { f64::INFINITY } else { 0.0 });
    for axis in 0..3 {
        along(mask.size, &mut out.values, axis, |line, out| lower_envelope(line, mask.spacing[axis], out));
    }
    out.values.iter_mut().for_each(|v| *v = v.sqrt());
    out
}

fn radius_is_valid(radius: f64) -> Result<(), Error> {
    if radius.is_nan() || radius < 0.0 { Err(Error::Options) } else { Ok(()) }
}

/// Removes a layer of `radius` millimetres from every area.
pub fn shrink(mask: &Volume<bool>, radius: f64) -> Result<Volume<bool>, Error> {
    radius_is_valid(radius)?;
    Ok(distance(mask).map(|d| *d > radius + 1e-9))
}

/// Adds a layer of `radius` millimetres to every area.
pub fn grow(mask: &Volume<bool>, radius: f64) -> Result<Volume<bool>, Error> {
    radius_is_valid(radius)?;
    Ok(distance(&mask.map(|v| !v)).map(|d| *d <= radius + 1e-9))
}

/// Removes small areas and thin bridges.
pub fn open(mask: &Volume<bool>, radius: f64) -> Result<Volume<bool>, Error> {
    grow(&shrink(mask, radius)?, radius)
}

/// Closes small gaps.
pub fn close(mask: &Volume<bool>, radius: f64) -> Result<Volume<bool>, Error> {
    shrink(&grow(mask, radius)?, radius)
}

/// Numbers the connected areas from 1. The largest area is number 1, the next one is number 2.
pub fn label(mask: &Volume<bool>, corners: bool) -> (Volume<u32>, u32) {
    let mut labels = mask.map(|_| 0u32);
    let mut sizes = Vec::new();
    let mut open = Vec::new();
    for start in 0..mask.values.len() {
        if !mask.values[start] || labels.values[start] != 0 {
            continue;
        }
        let number = sizes.len() as u32 + 1;
        let mut size = 0usize;
        labels.values[start] = number;
        open.push(start);
        while let Some(n) = open.pop() {
            size += 1;
            mask.around(n, corners, |q| {
                if mask.values[q] && labels.values[q] == 0 {
                    labels.values[q] = number;
                    open.push(q);
                }
            });
        }
        sizes.push(size);
    }
    let mut order: Vec<usize> = (0..sizes.len()).collect();
    order.sort_by_key(|k| std::cmp::Reverse(sizes[*k]));
    let mut number = vec![0u32; sizes.len() + 1];
    order.iter().enumerate().for_each(|(new, old)| number[old + 1] = new as u32 + 1);
    labels.values.iter_mut().for_each(|l| *l = number[*l as usize]);
    (labels, sizes.len() as u32)
}

/// Fills areas that are fully surrounded by the mask in all three directions.
pub fn fill_holes(mask: &Volume<bool>) -> Volume<bool> {
    let (labels, count) = label(&mask.map(|v| !v), false);
    let mut outside = vec![false; count as usize + 1];
    for (n, l) in labels.values.iter().enumerate() {
        let p = labels.place(n);
        if (0..3).any(|a| p[a] == 0 || p[a] + 1 == labels.size[a]) {
            outside[*l as usize] = true;
        }
    }
    outside[0] = false;
    labels.map(|l| !outside[*l as usize])
}

/// Size and place of one area.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Region {
    pub label: u32,
    pub voxels: usize,
    /// Volume in millilitres (cubic centimetres).
    pub millilitres: f64,
    /// Centre in millimetres from the first voxel.
    pub centre: [f64; 3],
    /// First index and last index + 1 for every axis.
    pub bounds: [(usize, usize); 3],
    /// Mean value inside the area, for example in Hounsfield units.
    pub mean: f64,
}

/// Describes every labelled area.
pub fn regions(labels: &Volume<u32>, image: &Volume<f32>) -> Result<Vec<Region>, Error> {
    if labels.size != image.size {
        return Err(Error::Shape);
    }
    let mut found: std::collections::BTreeMap<u32, Region> = std::collections::BTreeMap::new();
    for (n, l) in labels.values.iter().enumerate().filter(|(_, l)| **l != 0) {
        let p = labels.place(n);
        let r = found.entry(*l).or_insert(Region {
            label: *l, voxels: 0, millilitres: 0.0, centre: [0.0; 3], bounds: p.map(|v| (v, v + 1)), mean: 0.0,
        });
        r.voxels += 1;
        r.mean += image.values[n] as f64;
        for (a, q) in p.into_iter().enumerate() {
            r.centre[a] += q as f64;
            r.bounds[a] = (r.bounds[a].0.min(q), r.bounds[a].1.max(q + 1));
        }
    }
    let voxel: f64 = labels.spacing.iter().product::<f64>() / 1000.0;
    Ok(found.into_values().map(|mut r| {
        let n = r.voxels as f64;
        r.millilitres = n * voxel;
        r.mean /= n;
        (0..3).for_each(|a| r.centre[a] *= labels.spacing[a] / n);
        r
    }).collect())
}

/// Distances between the surfaces of two areas in millimetres: the largest, 95% and the mean.
/// Returns nothing if one of the areas is empty.
pub fn border_distance(found: &Volume<bool>, truth: &Volume<bool>) -> Result<Option<crate::measure::BorderDistance>, Error> {
    if found.size != truth.size || found.spacing != truth.spacing {
        return Err(Error::Shape);
    }
    let surface = |m: &Volume<bool>| -> Volume<bool> {
        let values = (0..m.values.len()).into_par_iter().map(|n| {
            let (mut inside, mut same) = (0, true);
            m.values[n] && {
                m.around(n, false, |q| { inside += 1; same &= m.values[q]; });
                // Fewer than six neighbours: the voxel lies at the edge of the volume.
                inside < 6 || !same
            }
        }).collect();
        Volume { size: m.size, spacing: m.spacing, values }
    };
    let (a, b) = (surface(found), surface(truth));
    let (to_a, to_b) = (distance(&a.map(|v| !v)), distance(&b.map(|v| !v)));
    let pick = |line: &Volume<bool>, to: &Volume<f64>| -> Vec<f64> {
        line.values.iter().zip(&to.values).filter(|(v, _)| **v).map(|(_, d)| *d).collect()
    };
    Ok(crate::measure::BorderDistance::from_both(pick(&a, &to_b), pick(&b, &to_a)))
}

/// Position in the moving volume for a position in the fixed volume, both in millimetres:
/// row a of the result is m[a][0] * p[0] + m[a][1] * p[1] + m[a][2] * p[2] + m[a][3].
pub type Matrix = [[f64; 4]; 3];

pub const NO_MOVEMENT: Matrix = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]];

fn apply(m: &Matrix, p: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|a| m[a][0] * p[0] + m[a][1] * p[1] + m[a][2] * p[2] + m[a][3])
}

/// Value between voxels, or nothing outside. The position is in voxels.
fn sample(v: &Volume<f32>, p: [f64; 3]) -> Option<f64> {
    let (mut low, mut part, mut step) = ([0usize; 3], [0f64; 3], [0usize; 3]);
    let jump = [v.size[1] * v.size[2], v.size[2], 1];
    for a in 0..3 {
        if !(p[a] >= -1e-9 && p[a] <= (v.size[a] - 1) as f64 + 1e-9) {
            return None;
        }
        let q = p[a].max(0.0);
        low[a] = (q as usize).min(v.size[a] - 1);
        part[a] = q - low[a] as f64;
        step[a] = if low[a] + 1 < v.size[a] { jump[a] } else { 0 };
    }
    let base = low[0] * jump[0] + low[1] * jump[1] + low[2];
    let at = |i: usize| v.values[i] as f64;
    let row = |i: usize| at(i) + part[2] * (at(i + step[2]) - at(i));
    let plane = |i: usize| { let a = row(i); a + part[1] * (row(i + step[1]) - a) };
    let a = plane(base);
    Some(a + part[0] * (plane(base + step[0]) - a))
}

/// Moves a volume. The value at position p of the result comes from position `matrix` * p.
/// Places outside get `outside`: use -1000 for CT.
pub fn warp(volume: &Volume<f32>, matrix: &Matrix, size: [usize; 3], spacing: [f64; 3], outside: f32) -> Result<Volume<f32>, Error> {
    let n = size[0].checked_mul(size[1]).and_then(|n| n.checked_mul(size[2])).unwrap_or(0);
    let mut out = Volume::new(size, spacing, vec![outside; n])?;
    let plane = size[1] * size[2];
    out.values.par_chunks_mut(plane).enumerate().for_each(|(i, slice)| {
        for (n, slot) in slice.iter_mut().enumerate() {
            let p = [i as f64 * spacing[0], (n / size[2]) as f64 * spacing[1], (n % size[2]) as f64 * spacing[2]];
            let q = apply(matrix, p);
            if let Some(v) = sample(volume, [0, 1, 2].map(|a| q[a] / volume.spacing[a])) {
                *slot = v as f32;
            }
        }
    });
    Ok(out)
}

/// Changes the distance between voxels, for example to make all three directions equal.
/// The volume is blurred first along axes that become coarser.
pub fn resample(volume: &Volume<f32>, spacing: [f64; 3]) -> Result<Volume<f32>, Error> {
    if spacing.iter().any(|s| !(*s > 0.0 && s.is_finite())) {
        return Err(Error::Options);
    }
    let size = [0, 1, 2].map(|a| (((volume.size[a] - 1) as f64 * volume.spacing[a] / spacing[a] + 1e-6).floor() + 1.0) as usize);
    let width = [0, 1, 2].map(|a| 0.4 * ((spacing[a] / volume.spacing[a]).powi(2) - 1.0).max(0.0).sqrt());
    warp(&blur_each(volume, width), &NO_MOVEMENT, size, spacing, 0.0)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Alignment {
    pub matrix: Matrix,
    /// Correlation after the alignment, at most 1. Do not trust low values.
    pub confidence: f64,
    /// Expected error at the worst corner of the fixed volume, in millimetres (standard error).
    pub error: f64,
    /// Share of the fixed volume that is covered by the moving volume.
    pub overlap: f64,
}

/// One step of the way from a coarse copy to the full volume.
struct Level {
    volume: Volume<f32>,
    /// Position of the first voxel in millimetres.
    origin: [f64; 3],
}

impl Level {
    fn voxel(&self, p: [f64; 3]) -> [f64; 3] {
        [0, 1, 2].map(|a| (p[a] - self.origin[a]) / self.volume.spacing[a])
    }

    fn position(&self, n: usize) -> [f64; 3] {
        let p = self.volume.place(n);
        [0, 1, 2].map(|a| self.origin[a] + p[a] as f64 * self.volume.spacing[a])
    }

    /// Half the size along the axes that are fine enough and long enough.
    fn half(&self) -> Option<Level> {
        let v = &self.volume;
        let finest = v.spacing.iter().copied().fold(f64::INFINITY, f64::min);
        let cut = [0, 1, 2].map(|a| v.size[a] >= 32 && v.spacing[a] < 1.9 * finest);
        if !cut.contains(&true) {
            return None;
        }
        let f = cut.map(|c| if c { 2 } else { 1 });
        let size = [0, 1, 2].map(|a| v.size[a] / f[a]);
        let share = 1.0 / f.iter().product::<usize>() as f32;
        let new = Volume { size, spacing: [0, 1, 2].map(|a| v.spacing[a] * f[a] as f64), values: vec![0f32; size.iter().product()] };
        let values = (0..new.values.len()).into_par_iter().map(|n| {
            let p = new.place(n);
            let mut sum = 0.0;
            for i in 0..f[0] {
                for j in 0..f[1] {
                    for k in 0..f[2] {
                        sum += v.values[((p[0] * f[0] + i) * v.size[1] + p[1] * f[1] + j) * v.size[2] + p[2] * f[2] + k];
                    }
                }
            }
            sum * share
        }).collect();
        let origin = [0, 1, 2].map(|a| self.origin[a] + if cut[a] { 0.5 * v.spacing[a] } else { 0.0 });
        Some(Level { volume: Volume { values, ..new }, origin })
    }
}

/// The movement during the search: a turn and stretch around a centre, and where the centre goes.
#[derive(Clone, Copy)]
struct Pose {
    turn: [[f64; 3]; 3],
    centre: [f64; 3],
    goes_to: [f64; 3],
}

impl Pose {
    fn place(&self, p: [f64; 3]) -> [f64; 3] {
        let d = [0, 1, 2].map(|a| p[a] - self.centre[a]);
        [0, 1, 2].map(|a| (0..3).map(|b| self.turn[a][b] * d[b]).sum::<f64>() + self.goes_to[a])
    }

    fn matrix(&self) -> Matrix {
        [0, 1, 2].map(|a| {
            let t = self.turn[a];
            [t[0], t[1], t[2], self.goes_to[a] - (0..3).map(|b| t[b] * self.centre[b]).sum::<f64>()]
        })
    }

    /// Change of the position for every unknown. `d` is the position relative to the centre, divided by `size`.
    fn change(&self, d: [f64; 3], kind: Kind) -> [[f64; 3]; 12] {
        let mut out = [[0f64; 3]; 12];
        (0..3).for_each(|a| out[a][a] = 1.0);
        match kind {
            Kind::Shift => {}
            Kind::Rigid => {
                let across = [[0.0, -d[2], d[1]], [d[2], 0.0, -d[0]], [-d[1], d[0], 0.0]];
                for (k, w) in across.iter().enumerate() {
                    out[3 + k] = [0, 1, 2].map(|a| (0..3).map(|b| self.turn[a][b] * w[b]).sum());
                }
            }
            Kind::Affine => (0..9).for_each(|k| out[3 + k][k / 3] = d[k % 3]),
        }
        out
    }

    fn moved(&self, step: &[f64], size: f64, kind: Kind) -> Pose {
        let mut out = *self;
        (0..3).for_each(|a| out.goes_to[a] += step[a]);
        match kind {
            Kind::Shift => {}
            Kind::Rigid => {
                let w = [step[3] / size, step[4] / size, step[5] / size];
                let angle = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2]).sqrt();
                let (s, c) = if angle < 1e-9 { (1.0, 0.5) } else { (angle.sin() / angle, (1.0 - angle.cos()) / (angle * angle)) };
                let k = [[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]];
                let r = [0, 1, 2].map(|a: usize| [0, 1, 2].map(|b: usize| {
                    (if a == b { 1.0 } else { 0.0 }) + s * k[a][b] + c * (0..3).map(|j| k[a][j] * k[j][b]).sum::<f64>()
                }));
                out.turn = [0, 1, 2].map(|a: usize| [0, 1, 2].map(|b: usize| (0..3).map(|j| self.turn[a][j] * r[j][b]).sum()));
            }
            Kind::Affine => (0..9).for_each(|k| out.turn[k / 3][k % 3] += step[3 + k] / size),
        }
        out
    }
}

/// Finds the movement that makes `moving` look like `fixed`, for example two scans of one patient.
///
/// The brightness may differ by a factor and an offset. Areas that changed lose their influence.
/// Both volumes must come from the same kind of scan: this does not align CT with MRI.
/// Works for shifts up to about a quarter of the volume and turns up to about 15 degrees.
pub fn align(fixed: &Volume<f32>, moving: &Volume<f32>, kind: Kind) -> Result<Alignment, Error> {
    if fixed.size.iter().chain(&moving.size).any(|n| *n < 8) {
        return Err(Error::Shape);
    }
    if fixed.values.iter().chain(&moving.values).any(|v| !v.is_finite()) {
        return Err(Error::Options);
    }
    let ladder = |v: &Volume<f32>| {
        let mut levels = vec![Level { volume: v.clone(), origin: [0.0; 3] }];
        while let Some(next) = levels.last().and_then(Level::half) {
            levels.push(next);
        }
        levels
    };
    let (f, m) = (ladder(fixed), ladder(moving));
    let middle = |v: &Volume<f32>| [0, 1, 2].map(|a| (v.size[a] - 1) as f64 * v.spacing[a] / 2.0);
    let mut pose = Pose { turn: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], centre: middle(fixed), goes_to: middle(moving) };
    let mut error = f64::INFINITY;
    let count = f.len().max(m.len());
    for k in (0..count).rev() {
        let blurred = |l: &Level| Level { volume: blur_each(&l.volume, [1.0; 3]), origin: l.origin };
        let (a, b) = (blurred(&f[k.min(f.len() - 1)]), blurred(&m[k.min(m.len() - 1)]));
        if k + 1 == count {
            pose = best_shift(&a, &b, pose);
        }
        let allowed = if k + 1 == count && kind == Kind::Affine { Kind::Rigid } else { kind };
        (pose, error) = refine(&a, &b, pose, allowed)?;
    }
    let (confidence, overlap) = agreement(&f[0], &m[0], &pose, 400_000);
    if overlap < 0.25 || !confidence.is_finite() {
        return Err(Error::NoAlignment);
    }
    Ok(Alignment { matrix: pose.matrix(), confidence, error, overlap })
}

/// About `most` voxels, spread evenly. The step has no common factor with the size of a line or a slice.
fn spread(v: &Volume<f32>, most: usize) -> Vec<usize> {
    let common = |mut a: usize, mut b: usize| { while b > 0 { (a, b) = (b, a % b); } a };
    let mut step = v.values.len().div_ceil(most);
    while step > 1 && (common(step, v.size[2]) > 1 || common(step, v.size[1]) > 1) {
        step += 1;
    }
    (0..v.values.len()).step_by(step).collect()
}

/// Correlation and overlap.
fn agreement(fixed: &Level, moving: &Level, pose: &Pose, most: usize) -> (f64, f64) {
    let points = spread(&fixed.volume, most);
    let sums = points.par_iter().fold(|| [0f64; 6], |mut s, n| {
        if let Some(w) = sample(&moving.volume, moving.voxel(pose.place(fixed.position(*n)))) {
            let v = fixed.volume.values[*n] as f64;
            [1.0, v, w, v * v, w * w, v * w].iter().zip(&mut s).for_each(|(x, t)| *t += x);
        }
        s
    }).reduce(|| [0f64; 6], |a, b| [0, 1, 2, 3, 4, 5].map(|i| a[i] + b[i]));
    let [n, a, b, aa, bb, ab] = sums;
    let spread = (aa / n - (a / n).powi(2)) * (bb / n - (b / n).powi(2));
    (if spread > 1e-12 { (ab / n - a / n * (b / n)) / spread.sqrt() } else { f64::NAN }, n / points.len() as f64)
}

/// Tries shifts on the smallest copy, in steps of one voxel.
fn best_shift(fixed: &Level, moving: &Level, start: Pose) -> Pose {
    let v = &fixed.volume;
    let coarse = v.spacing.iter().copied().fold(0.0, f64::max);
    let range = [0, 1, 2].map(|a| ((v.size[a] as f64 * v.spacing[a] / 3.0 / coarse) as isize).min(8));
    let tries: Vec<[isize; 3]> = (-range[0]..=range[0]).flat_map(|i| (-range[1]..=range[1])
        .flat_map(move |j| (-range[2]..=range[2]).map(move |k| [i, j, k]))).collect();
    let moved = |d: &[isize; 3]| {
        let mut p = start;
        (0..3).for_each(|a| p.goes_to[a] += d[a] as f64 * coarse);
        p
    };
    let best = tries.par_iter().map(|d| {
        let (same, overlap) = agreement(fixed, moving, &moved(d), 3000);
        let score = if overlap < 0.4 || !same.is_finite() { f64::NEG_INFINITY } else { same * overlap.sqrt() };
        (score, std::cmp::Reverse(d.iter().map(|v| v.abs()).sum::<isize>()), *d)
    }).max_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    best.map_or(start, |(_, _, d)| moved(&d))
}

/// Equations of one step, the error that is left, and the best brightness factor and offset.
struct State {
    error: f64,
    ata: Vec<f64>,
    atb: Vec<f64>,
    gain: f64,
    offset: f64,
}

/// Gauss-Newton steps with damping and with weights for areas that do not fit, as in two dimensions.
fn refine(fixed: &Level, moving: &Level, start: Pose, kind: Kind) -> Result<(Pose, f64), Error> {
    let v = &fixed.volume;
    let points = spread(v, 120_000);
    let size = (0..3).map(|a| v.size[a] as f64 * v.spacing[a] / 2.0).fold(0.0, f64::max);
    let freedoms = match kind { Kind::Shift => 3, Kind::Rigid => 6, Kind::Affine => 12 };
    let n = freedoms + 2;
    let cell = moving.volume.spacing;
    let equations = |pose: &Pose, weight: &[f64]| -> Option<State> {
        let empty = || (0f64, 0f64, vec![0f64; n * n], vec![0f64; n]);
        let (square, used, mut ata, mut atb) = points.par_iter().zip(weight).fold(empty, |mut s, (i, w)| {
            if *w <= 0.0 {
                return s;
            }
            let p = fixed.position(*i);
            let q = moving.voxel(pose.place(p));
            let Some(value) = sample(&moving.volume, q) else { return s };
            let mut slope = [0f64; 3];
            for a in 0..3 {
                let (mut up, mut down) = (q, q);
                up[a] += 1.0;
                down[a] -= 1.0;
                let (Some(x), Some(y)) = (sample(&moving.volume, up), sample(&moving.volume, down)) else { return s };
                slope[a] = (x - y) / (2.0 * cell[a]);
            }
            let change = pose.change([0, 1, 2].map(|a| (p[a] - pose.centre[a]) / size), kind);
            let mut row = [0f64; 14];
            for (slot, c) in row.iter_mut().zip(&change).take(freedoms) {
                *slot = slope[0] * c[0] + slope[1] * c[1] + slope[2] * c[2];
            }
            row[freedoms] = value;
            row[freedoms + 1] = 1.0;
            let target = v.values[*i] as f64;
            s.0 += w * target * target;
            s.1 += w;
            for a in 0..n {
                s.3[a] += w * row[a] * target;
                for b in a..n {
                    s.2[a * n + b] += w * row[a] * row[b];
                }
            }
            s
        }).reduce(empty, |mut a, b| {
            a.0 += b.0;
            a.1 += b.1;
            a.2.iter_mut().zip(b.2).for_each(|(x, y)| *x += y);
            a.3.iter_mut().zip(b.3).for_each(|(x, y)| *x += y);
            a
        });
        if used < 0.1 * points.len() as f64 {
            return None;
        }
        for a in 0..n {
            for b in 0..a {
                ata[a * n + b] = ata[b * n + a];
            }
        }
        let k = freedoms;
        let (vv, v1) = (ata[k * n + k], ata[k * n + k + 1]);
        let bottom = vv * used - v1 * v1;
        if bottom <= 1e-9 * vv * used {
            return None;
        }
        let gain = (atb[k] * used - v1 * atb[k + 1]) / bottom;
        let offset = (atb[k + 1] - gain * v1) / used;
        if gain.abs() < 1e-9 {
            return None;
        }
        let error = (square - gain * atb[k] - offset * atb[k + 1]) / used;
        (0..n).for_each(|i| atb[i] -= gain * ata[i * n + k] + offset * ata[i * n + k + 1]);
        // From here on the unknowns are the movement and the changes of factor and offset.
        for i in 0..n {
            for j in 0..n {
                ata[i * n + j] *= (if i < k { gain } else { 1.0 }) * (if j < k { gain } else { 1.0 });
            }
        }
        (0..k).for_each(|i| atb[i] *= gain);
        Some(State { error, ata, atb, gain, offset })
    };
    let corners: Vec<[f64; 3]> = (0..8usize).map(|c| {
        [0, 1, 2].map(|a| fixed.origin[a] + if c >> a & 1 == 1 { (v.size[a] - 1) as f64 * v.spacing[a] } else { 0.0 })
    }).collect();
    let small = 1e-3 * v.spacing.iter().copied().fold(f64::INFINITY, f64::min);

    let mut pose = start;
    let mut weight = vec![1.0f64; points.len()];
    let mut now = equations(&pose, &weight).ok_or(Error::NoAlignment)?;
    let mut calm = 0;
    for round in 0..20 {
        let before = pose;
        if round > 0 {
            let miss: Vec<f64> = points.par_iter().map(|i| {
                sample(&moving.volume, moving.voxel(pose.place(fixed.position(*i))))
                    .map_or(f64::NAN, |w| (v.values[*i] as f64 - now.gain * w - now.offset).abs())
            }).collect();
            let mut sorted: Vec<f64> = miss.iter().copied().filter(|e| e.is_finite()).collect();
            sorted.sort_by(f64::total_cmp);
            // Large areas of air fit perfectly, so the median alone would be too strict.
            let usual = sorted.get(sorted.len() / 2).copied().unwrap_or(0.0).max(0.2 * now.error.max(0.0).sqrt());
            let limit = (4.685 * 1.4826 * usual).max(1e-9);
            let next: Vec<f64> = miss.iter().map(|e| if *e < limit { (1.0 - (e / limit).powi(2)).powi(2) } else { 0.0 }).collect();
            match equations(&pose, &next) {
                Some(state) => (weight, now) = (next, state),
                None => break,
            }
        }
        let mut damping = 1e-3;
        for _ in 0..30 {
            let mut left = now.ata.clone();
            (0..n).for_each(|i| left[i * n + i] *= 1.0 + damping);
            let Some(step) = solve(left, now.atb.clone(), n) else { break };
            let next = pose.moved(&step[..freedoms], size, kind);
            match equations(&next, &weight) {
                Some(state) if state.error <= now.error => {
                    (pose, now) = (next, state);
                    damping = (damping * 0.2f64).max(1e-9);
                    if step[..freedoms].iter().all(|s| s.abs() < small) {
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
        let far = |p: &[f64; 3]| {
            let (a, b) = (before.place(*p), pose.place(*p));
            (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt()
        };
        calm = if corners.iter().all(|p| far(p) < 3.0 * small) { calm + 1 } else { 0 };
        if calm == 2 {
            break;
        }
    }
    // Uncertainty at the corners. After the blur about (4 pi)^1.5 voxels carry the information of one.
    let shared = ((4.0 * std::f64::consts::PI).powf(1.5) * points.len() as f64 / v.values.len() as f64).max(1.0);
    let inverse: Option<Vec<Vec<f64>>> = (0..freedoms)
        .map(|i| solve(now.ata.clone(), (0..n).map(|j| if i == j { 1.0 } else { 0.0 }).collect(), n)).collect();
    let corner = inverse.map_or(f64::INFINITY, |inverse| corners.iter().map(|p| {
        let c = pose.change([0, 1, 2].map(|a| (p[a] - pose.centre[a]) / size), kind);
        (0..freedoms).flat_map(|i| (0..freedoms).map(move |j| (i, j)))
            .map(|(i, j)| (0..3).map(|a| c[i][a] * c[j][a]).sum::<f64>() * inverse[i][j]).sum::<f64>()
    }).fold(0.0, f64::max));
    let coarse = v.spacing.iter().chain(&cell).copied().fold(0.0, f64::max);
    Ok((pose, (corner * now.error.max(0.0) * shared).sqrt().hypot(BETWEEN * coarse)))
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPACING: [f64; 3] = [2.0, 1.0, 1.0];

    fn balls(size: [usize; 3], spacing: [f64; 3], centres: &[([f64; 3], f64)]) -> Volume<bool> {
        let v = Volume::new(size, spacing, vec![false; size.iter().product()]).unwrap();
        let values = (0..v.values.len()).map(|n| {
            let p = v.place(n);
            centres.iter().any(|(c, r)| (0..3).map(|a| (p[a] as f64 * spacing[a] - c[a]).powi(2)).sum::<f64>().sqrt() <= *r)
        }).collect();
        Volume { values, ..v }
    }

    #[test]
    fn volume_of_a_ball_in_millilitres() {
        let ball = balls([30, 60, 60], SPACING, &[([30.0, 30.0, 28.0], 20.0)]);
        let found = regions(&label(&ball, false).0, &ball.map(|v| if *v { 40.0 } else { 0.0 })).unwrap();
        assert_eq!(found.len(), 1);
        let truth = 4.0 / 3.0 * std::f64::consts::PI * 8.0;
        assert!((found[0].millilitres / truth - 1.0).abs() < 0.02 && found[0].mean == 40.0);
        assert!((found[0].centre[0] - 30.0).abs() < 1e-9 && (found[0].centre[2] - 28.0).abs() < 1e-9);
    }

    #[test]
    fn the_largest_area_is_number_one() {
        let two = balls([20, 40, 40], SPACING, &[([8.0, 8.0, 8.0], 4.0), ([26.0, 28.0, 28.0], 9.0)]);
        let (labels, count) = label(&two, true);
        assert_eq!((count, labels.values[(13 * 40 + 28) * 40 + 28], labels.values[(4 * 40 + 8) * 40 + 8]), (2, 1, 2));
    }

    #[test]
    fn distances_use_the_slice_thickness() {
        let mut v = Volume::new([5, 1, 5], [3.0, 1.0, 1.0], vec![true; 25]).unwrap();
        v.values[0] = false;
        let d = distance(&v);
        assert_eq!((d.values[5], d.values[1], d.values[9]), (3.0, 1.0, 5.0));
        let ball = balls([30, 60, 60], SPACING, &[([30.0, 30.0, 30.0], 15.0)]);
        let larger = grow(&ball, 4.0).unwrap();
        let far = border_distance(&larger, &ball).unwrap().unwrap();
        assert!(far.mean > 3.0 && far.mean < 4.0 && (far.largest - 4.0).abs() < 1e-9);
        assert_eq!(shrink(&ball, -1.0), Err(Error::Options));
    }

    #[test]
    fn a_hollow_ball_is_filled() {
        let ball = balls([30, 60, 60], SPACING, &[([30.0, 30.0, 30.0], 20.0)]);
        let core = balls([30, 60, 60], SPACING, &[([30.0, 30.0, 30.0], 12.0)]);
        let mut hollow = ball.clone();
        hollow.values.iter_mut().zip(&core.values).for_each(|(v, c)| *v &= !c);
        assert_eq!(fill_holes(&hollow), ball);
    }

    #[test]
    fn blur_and_resample_keep_a_flat_volume() {
        let flat = Volume::new([6, 20, 20], [5.0, 1.0, 1.0], vec![7.0f32; 2400]).unwrap();
        assert!(blur(&flat, 2.0).unwrap().values.iter().all(|v| (v - 7.0).abs() < 1e-4));
        let even = resample(&flat, [1.0; 3]).unwrap();
        assert_eq!(even.size, [26, 20, 20]);
        assert!(even.values.iter().all(|v| (v - 7.0).abs() < 1e-4));
        assert_eq!(resample(&flat, [0.0, 1.0, 1.0]), Err(Error::Options));
    }

    #[test]
    fn a_known_turn_is_found() {
        let shape = [30, 56, 60];
        let blobs = [([24.0, 20.0, 18.0], 9.0), ([34.0, 38.0, 40.0], 12.0), ([18.0, 40.0, 22.0], 7.0), ([42.0, 16.0, 42.0], 8.0)];
        let smooth = |centres: &[([f64; 3], f64)]| {
            let v = Volume::new(shape, SPACING, vec![0f32; shape.iter().product()]).unwrap();
            let values = (0..v.values.len()).map(|n| {
                let p = v.place(n);
                centres.iter().map(|(c, r)| 100.0 * (-(0..3).map(|a| (p[a] as f64 * SPACING[a] - c[a]).powi(2)).sum::<f64>() / (r * r)).exp()).sum::<f64>() as f32
            }).collect();
            Volume { values, ..v }
        };
        let start = Pose { turn: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], centre: [29.0, 27.5, 29.5], goes_to: [33.0, 24.0, 34.0] };
        let truth = start.moved(&[0.0, 0.0, 0.0, 0.12, -0.08, 0.15], 1.0, Kind::Rigid);
        let fixed = smooth(&blobs);
        // Round blobs can be turned exactly by moving their centres.
        let moving = smooth(&blobs.map(|(c, r)| (truth.place(c), r))).map(|v| 0.6 * v + 11.0);
        let found = align(&fixed, &moving, Kind::Rigid).unwrap();
        for p in [[0.0, 0.0, 0.0], [58.0, 55.0, 59.0], [58.0, 0.0, 59.0]] {
            let (a, b) = (apply(&found.matrix, p), truth.place(p));
            assert!((0..3).all(|k| (a[k] - b[k]).abs() < 0.4), "{found:?} {:?}", truth.matrix());
        }
        assert!(found.confidence > 0.99);
    }

    #[test]
    fn wrong_volumes_are_an_error() {
        assert_eq!(Volume::new([2, 2, 2], [1.0; 3], vec![0; 7]), Err(Error::Shape));
        assert_eq!(Volume::new([1, 1, 1], [1.0, 0.0, 1.0], vec![0]), Err(Error::Options));
        let flat = Volume::new([20, 20, 20], [1.0; 3], vec![1f32; 8000]).unwrap();
        assert_eq!(align(&flat, &flat, Kind::Rigid), Err(Error::NoAlignment));
    }
}
