//! Areas in an image: threshold, clean up, separate, count and describe.

use crate::{Error, Image};
use rayon::prelude::*;

/// A threshold and how clearly it separates the two groups of pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Threshold {
    /// Pixels above this value belong to the bright group.
    pub value: u8,
    /// 0 to 1: the share of the variance that is explained by the two groups.
    /// Low values mean that there are no two clear groups.
    pub confidence: f64,
}

/// Otsu threshold: the value that separates dark and bright pixels best.
pub fn otsu(image: &Image<u8>) -> Threshold {
    let mut count = [0f64; 256];
    image.values.iter().for_each(|v| count[*v as usize] += 1.0);
    let n = image.values.len() as f64;
    let sum: f64 = count.iter().enumerate().map(|(v, c)| v as f64 * c).sum();
    let square: f64 = count.iter().enumerate().map(|(v, c)| (v * v) as f64 * c).sum();
    let total = square / n - (sum / n).powi(2);
    let (mut below, mut below_sum, mut best) = (0.0, 0.0, (0u8, 0.0));
    for (v, c) in count.iter().enumerate() {
        below += c;
        below_sum += v as f64 * c;
        let above = n - below;
        if below > 0.0 && above > 0.0 {
            let gap = below_sum / below - (sum - below_sum) / above;
            let between = below * above / (n * n) * gap * gap;
            // The small margin keeps the first of equal values.
            if between > best.1 * (1.0 + 1e-12) {
                best = (v as u8, between);
            }
        }
    }
    if total <= 0.0 {
        // A flat image: nothing is above its only value.
        return Threshold { value: image.values[0], confidence: 0.0 };
    }
    Threshold { value: best.0, confidence: (best.1 / total).clamp(0.0, 1.0) }
}

/// Splits the values into `classes` groups (2 to 5) with the smallest variance inside the groups.
///
/// Returns the largest value of every group but the last, and a confidence from 0 to 1.
/// Works for images and volumes, because the position of a value does not matter.
pub fn classes(values: &[u8], classes: usize) -> Result<(Vec<u8>, f64), Error> {
    if !(2..=5).contains(&classes) {
        return Err(Error::Options);
    }
    let mut count = [0f64; 257];
    let (mut sum, mut square) = ([0f64; 257], [0f64; 257]);
    values.iter().for_each(|v| count[*v as usize + 1] += 1.0);
    if count.iter().filter(|c| **c > 0.0).count() < classes {
        return Err(Error::TooFewPoints);
    }
    for v in 0..256 {
        let (c, x) = (count[v + 1], v as f64);
        sum[v + 1] = sum[v] + c * x;
        square[v + 1] = square[v] + c * x * x;
        count[v + 1] += count[v];
    }
    // Squared differences from the mean for the values a..b.
    let inside = |a: usize, b: usize| {
        let n = count[b] - count[a];
        if n > 0.0 { (square[b] - square[a] - (sum[b] - sum[a]).powi(2) / n).max(0.0) } else { f64::INFINITY }
    };
    // cost[b]: the best split of the values below b into the groups so far.
    let mut cost: Vec<f64> = (0..=256).map(|b| inside(0, b)).collect();
    let mut cuts = Vec::new();
    for _ in 1..classes {
        let mut next = vec![f64::INFINITY; 257];
        let mut from = vec![0usize; 257];
        for b in 1..=256 {
            for (a, before) in cost.iter().enumerate().take(b).skip(1) {
                let c = before + inside(a, b);
                if c < next[b] {
                    (next[b], from[b]) = (c, a);
                }
            }
        }
        cost = next;
        cuts.push(from);
    }
    let mut limits = Vec::new();
    let mut b = 256;
    for from in cuts.iter().rev() {
        b = from[b];
        limits.push((b - 1) as u8);
    }
    limits.reverse();
    Ok((limits, (1.0 - cost[256] / inside(0, 256)).clamp(0.0, 1.0)))
}

/// Distance from every pixel inside the mask to the nearest pixel outside it.
///
/// `spacing` is the size of a pixel (height, width), for example in millimetres.
/// The area outside the image is not counted. A mask without any outside gives infinity.
pub fn distance(mask: &Image<bool>, spacing: (f64, f64)) -> Result<Image<f64>, Error> {
    if !(spacing.0 > 0.0 && spacing.1 > 0.0 && spacing.0.is_finite() && spacing.1.is_finite()) {
        return Err(Error::Options);
    }
    let (rows, cols) = (mask.rows, mask.cols);
    // Exact squared distance: first along the columns, then along the rows.
    let mut turned = vec![0f64; rows * cols];
    turned.par_chunks_mut(rows).enumerate().for_each(|(c, line)| {
        let start: Vec<f64> = (0..rows).map(|r| if mask.values[r * cols + c] { f64::INFINITY } else { 0.0 }).collect();
        lower_envelope(&start, spacing.0, line);
    });
    let mut values = vec![0f64; rows * cols];
    values.par_chunks_mut(cols).enumerate().for_each(|(r, line)| {
        let start: Vec<f64> = (0..cols).map(|c| turned[c * rows + r]).collect();
        lower_envelope(&start, spacing.1, line);
        line.iter_mut().for_each(|v| *v = v.sqrt());
    });
    Ok(Image { rows, cols, values })
}

/// For every position the smallest value of start[k] + (distance to k) squared.
/// Method of Felzenszwalb and Huttenlocher, 2012.
pub(crate) fn lower_envelope(start: &[f64], pixel: f64, out: &mut [f64]) {
    let mut low: Vec<(usize, f64)> = Vec::new(); // parabola and where it starts to be the lowest
    for (q, value) in start.iter().enumerate().filter(|(_, v)| v.is_finite()) {
        let x = q as f64 * pixel;
        let mut from = f64::NEG_INFINITY;
        while let Some(&(p, begin)) = low.last() {
            let y = p as f64 * pixel;
            from = ((value + x * x) - (start[p] + y * y)) / (2.0 * (x - y));
            if from > begin {
                break;
            }
            low.pop();
            from = f64::NEG_INFINITY;
        }
        low.push((q, from));
    }
    let mut k = 0;
    for (q, slot) in out.iter_mut().enumerate() {
        if low.is_empty() {
            *slot = f64::INFINITY;
            continue;
        }
        let x = q as f64 * pixel;
        while k + 1 < low.len() && low[k + 1].1 <= x {
            k += 1;
        }
        let p = low[k].0;
        *slot = start[p] + (x - p as f64 * pixel).powi(2);
    }
}

/// Removes a border of `radius` pixels from every area (round shape).
pub fn shrink(mask: &Image<bool>, radius: f64) -> Result<Image<bool>, Error> {
    if radius.is_nan() || radius < 0.0 {
        return Err(Error::Options);
    }
    Ok(distance(mask, (1.0, 1.0))?.map(|d| *d > radius + 1e-9))
}

/// Adds a border of `radius` pixels to every area (round shape).
pub fn grow(mask: &Image<bool>, radius: f64) -> Result<Image<bool>, Error> {
    if radius.is_nan() || radius < 0.0 {
        return Err(Error::Options);
    }
    Ok(distance(&mask.map(|v| !v), (1.0, 1.0))?.map(|d| *d <= radius + 1e-9))
}

/// Removes small areas and thin bridges.
pub fn open(mask: &Image<bool>, radius: f64) -> Result<Image<bool>, Error> {
    grow(&shrink(mask, radius)?, radius)
}

/// Closes small gaps.
pub fn close(mask: &Image<bool>, radius: f64) -> Result<Image<bool>, Error> {
    shrink(&grow(mask, radius)?, radius)
}

/// Numbers the connected areas 1, 2, 3 and so on. 0 is outside. Pixels that touch at a corner
/// are connected only if `corners` is true. Returns the labels and the number of areas.
pub fn label(mask: &Image<bool>, corners: bool) -> (Image<u32>, u32) {
    let (rows, cols) = (mask.rows as isize, mask.cols as isize);
    let mut labels = mask.map(|_| 0u32);
    let mut count = 0;
    let mut open = Vec::new();
    for start in 0..mask.values.len() {
        if !mask.values[start] || labels.values[start] != 0 {
            continue;
        }
        count += 1;
        labels.values[start] = count;
        open.push(start);
        while let Some(k) = open.pop() {
            let (r, c) = (k as isize / cols, k as isize % cols);
            for (dr, dc) in NEIGHBOURS.iter().take(if corners { 8 } else { 4 }) {
                let (y, x) = (r + dr, c + dc);
                if y >= 0 && y < rows && x >= 0 && x < cols {
                    let next = (y * cols + x) as usize;
                    if mask.values[next] && labels.values[next] == 0 {
                        labels.values[next] = count;
                        open.push(next);
                    }
                }
            }
        }
    }
    (labels, count)
}

/// The four direct neighbours first, then the corners.
const NEIGHBOURS: [(isize, isize); 8] = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)];

/// Fills areas that are fully surrounded by the mask and have at most `largest` pixels.
///
/// The gap between three touching cells is a hole too. Use a small limit, or no filling at all,
/// before [`split_touching`].
pub fn fill_holes(mask: &Image<bool>, largest: usize) -> Image<bool> {
    let (labels, count) = label(&mask.map(|v| !v), false);
    let mut outside = vec![false; count as usize + 1];
    let mut size = vec![0usize; count as usize + 1];
    for (k, l) in labels.values.iter().enumerate() {
        size[*l as usize] += 1;
        let (r, c) = (k / mask.cols, k % mask.cols);
        if r == 0 || c == 0 || r + 1 == mask.rows || c + 1 == mask.cols {
            outside[*l as usize] = true;
        }
    }
    // Label 0 is the mask itself.
    labels.map(|l| *l == 0 || (!outside[*l as usize] && size[*l as usize] <= largest))
}

/// Separates round objects that touch each other, such as cells.
///
/// The middle of an object is far from its border. The areas grow from every middle until
/// they meet. Two middles count as one object if they are closer than `least_distance` pixels,
/// or if the passage between them is almost as wide as the narrower of the two. So long
/// objects without a narrow place stay whole. Returns labels like [`label`].
pub fn split_touching(mask: &Image<bool>, least_distance: f64) -> Result<(Image<u32>, u32), Error> {
    if !(least_distance >= 1.0 && least_distance.is_finite()) {
        return Err(Error::Options);
    }
    let (rows, cols) = (mask.rows, mask.cols);
    // The outside of the image counts as border here, so that every area has a middle.
    let mut framed = Image { rows: rows + 2, cols: cols + 2, values: vec![false; (rows + 2) * (cols + 2)] };
    for r in 0..rows {
        framed.values[(r + 1) * (cols + 2) + 1..][..cols].copy_from_slice(&mask.values[r * cols..(r + 1) * cols]);
    }
    let full = distance(&framed, (1.0, 1.0))?;
    let depth: Vec<f32> = (0..rows * cols).map(|k| full.values[(k / cols + 1) * (cols + 2) + k % cols + 1] as f32).collect();
    let smooth = crate::filter::gaussian(&depth, rows, cols, 1.0);

    // Pixels are added from the middle of the objects outwards. `group` points from a part to
    // the part that it was joined to.
    let mut order: Vec<usize> = (0..rows * cols).filter(|k| mask.values[*k]).collect();
    order.sort_by(|a, b| smooth[*b].total_cmp(&smooth[*a]).then(a.cmp(b)));
    let mut part = vec![u32::MAX; rows * cols];
    let mut group: Vec<u32> = Vec::new();
    let mut middle: Vec<usize> = Vec::new();
    fn root(group: &mut [u32], mut p: u32) -> u32 {
        while group[p as usize] != p {
            group[p as usize] = group[group[p as usize] as usize];
            p = group[p as usize];
        }
        p
    }
    for k in order {
        let (r, c) = ((k / cols) as isize, (k % cols) as isize);
        let mut near: Vec<u32> = NEIGHBOURS.iter().filter_map(|(dr, dc)| {
            let (y, x) = (r + dr, c + dc);
            let inside = y >= 0 && y < rows as isize && x >= 0 && x < cols as isize;
            let p = if inside { part[y as usize * cols + x as usize] } else { u32::MAX };
            (p != u32::MAX).then(|| root(&mut group, p))
        }).collect();
        if near.is_empty() {
            part[k] = group.len() as u32;
            group.push(part[k]);
            middle.push(k);
            continue;
        }
        // The part with the deepest middle comes first.
        near.sort_by(|a, b| smooth[middle[*b as usize]].total_cmp(&smooth[middle[*a as usize]]).then(a.cmp(b)));
        near.dedup();
        part[k] = near[0];
        for other in &near[1..] {
            let (a, b) = (middle[near[0] as usize], middle[*other as usize]);
            let apart = ((a / cols).abs_diff(b / cols) as f64).hypot((a % cols).abs_diff(b % cols) as f64);
            if apart < least_distance || smooth[k] > NARROW * smooth[b] {
                group[*other as usize] = near[0];
            }
        }
    }
    // Numbers without gaps, in reading order.
    let mut number = vec![0u32; group.len()];
    let mut count = 0;
    let values = part.iter().map(|p| {
        if *p == u32::MAX {
            return 0;
        }
        let p = root(&mut group, *p) as usize;
        if number[p] == 0 {
            count += 1;
            number[p] = count;
        }
        number[p]
    }).collect();
    Ok((Image { rows, cols, values }, count))
}

/// A passage narrower than this share of an object separates it from its neighbour.
const NARROW: f32 = 0.85;

/// Size, place and shape of one area.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Region {
    pub label: u32,
    /// Number of pixels.
    pub area: usize,
    /// Centre: row and column.
    pub centre: (f64, f64),
    /// First row, first column, last row + 1, last column + 1.
    pub bounds: (usize, usize, usize, usize),
    /// Length and width of the ellipse with the same shape.
    pub length: f64,
    pub width: f64,
    /// Mean value of the image inside the area.
    pub mean: f64,
}

/// Describes every labelled area. The areas are sorted by label.
pub fn regions(labels: &Image<u32>, image: &Image<f32>) -> Result<Vec<Region>, Error> {
    labels.same_size(image)?;
    #[derive(Clone)]
    struct Sum { n: f64, r: f64, c: f64, rr: f64, cc: f64, rc: f64, v: f64, b: (usize, usize, usize, usize) }
    let mut sums: std::collections::BTreeMap<u32, Sum> = std::collections::BTreeMap::new();
    for (k, l) in labels.values.iter().enumerate().filter(|(_, l)| **l != 0) {
        let (r, c) = (k / labels.cols, k % labels.cols);
        let s = sums.entry(*l).or_insert(Sum { n: 0.0, r: 0.0, c: 0.0, rr: 0.0, cc: 0.0, rc: 0.0, v: 0.0, b: (r, c, r + 1, c + 1) });
        let (y, x) = (r as f64, c as f64);
        s.n += 1.0;
        s.r += y;
        s.c += x;
        s.rr += y * y;
        s.cc += x * x;
        s.rc += y * x;
        s.v += image.values[k] as f64;
        s.b = (s.b.0.min(r), s.b.1.min(c), s.b.2.max(r + 1), s.b.3.max(c + 1));
    }
    Ok(sums.into_iter().map(|(label, s)| {
        let centre = (s.r / s.n, s.c / s.n);
        // A pixel is a square, not a point: that adds 1/12 to the variance.
        let yy = s.rr / s.n - centre.0 * centre.0 + 1.0 / 12.0;
        let xx = s.cc / s.n - centre.1 * centre.1 + 1.0 / 12.0;
        let xy = s.rc / s.n - centre.0 * centre.1;
        let part = ((yy - xx) / 2.0).hypot(xy);
        let axis = |v: f64| 4.0 * v.max(0.0).sqrt();
        Region {
            label, area: s.n as usize, centre, bounds: s.b,
            length: axis((yy + xx) / 2.0 + part), width: axis((yy + xx) / 2.0 - part), mean: s.v / s.n,
        }
    }).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mask(rows: &[&str]) -> Image<bool> {
        Image::new(rows.len(), rows[0].len(), rows.iter().flat_map(|r| r.chars().map(|c| c == '#')).collect()).unwrap()
    }

    fn discs(size: usize, centres: &[(f64, f64)], radius: f64) -> Image<bool> {
        let values = (0..size * size).map(|k| centres.iter()
            .any(|(r, c)| ((k / size) as f64 - r).hypot((k % size) as f64 - c) <= radius)).collect();
        Image::new(size, size, values).unwrap()
    }

    #[test]
    fn otsu_finds_two_groups() {
        let two = Image::new(1, 4, vec![10, 12, 200, 202]).unwrap();
        let t = otsu(&two);
        assert!(t.value >= 12 && t.value < 200 && t.confidence > 0.99);
        assert_eq!(otsu(&Image::new(2, 2, vec![9; 4]).unwrap()), Threshold { value: 9, confidence: 0.0 });
    }

    #[test]
    fn classes_find_three_groups() {
        let (limits, confidence) = classes(&[10, 11, 12, 100, 101, 200, 201, 203], 3).unwrap();
        assert!((12..100).contains(&limits[0]) && (101..200).contains(&limits[1]) && confidence > 0.99);
        assert_eq!(classes(&[1, 2], 3), Err(Error::TooFewPoints));
        assert_eq!(classes(&[1, 2], 1), Err(Error::Options));
    }

    #[test]
    fn label_with_and_without_corners() {
        let m = mask(&["#..", ".#.", "..#"]);
        assert_eq!(label(&m, false).1, 3);
        assert_eq!(label(&m, true).1, 1);
        assert_eq!(label(&m.map(|_| false), true).1, 0);
    }

    #[test]
    fn distance_to_the_outside() {
        let d = distance(&mask(&[".###", "####"]), (2.0, 1.0)).unwrap();
        assert_eq!(d.values, [0.0, 1.0, 2.0, 3.0, 2.0, 5f64.sqrt(), 8f64.sqrt(), 13f64.sqrt()]);
        assert!(distance(&mask(&["##"]), (1.0, 1.0)).unwrap().values.iter().all(|v| v.is_infinite()));
        assert_eq!(distance(&mask(&["#."]), (0.0, 1.0)), Err(Error::Options));
    }

    #[test]
    fn holes_are_filled_but_bays_are_not() {
        assert_eq!(fill_holes(&mask(&["###.", "#.#.", "###."]), 1), mask(&["###.", "###.", "###."]));
        assert_eq!(fill_holes(&mask(&["###", "#..", "###"]), 9), mask(&["###", "#..", "###"]));
        assert_eq!(fill_holes(&mask(&["####", "#..#", "####"]), 1), mask(&["####", "#..#", "####"]));
    }

    #[test]
    fn open_removes_a_point_and_close_fills_a_gap() {
        let mut m = discs(60, &[(30.0, 30.0)], 12.0);
        m.values[3] = true;
        assert!(!open(&m, 2.0).unwrap().values[3]);
        m.values[30 * 60 + 30] = false;
        assert!(close(&m, 2.0).unwrap().values[30 * 60 + 30]);
    }

    #[test]
    fn touching_discs_are_separated() {
        let m = discs(80, &[(40.0, 25.0), (40.0, 47.0)], 12.0);
        assert_eq!(label(&m, true).1, 1);
        let (labels, count) = split_touching(&m, 8.0).unwrap();
        assert_eq!(count, 2);
        assert_ne!(labels.values[40 * 80 + 25], labels.values[40 * 80 + 47]);
        assert!(labels.values.iter().zip(&m.values).all(|(l, v)| (*l > 0) == *v));
        assert_eq!(split_touching(&discs(80, &[(40.0, 40.0)], 15.0), 8.0).unwrap().1, 1);
        // A long object without a narrow place is one object.
        assert_eq!(split_touching(&mask(&["#".repeat(60).as_str(); 9]), 8.0).unwrap().1, 1);
    }

    #[test]
    fn region_of_a_bar() {
        let m = mask(&["......", ".####.", "......"]);
        let found = regions(&label(&m, false).0, &m.map(|v| if *v { 7.0 } else { 0.0 })).unwrap();
        assert_eq!(found.len(), 1);
        let r = found[0];
        assert_eq!((r.area, r.centre, r.bounds, r.mean), (4, (1.0, 2.5), (1, 1, 2, 5), 7.0));
        assert!(r.length > 4.0 && r.width < 1.2);
    }
}
