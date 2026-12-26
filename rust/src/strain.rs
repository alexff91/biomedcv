//! Strain: how much tissue is deformed. Stiff tissue is deformed less than soft tissue.

use crate::filter::{gaussian, median, separable};
use crate::Error;

/// Rows used to fit one strain value.
pub const WINDOW: usize = 21;
/// Pixels at the border where strain is not reliable.
pub const EDGE: usize = 16;

/// Slope of the movement along depth, from a line fitted in a window. Negative means compression.
///
/// `down` is the movement along depth for every pixel, row by row.
pub fn axial(down: &[f32], rows: usize, cols: usize) -> Result<Vec<f32>, Error> {
    if rows == 0 || cols == 0 || down.len() != rows * cols {
        return Err(Error::Shape);
    }
    let half = (WINDOW / 2) as f32;
    let square: f32 = (0..WINDOW).map(|k| (k as f32 - half).powi(2)).sum();
    let line: Vec<f32> = (0..WINDOW).map(|k| (k as f32 - half) / square).collect();
    let slope = separable(down, rows, cols, &line, &[1.0]);
    Ok(separable(&slope, rows, cols, &[1.0 / 9.0; 9], &[1.0 / 9.0; 9]))
}

/// Combines strain from many pairs of frames into one map.
///
/// Pressing and releasing give strain of opposite sign, and a strong press says more than
/// a weak one. The pairs are combined by least squares: each strain image is multiplied by
/// the typical strain of its pair. Random errors have no fixed sign and cancel out.
#[derive(Clone, Debug)]
pub struct Pool {
    rows: usize,
    cols: usize,
    memory: f32,
    total: Vec<f32>,
    weight: f32,
}

impl Pool {
    /// `memory` is the share of the earlier pairs that is kept when a new pair arrives: 1 keeps all.
    pub fn new(rows: usize, cols: usize, memory: f32) -> Result<Self, Error> {
        if rows <= 2 * EDGE || cols <= 2 * EDGE {
            return Err(Error::Shape);
        }
        if !(0.0..=1.0).contains(&memory) {
            return Err(Error::Options);
        }
        Ok(Self { rows, cols, memory, total: vec![0.0; rows * cols], weight: 0.0 })
    }

    /// Adds one strain image. Returns the typical strain of this pair.
    pub fn add(&mut self, strain: &[f32]) -> Result<f32, Error> {
        if strain.len() != self.total.len() {
            return Err(Error::Shape);
        }
        let mut inner: Vec<f32> = (EDGE..self.rows - EDGE)
            .flat_map(|r| strain[r * self.cols + EDGE..(r + 1) * self.cols - EDGE].iter().copied()).collect();
        let typical = median(&mut inner);
        for (sum, s) in self.total.iter_mut().zip(strain) {
            *sum = self.memory * *sum + typical * s;
        }
        self.weight = self.memory * self.weight + typical * typical;
        Ok(typical)
    }

    /// Relative strain: 1 is ordinary tissue, 0 is not deformed at all.
    ///
    /// Returns nothing if the tissue was pressed less than `least` (for example 0.004).
    pub fn map(&self, least: f32) -> Option<Vec<f32>> {
        if self.weight <= 0.0 || self.weight < least * least {
            return None;
        }
        Some(self.total.iter().map(|v| v / self.weight).collect())
    }
}

/// The largest connected area with less than `share` of the ordinary strain (0.7 works well).
///
/// It always answers with the largest area, even if that area is only noise.
pub fn outline(relative: &[f32], rows: usize, cols: usize, share: f32) -> Result<Vec<bool>, Error> {
    if relative.len() != rows * cols || rows <= 2 * EDGE || cols <= 2 * EDGE {
        return Err(Error::Shape);
    }
    let smooth = gaussian(relative, rows, cols, 4.0);
    let inside = |r: usize, c: usize| r >= EDGE && r < rows - EDGE && c >= EDGE && c < cols - EDGE;
    let mut open: Vec<bool> = (0..rows * cols).map(|k| inside(k / cols, k % cols) && smooth[k] < share).collect();
    let mut best: Vec<usize> = Vec::new();
    for start in 0..open.len() {
        if !open[start] {
            continue;
        }
        open[start] = false;
        let mut area = vec![start];
        let mut next = 0;
        while next < area.len() {
            let (r, c) = (area[next] / cols, area[next] % cols);
            next += 1;
            // The border is never open, so the neighbours are always inside the image.
            for k in [(r - 1) * cols + c, (r + 1) * cols + c, r * cols + c - 1, r * cols + c + 1] {
                if open[k] {
                    open[k] = false;
                    area.push(k);
                }
            }
        }
        if area.len() > best.len() {
            best = area;
        }
    }
    let mut mask = vec![false; rows * cols];
    best.into_iter().for_each(|k| mask[k] = true);
    Ok(mask)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slope_of_a_straight_line() {
        let down: Vec<f32> = (0..60 * 40).map(|k| -0.02 * (k / 40) as f32).collect();
        let strain = axial(&down, 60, 40).unwrap();
        assert!((strain[30 * 40 + 20] + 0.02).abs() < 1e-5);
    }

    #[test]
    fn pressing_and_releasing_give_the_same_map() {
        let (rows, cols) = (80usize, 80usize);
        let shape: Vec<f32> = (0usize..rows * cols)
            .map(|k| if (k / cols).abs_diff(40) < 10 && (k % cols).abs_diff(40) < 10 { 0.25 } else { 1.0 }).collect();
        let mut pool = Pool::new(rows, cols, 1.0).unwrap();
        assert!(pool.map(0.0).is_none());
        for press in [-0.01f32, 0.02, -0.005] {
            let image: Vec<f32> = shape.iter().map(|s| press * s).collect();
            assert!((pool.add(&image).unwrap() - press).abs() < 1e-6);
        }
        let map = pool.map(0.004).unwrap();
        assert!(map.iter().zip(&shape).all(|(m, s)| (m - s).abs() < 1e-4));
        let area = outline(&map, rows, cols, 0.7).unwrap();
        assert!(area[40 * cols + 40] && !area[20 * cols + 20]);
    }

    #[test]
    fn too_small_images_are_an_error() {
        assert_eq!(Pool::new(20, 80, 1.0).unwrap_err(), Error::Shape);
        assert_eq!(Pool::new(80, 80, 1.5).unwrap_err(), Error::Options);
    }
}
