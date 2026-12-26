//! Is an object coming closer? An object that approaches grows in the image.
//!
//! The growth between two frames gives the time to contact without knowing the size of the
//! object, its distance or the camera. The answer assumes a constant speed.

use crate::motion::Motion;
use crate::{Error, Grid};

/// An area of the image, in pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Area {
    pub top: f32,
    pub left: f32,
    pub height: f32,
    pub width: f32,
}

/// How an area changed between two frames.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Growth {
    /// Growth in size: 0.02 means 2% larger. Negative means smaller.
    pub rate: f32,
    /// Standard error of the growth.
    pub error: f32,
    /// Movement of the centre of the area.
    pub down: f32,
    pub right: f32,
    /// Number of points that were used.
    pub points: usize,
}

impl Growth {
    /// Frames left until contact, counted from the second frame, or nothing if the object is not
    /// clearly coming closer. `frames` is the distance between the two frames that were compared.
    ///
    /// The three values are the earliest, the most likely and the latest time (about 95%).
    pub fn frames_to_contact(&self, frames: f32) -> Option<(f32, f32, f32)> {
        let margin = 2.0 * self.error;
        if self.rate <= margin {
            return None;
        }
        Some((frames / (self.rate + margin), frames / self.rate, frames / (self.rate - margin)))
    }
}

/// Fits one movement and one growth to the points inside the area.
///
/// Points with confidence below `trust` are left out. Points that do not fit the common
/// movement, such as background, lose their weight step by step.
pub fn growth(found: &Grid<Motion>, area: Area, trust: f32) -> Result<Growth, Error> {
    let (middle_r, middle_c) = (area.top + area.height / 2.0, area.left + area.width / 2.0);
    let points: Vec<[f64; 4]> = found.values.iter().enumerate().filter_map(|(k, m)| {
        let r = (k / found.cols * found.step) as f32 - middle_r;
        let c = (k % found.cols * found.step) as f32 - middle_c;
        let inside = r.abs() <= area.height / 2.0 && c.abs() <= area.width / 2.0;
        (inside && m.confidence >= trust).then_some([r as f64, c as f64, m.down as f64, m.right as f64])
    }).collect();
    if points.len() < 12 {
        return Err(Error::TooFewPoints);
    }
    let mut weight = vec![1.0f64; points.len()];
    let (mut rate, mut down, mut right, mut error) = (0.0, 0.0, 0.0, 0.0);
    for _ in 0..10 {
        // Weighted least squares for down = a + rate * r and right = b + rate * c.
        let total: f64 = weight.iter().sum();
        let mean = |i: usize| points.iter().zip(&weight).map(|(p, w)| p[i] * w).sum::<f64>() / total;
        let m = [mean(0), mean(1), mean(2), mean(3)];
        let (mut top, mut bottom) = (0.0, 0.0);
        for (p, w) in points.iter().zip(&weight) {
            let (r, c) = (p[0] - m[0], p[1] - m[1]);
            top += w * (r * (p[2] - m[2]) + c * (p[3] - m[3]));
            bottom += w * (r * r + c * c);
        }
        if bottom <= 0.0 {
            return Err(Error::TooFewPoints);
        }
        rate = top / bottom;
        (down, right) = (m[2] - rate * m[0], m[3] - rate * m[1]);
        let miss: Vec<f64> = points.iter()
            .map(|p| (p[2] - down - rate * p[0]).hypot(p[3] - right - rate * p[1])).collect();
        let mut sorted = miss.clone();
        sorted.sort_by(f64::total_cmp);
        let limit = 3.0 * sorted[sorted.len() / 2].max(0.02);
        let spread: f64 = miss.iter().zip(&weight).map(|(e, w)| w * e * e).sum::<f64>() / (2.0 * total);
        // Neighbouring points share pixels, so only one point in each block is independent.
        let shared = (17.0 / found.step as f64).powi(2).max(1.0);
        error = (spread * shared / bottom).sqrt();
        for (w, e) in weight.iter_mut().zip(&miss) {
            *w = if *e < limit { (1.0 - (e / limit).powi(2)).powi(2) } else { 0.0 };
        }
        if weight.iter().filter(|w| **w > 0.0).count() < 12 {
            return Err(Error::TooFewPoints);
        }
    }
    Ok(Growth { rate: rate as f32, error: error as f32, down: down as f32, right: right as f32, points: points.len() })
}

impl Area {
    /// The same area in the second frame.
    pub fn follow(&self, g: &Growth) -> Area {
        let (height, width) = (self.height * (1.0 + g.rate), self.width * (1.0 + g.rate));
        Area {
            top: self.top + g.down - (height - self.height) / 2.0,
            left: self.left + g.right - (width - self.width) / 2.0,
            height,
            width,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field(rate: f32) -> Grid<Motion> {
        let values = (0..40 * 40).map(|k| {
            let (r, c) = ((k / 40 * 4) as f32, (k % 40 * 4) as f32);
            let small = ((k * 7919) % 13) as f32 / 13.0 - 0.5;
            let inside = (40.0..120.0).contains(&r) && (40.0..120.0).contains(&c);
            let g = if inside { rate } else { 0.0 };
            Motion { down: g * (r - 80.0) + 1.0 + 0.05 * small, right: g * (c - 80.0) - 2.0, confidence: 0.9 }
        }).collect();
        Grid { rows: 40, cols: 40, step: 4, values }
    }

    #[test]
    fn growth_and_time_to_contact() {
        let area = Area { top: 40.0, left: 40.0, height: 78.0, width: 78.0 };
        let g = growth(&field(0.02), area, 0.5).unwrap();
        assert!((g.rate - 0.02).abs() < 0.001 && (g.down - 1.0).abs() < 0.1 && (g.right + 2.0).abs() < 0.1, "{g:?}");
        let (early, likely, late) = g.frames_to_contact(2.0).unwrap();
        assert!(early < 100.0 && (likely - 100.0).abs() < 6.0 && late > 100.0);
        assert!(area.follow(&g).width > area.width);
    }

    #[test]
    fn no_contact_when_the_object_moves_away_or_stays() {
        let area = Area { top: 40.0, left: 40.0, height: 78.0, width: 78.0 };
        assert!(growth(&field(-0.02), area, 0.5).unwrap().frames_to_contact(1.0).is_none());
        assert!(growth(&field(0.0), area, 0.5).unwrap().frames_to_contact(1.0).is_none());
        assert_eq!(growth(&field(0.0), area, 0.95), Err(Error::TooFewPoints));
    }
}
