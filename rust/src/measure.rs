//! Agreement between an area that was found and the true area.

use crate::Error;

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
}
