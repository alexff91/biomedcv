//! Small image filters. The border is repeated.

/// Index of a neighbour, kept inside the image.
fn near(k: usize, offset: isize, n: usize) -> usize {
    (k as isize + offset).clamp(0, n as isize - 1) as usize
}

/// Weighted sum of neighbours along columns, then along rows.
pub fn separable(image: &[f32], rows: usize, cols: usize, along_rows: &[f32], along_cols: &[f32]) -> Vec<f32> {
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

pub fn gaussian(image: &[f32], rows: usize, cols: usize, sigma: f32) -> Vec<f32> {
    let half = (3.0 * sigma).ceil() as isize;
    let mut kernel: Vec<f32> = (-half..=half).map(|x| (-(x * x) as f32 / (2.0 * sigma * sigma)).exp()).collect();
    let total: f32 = kernel.iter().sum();
    kernel.iter_mut().for_each(|v| *v /= total);
    separable(image, rows, cols, &kernel, &kernel)
}

/// Median of the 3 x 3 neighbourhood.
pub fn median3(image: &[f32], rows: usize, cols: usize) -> Vec<f32> {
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
pub fn median(values: &mut [f32]) -> f32 {
    let n = values.len();
    if n == 0 {
        return 0.0;
    }
    values.sort_by(f32::total_cmp);
    if n % 2 == 1 { values[n / 2] } else { 0.5 * (values[n / 2 - 1] + values[n / 2]) }
}
