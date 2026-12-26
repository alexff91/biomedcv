//! Python access to the Rust crate. The public functions are in the `biomedcv` package.

mod volume;

use biomedcv::{approach, filter, measure, motion, register, segment, strain, Error, Grid, Image};
use numpy::{ndarray::Array2, IntoPyArray, PyArray2, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::{exceptions::PyValueError, prelude::*};

type Plane<'py> = Bound<'py, PyArray2<f32>>;
type Planes<'py> = (Plane<'py>, Plane<'py>, Plane<'py>);

fn wrong(e: Error) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn list<T: numpy::Element + Copy>(a: &PyReadonlyArray2<'_, T>) -> Vec<T> {
    a.as_array().iter().copied().collect()
}

fn plane<'py, T: numpy::Element>(py: Python<'py>, rows: usize, cols: usize, v: Vec<T>) -> Bound<'py, PyArray2<T>> {
    Array2::from_shape_vec((rows, cols), v).expect("the core returns full grids").into_pyarray(py)
}

fn planes(py: Python<'_>, g: Grid<motion::Motion>) -> Planes<'_> {
    let pick = |f: fn(&motion::Motion) -> f32| plane(py, g.rows, g.cols, g.values.iter().map(f).collect());
    (pick(|m| m.down), pick(|m| m.right), pick(|m| m.confidence))
}

fn grid(down: &PyReadonlyArray2<'_, f32>, right: &PyReadonlyArray2<'_, f32>,
        confidence: &PyReadonlyArray2<'_, f32>, step: usize) -> PyResult<Grid<motion::Motion>> {
    if down.shape() != right.shape() || down.shape() != confidence.shape() {
        return Err(wrong(Error::Shape));
    }
    if step == 0 {
        return Err(wrong(Error::Options));
    }
    let values = list(down).into_iter().zip(list(right)).zip(list(confidence))
        .map(|((down, right), confidence)| motion::Motion { down, right, confidence }).collect();
    Ok(Grid { rows: down.shape()[0], cols: down.shape()[1], step, values })
}

#[pyfunction]
fn track<'py>(py: Python<'py>, first: PyReadonlyArray2<'py, u8>, second: PyReadonlyArray2<'py, u8>,
              half: usize, search: usize, step: usize) -> PyResult<Planes<'py>> {
    if first.shape() != second.shape() {
        return Err(wrong(Error::Shape));
    }
    let (h, w, a, b) = (first.shape()[0], first.shape()[1], list(&first), list(&second));
    let found = py.detach(|| motion::track(&a, &b, h, w, motion::Options { half, search, step })).map_err(wrong)?;
    Ok(planes(py, found))
}

#[pyfunction]
fn fill_unsure<'py>(py: Python<'py>, down: PyReadonlyArray2<'py, f32>, right: PyReadonlyArray2<'py, f32>,
                    confidence: PyReadonlyArray2<'py, f32>, start: f32) -> PyResult<Planes<'py>> {
    let g = grid(&down, &right, &confidence, 1)?;
    if !(0.0..1.0).contains(&start) {
        return Err(wrong(Error::Options));
    }
    Ok(planes(py, motion::fill_unsure(&g, start)))
}

#[pyfunction]
fn axial_strain<'py>(py: Python<'py>, down: PyReadonlyArray2<'py, f32>) -> PyResult<Plane<'py>> {
    let (h, w) = (down.shape()[0], down.shape()[1]);
    Ok(plane(py, h, w, strain::axial(&list(&down), h, w).map_err(wrong)?))
}

#[pyclass]
struct Pool {
    pool: strain::Pool,
    size: (usize, usize),
}

#[pymethods]
impl Pool {
    #[new]
    fn new(rows: usize, cols: usize, memory: f32) -> PyResult<Self> {
        Ok(Self { pool: strain::Pool::new(rows, cols, memory).map_err(wrong)?, size: (rows, cols) })
    }

    fn add(&mut self, strain: PyReadonlyArray2<'_, f32>) -> PyResult<f32> {
        if strain.shape() != [self.size.0, self.size.1] {
            return Err(wrong(Error::Shape));
        }
        self.pool.add(&list(&strain)).map_err(wrong)
    }

    fn map<'py>(&self, py: Python<'py>, least: f32) -> Option<Plane<'py>> {
        self.pool.map(least).map(|v| plane(py, self.size.0, self.size.1, v))
    }
}

#[pyfunction]
fn outline<'py>(py: Python<'py>, relative: PyReadonlyArray2<'py, f32>, share: f32) -> PyResult<Bound<'py, PyArray2<bool>>> {
    let (h, w) = (relative.shape()[0], relative.shape()[1]);
    Ok(plane(py, h, w, strain::outline(&list(&relative), h, w, share).map_err(wrong)?))
}

/// Returns rate, error, movement down, movement right, number of points.
#[pyfunction]
fn growth(down: PyReadonlyArray2<'_, f32>, right: PyReadonlyArray2<'_, f32>, confidence: PyReadonlyArray2<'_, f32>,
          step: usize, area: (f32, f32, f32, f32), trust: f32) -> PyResult<(f32, f32, f32, f32, usize)> {
    let g = grid(&down, &right, &confidence, step)?;
    let area = approach::Area { top: area.0, left: area.1, height: area.2, width: area.3 };
    let g = approach::growth(&g, area, trust).map_err(wrong)?;
    Ok((g.rate, g.error, g.down, g.right, g.points))
}

#[pyfunction]
fn dice(found: PyReadonlyArray2<'_, bool>, truth: PyReadonlyArray2<'_, bool>) -> PyResult<f64> {
    if found.shape() != truth.shape() {
        return Err(wrong(Error::Shape));
    }
    measure::dice(&list(&found), &list(&truth)).map_err(wrong)
}

#[pyfunction]
fn auc(score: PyReadonlyArray2<'_, f32>, truth: PyReadonlyArray2<'_, bool>) -> PyResult<Option<f64>> {
    if score.shape() != truth.shape() {
        return Err(wrong(Error::Shape));
    }
    measure::auc(&list(&score), &list(&truth)).map_err(wrong)
}

fn image<T: numpy::Element + Copy>(a: &PyReadonlyArray2<'_, T>) -> PyResult<Image<T>> {
    Image::new(a.shape()[0], a.shape()[1], list(a)).map_err(wrong)
}

fn back<'py, T: numpy::Element>(py: Python<'py>, i: Image<T>) -> Bound<'py, PyArray2<T>> {
    plane(py, i.rows, i.cols, i.values)
}

#[pyfunction]
fn blur<'py>(py: Python<'py>, a: PyReadonlyArray2<'py, f32>, sigma: f32) -> PyResult<Plane<'py>> {
    Ok(back(py, filter::blur(&image(&a)?, sigma).map_err(wrong)?))
}

#[pyfunction]
fn median_filter<'py>(py: Python<'py>, a: PyReadonlyArray2<'py, u8>, radius: usize) -> PyResult<Bound<'py, PyArray2<u8>>> {
    let a = image(&a)?;
    Ok(back(py, py.detach(|| filter::median_filter(&a, radius)).map_err(wrong)?))
}

#[pyfunction]
fn despeckle<'py>(py: Python<'py>, a: PyReadonlyArray2<'py, f32>, radius: usize, noise: Option<f32>) -> PyResult<Plane<'py>> {
    Ok(back(py, filter::despeckle(&image(&a)?, radius, noise).map_err(wrong)?))
}

#[pyfunction]
fn stretch<'py>(py: Python<'py>, a: PyReadonlyArray2<'py, f32>, low: f32, high: f32) -> PyResult<Bound<'py, PyArray2<u8>>> {
    Ok(back(py, filter::stretch(&image(&a)?, low, high).map_err(wrong)?))
}

#[pyfunction]
fn otsu(a: PyReadonlyArray2<'_, u8>) -> PyResult<(u8, f64)> {
    let t = segment::otsu(&image(&a)?);
    Ok((t.value, t.confidence))
}

#[pyfunction]
fn distance<'py>(py: Python<'py>, mask: PyReadonlyArray2<'py, bool>, spacing: (f64, f64)) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let m = image(&mask)?;
    Ok(back(py, py.detach(|| segment::distance(&m, spacing)).map_err(wrong)?))
}

#[pyfunction]
fn morph<'py>(py: Python<'py>, mask: PyReadonlyArray2<'py, bool>, radius: f64, what: &str) -> PyResult<Bound<'py, PyArray2<bool>>> {
    let m = image(&mask)?;
    let out = match what {
        "shrink" => segment::shrink(&m, radius),
        "grow" => segment::grow(&m, radius),
        "open" => segment::open(&m, radius),
        "close" => segment::close(&m, radius),
        _ => Err(Error::Options),
    };
    Ok(back(py, out.map_err(wrong)?))
}

#[pyfunction]
fn fill_holes<'py>(py: Python<'py>, mask: PyReadonlyArray2<'py, bool>, largest: Option<usize>) -> PyResult<Bound<'py, PyArray2<bool>>> {
    Ok(back(py, segment::fill_holes(&image(&mask)?, largest.unwrap_or(usize::MAX))))
}

type Labels<'py> = (Bound<'py, PyArray2<u32>>, u32);

#[pyfunction]
fn label<'py>(py: Python<'py>, mask: PyReadonlyArray2<'py, bool>, corners: bool) -> PyResult<Labels<'py>> {
    let (l, n) = segment::label(&image(&mask)?, corners);
    Ok((back(py, l), n))
}

#[pyfunction]
fn split_touching<'py>(py: Python<'py>, mask: PyReadonlyArray2<'py, bool>, least_distance: f64) -> PyResult<Labels<'py>> {
    let m = image(&mask)?;
    let (l, n) = py.detach(|| segment::split_touching(&m, least_distance)).map_err(wrong)?;
    Ok((back(py, l), n))
}

type Row = (u32, usize, (f64, f64), (usize, usize, usize, usize), f64, f64, f64);

#[pyfunction]
fn regions(labels: PyReadonlyArray2<'_, u32>, a: PyReadonlyArray2<'_, f32>) -> PyResult<Vec<Row>> {
    let found = segment::regions(&image(&labels)?, &image(&a)?).map_err(wrong)?;
    Ok(found.into_iter().map(|r| (r.label, r.area, r.centre, r.bounds, r.length, r.width, r.mean)).collect())
}

#[pyfunction]
fn align(py: Python<'_>, fixed: PyReadonlyArray2<'_, f32>, moving: PyReadonlyArray2<'_, f32>, kind: &str) -> PyResult<([f64; 6], f64, f64, f64)> {
    let kind = match kind {
        "shift" => register::Kind::Shift,
        "rigid" => register::Kind::Rigid,
        "affine" => register::Kind::Affine,
        _ => return Err(PyValueError::new_err("kind must be shift, rigid or affine")),
    };
    let (f, m) = (image(&fixed)?, image(&moving)?);
    let a = py.detach(|| register::align(&f, &m, kind)).map_err(wrong)?;
    Ok((a.matrix, a.confidence, a.error, a.overlap))
}

#[pyfunction]
fn warp<'py>(py: Python<'py>, a: PyReadonlyArray2<'py, f32>, matrix: [f64; 6], rows: usize, cols: usize, outside: f32) -> PyResult<Plane<'py>> {
    Ok(back(py, register::warp(&image(&a)?, &matrix, rows, cols, outside).map_err(wrong)?))
}

#[pyfunction]
fn counts(found: PyReadonlyArray2<'_, bool>, truth: PyReadonlyArray2<'_, bool>) -> PyResult<(usize, usize, usize, usize)> {
    if found.shape() != truth.shape() {
        return Err(wrong(Error::Shape));
    }
    let c = measure::Counts::new(&list(&found), &list(&truth)).map_err(wrong)?;
    Ok((c.true_positive, c.false_positive, c.false_negative, c.true_negative))
}

#[pyfunction]
fn border_distance(found: PyReadonlyArray2<'_, bool>, truth: PyReadonlyArray2<'_, bool>, spacing: (f64, f64)) -> PyResult<Option<(f64, f64, f64)>> {
    let d = measure::border_distance(&image(&found)?, &image(&truth)?, spacing).map_err(wrong)?;
    Ok(d.map(|d| (d.largest, d.percentile_95, d.mean)))
}

#[pyfunction]
fn psnr(a: PyReadonlyArray2<'_, f32>, reference: PyReadonlyArray2<'_, f32>, range: f64) -> PyResult<f64> {
    measure::psnr(&image(&a)?, &image(&reference)?, range).map_err(wrong)
}

#[pyfunction]
fn ssim(a: PyReadonlyArray2<'_, f32>, reference: PyReadonlyArray2<'_, f32>, range: f64) -> PyResult<f64> {
    measure::ssim(&image(&a)?, &image(&reference)?, range).map_err(wrong)
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(track, m)?)?;
    m.add_function(wrap_pyfunction!(fill_unsure, m)?)?;
    m.add_function(wrap_pyfunction!(axial_strain, m)?)?;
    m.add_function(wrap_pyfunction!(outline, m)?)?;
    m.add_function(wrap_pyfunction!(growth, m)?)?;
    m.add_function(wrap_pyfunction!(dice, m)?)?;
    m.add_function(wrap_pyfunction!(auc, m)?)?;
    m.add_function(wrap_pyfunction!(blur, m)?)?;
    m.add_function(wrap_pyfunction!(median_filter, m)?)?;
    m.add_function(wrap_pyfunction!(despeckle, m)?)?;
    m.add_function(wrap_pyfunction!(stretch, m)?)?;
    m.add_function(wrap_pyfunction!(otsu, m)?)?;
    m.add_function(wrap_pyfunction!(distance, m)?)?;
    m.add_function(wrap_pyfunction!(morph, m)?)?;
    m.add_function(wrap_pyfunction!(fill_holes, m)?)?;
    m.add_function(wrap_pyfunction!(label, m)?)?;
    m.add_function(wrap_pyfunction!(split_touching, m)?)?;
    m.add_function(wrap_pyfunction!(regions, m)?)?;
    m.add_function(wrap_pyfunction!(align, m)?)?;
    m.add_function(wrap_pyfunction!(warp, m)?)?;
    m.add_function(wrap_pyfunction!(counts, m)?)?;
    m.add_function(wrap_pyfunction!(border_distance, m)?)?;
    m.add_function(wrap_pyfunction!(psnr, m)?)?;
    m.add_function(wrap_pyfunction!(ssim, m)?)?;
    volume::add(m)?;
    m.add_class::<Pool>()
}
