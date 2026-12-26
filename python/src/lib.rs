//! Python access to the Rust crate. The public functions are in the `biomedcv` package.

use biomedcv::{approach, measure, motion, strain, Error, Grid};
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

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(track, m)?)?;
    m.add_function(wrap_pyfunction!(fill_unsure, m)?)?;
    m.add_function(wrap_pyfunction!(axial_strain, m)?)?;
    m.add_function(wrap_pyfunction!(outline, m)?)?;
    m.add_function(wrap_pyfunction!(growth, m)?)?;
    m.add_function(wrap_pyfunction!(dice, m)?)?;
    m.add_function(wrap_pyfunction!(auc, m)?)?;
    m.add_class::<Pool>()
}
