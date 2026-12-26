//! Python access to the three-dimensional functions.

use crate::wrong;
use biomedcv::{register::Kind, volume as v, Error};
use numpy::{ndarray::Array3, IntoPyArray, PyArray3, PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::{exceptions::PyValueError, prelude::*};

type Spacing = [f64; 3];
type Cube<'py, T> = Bound<'py, PyArray3<T>>;

fn volume<T: numpy::Element + Copy>(a: &PyReadonlyArray3<'_, T>, spacing: Spacing) -> PyResult<v::Volume<T>> {
    let s = a.shape();
    v::Volume::new([s[0], s[1], s[2]], spacing, a.as_array().iter().copied().collect()).map_err(wrong)
}

fn back<'py, T: numpy::Element>(py: Python<'py>, x: v::Volume<T>) -> Cube<'py, T> {
    Array3::from_shape_vec((x.size[0], x.size[1], x.size[2]), x.values).expect("the core returns full volumes").into_pyarray(py)
}

#[pyfunction]
fn blur3<'py>(py: Python<'py>, a: PyReadonlyArray3<'py, f32>, spacing: Spacing, sigma: f64) -> PyResult<Cube<'py, f32>> {
    let a = volume(&a, spacing)?;
    Ok(back(py, py.detach(|| v::blur(&a, sigma)).map_err(wrong)?))
}

#[pyfunction]
fn distance3<'py>(py: Python<'py>, a: PyReadonlyArray3<'py, bool>, spacing: Spacing) -> PyResult<Cube<'py, f64>> {
    let a = volume(&a, spacing)?;
    Ok(back(py, py.detach(|| v::distance(&a))))
}

#[pyfunction]
fn morph3<'py>(py: Python<'py>, a: PyReadonlyArray3<'py, bool>, spacing: Spacing, radius: f64, what: &str) -> PyResult<Cube<'py, bool>> {
    let a = volume(&a, spacing)?;
    let out = py.detach(|| match what {
        "shrink" => v::shrink(&a, radius),
        "grow" => v::grow(&a, radius),
        "open" => v::open(&a, radius),
        "close" => v::close(&a, radius),
        "fill" => Ok(v::fill_holes(&a)),
        _ => Err(Error::Options),
    });
    Ok(back(py, out.map_err(wrong)?))
}

#[pyfunction]
fn label3<'py>(py: Python<'py>, a: PyReadonlyArray3<'py, bool>, spacing: Spacing, corners: bool) -> PyResult<(Cube<'py, u32>, u32)> {
    let a = volume(&a, spacing)?;
    let (labels, count) = py.detach(|| v::label(&a, corners));
    Ok((back(py, labels), count))
}

type Row = (u32, usize, f64, [f64; 3], [(usize, usize); 3], f64);

#[pyfunction]
fn regions3(labels: PyReadonlyArray3<'_, u32>, image: PyReadonlyArray3<'_, f32>, spacing: Spacing) -> PyResult<Vec<Row>> {
    let found = v::regions(&volume(&labels, spacing)?, &volume(&image, spacing)?).map_err(wrong)?;
    Ok(found.into_iter().map(|r| (r.label, r.voxels, r.millilitres, r.centre, r.bounds, r.mean)).collect())
}

#[pyfunction]
fn border_distance3(py: Python<'_>, a: PyReadonlyArray3<'_, bool>, b: PyReadonlyArray3<'_, bool>, spacing: Spacing) -> PyResult<Option<(f64, f64, f64)>> {
    let (a, b) = (volume(&a, spacing)?, volume(&b, spacing)?);
    let d = py.detach(|| v::border_distance(&a, &b)).map_err(wrong)?;
    Ok(d.map(|d| (d.largest, d.percentile_95, d.mean)))
}

#[pyfunction]
fn resample3<'py>(py: Python<'py>, a: PyReadonlyArray3<'py, f32>, spacing: Spacing, new: Spacing) -> PyResult<Cube<'py, f32>> {
    let a = volume(&a, spacing)?;
    Ok(back(py, py.detach(|| v::resample(&a, new)).map_err(wrong)?))
}

#[pyfunction]
fn warp3<'py>(py: Python<'py>, a: PyReadonlyArray3<'py, f32>, spacing: Spacing, matrix: v::Matrix, size: [usize; 3],
              new: Spacing, outside: f32) -> PyResult<Cube<'py, f32>> {
    let a = volume(&a, spacing)?;
    Ok(back(py, py.detach(|| v::warp(&a, &matrix, size, new, outside)).map_err(wrong)?))
}

#[pyfunction]
fn align3(py: Python<'_>, fixed: PyReadonlyArray3<'_, f32>, spacing: Spacing, moving: PyReadonlyArray3<'_, f32>,
          moving_spacing: Spacing, kind: &str) -> PyResult<(v::Matrix, f64, f64, f64)> {
    let kind = match kind {
        "shift" => Kind::Shift,
        "rigid" => Kind::Rigid,
        "affine" => Kind::Affine,
        _ => return Err(PyValueError::new_err("kind must be shift, rigid or affine")),
    };
    let (f, m) = (volume(&fixed, spacing)?, volume(&moving, moving_spacing)?);
    let a = py.detach(|| v::align(&f, &m, kind)).map_err(wrong)?;
    Ok((a.matrix, a.confidence, a.error, a.overlap))
}

#[pyfunction]
fn classes(values: numpy::PyReadonlyArray1<'_, u8>, count: usize) -> PyResult<(Vec<u16>, f64)> {
    let (limits, confidence) = biomedcv::segment::classes(&values.as_array().iter().copied().collect::<Vec<_>>(), count).map_err(wrong)?;
    Ok((limits.into_iter().map(u16::from).collect(), confidence))
}

pub fn add(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(blur3, m)?)?;
    m.add_function(wrap_pyfunction!(distance3, m)?)?;
    m.add_function(wrap_pyfunction!(morph3, m)?)?;
    m.add_function(wrap_pyfunction!(label3, m)?)?;
    m.add_function(wrap_pyfunction!(regions3, m)?)?;
    m.add_function(wrap_pyfunction!(border_distance3, m)?)?;
    m.add_function(wrap_pyfunction!(resample3, m)?)?;
    m.add_function(wrap_pyfunction!(warp3, m)?)?;
    m.add_function(wrap_pyfunction!(align3, m)?)?;
    m.add_function(wrap_pyfunction!(classes, m)?)
}
