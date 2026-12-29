//! Core numeric operations for rustmatic: an Octave/MATLAB-like toolbox built on `ndarray`.
//!
//! Every numeric value is a 2-D [`Matrix`] of `f64`; scalars are 1x1 matrices.

pub mod array_more;
pub mod array_utils;
pub mod bessel;
pub mod builtin;
pub mod common_extra;
pub mod comp_geometry;
pub mod complex;
pub mod complex_stats;
pub mod coordinates;
pub mod decomp;
pub mod dense;
pub mod dense_ops;
pub mod descriptive_extra;
pub mod distributions;
pub mod elementwise_more;
pub mod error;
pub mod fft;
pub mod fileio;
pub mod filter_extra;
pub mod format;
pub mod geometry_extra;
pub mod grid_extra;
pub mod index;
pub mod interpolation_extra;
pub mod linalg;
pub mod linalg_more;
pub mod matfun_extra;
pub mod matrix_extra;
pub mod numeric_more;
pub mod ode;
pub mod ops;
pub mod optimize;
pub mod padding_extra;
pub mod plot;
pub mod poly_interp;
pub mod polynomial;
pub mod polynomial_extra;
pub mod polynomial_options;
pub mod programming;
pub mod quadrature;
pub mod quantile_extra;
pub mod rearrange_extra;
pub mod reduce;
pub mod roots_extra;
pub mod set_extra;
pub mod signal_extra;
pub mod signal_more;
pub mod sparse_dense;
pub mod special_functions;
pub mod stat_tests;
pub mod statistics_extra;
pub mod string_funcs;
pub mod trig_extra;

pub use error::{Error, Result};
pub use ndarray::{Array2, array};

pub type Matrix = Array2<f64>;

/// Creates a 1x1 matrix.
pub fn scalar(x: f64) -> Matrix {
    Matrix::from_elem((1, 1), x)
}

/// Builds a matrix from row vectors, checking that all rows have equal length.
pub fn from_rows(rows: Vec<Vec<f64>>) -> Result<Matrix> {
    let c = rows.first().map_or(0, Vec::len);
    if rows.iter().any(|r| r.len() != c) {
        return Err(Error::new("vertical dimensions mismatch"));
    }
    let r = rows.len();
    Ok(Matrix::from_shape_vec((r, c), rows.into_iter().flatten().collect()).unwrap())
}

/// Builds a 1xN row vector.
pub fn row(v: Vec<f64>) -> Matrix {
    let n = v.len();
    Matrix::from_shape_vec((1, n), v).unwrap()
}

/// Builds an Nx1 column vector.
pub fn col(v: Vec<f64>) -> Matrix {
    let n = v.len();
    Matrix::from_shape_vec((n, 1), v).unwrap()
}

/// Returns the single element of a 1x1 matrix.
pub fn as_scalar(m: &Matrix) -> Result<f64> {
    if m.len() == 1 {
        Ok(m[[0, 0]])
    } else {
        Err(Error::new("expected a scalar value"))
    }
}

/// Octave truthiness: non-empty and all elements non-zero.
pub fn is_true(m: &Matrix) -> bool {
    !m.is_empty() && m.iter().all(|&x| x != 0.0)
}

/// Octave `a:step:b` range as a row vector.
pub fn range(start: f64, step: f64, stop: f64) -> Matrix {
    if step == 0.0 || (step > 0.0 && start > stop) || (step < 0.0 && start < stop) {
        return Matrix::zeros((1, 0));
    }
    let n = ((stop - start) / step * (1.0 + 1e-10)).floor() as usize + 1;
    row((0..n).map(|i| start + i as f64 * step).collect())
}

/// `linspace(a, b, n)` as a row vector.
pub fn linspace(a: f64, b: f64, n: usize) -> Matrix {
    match n {
        0 => Matrix::zeros((1, 0)),
        1 => scalar(b),
        _ => row((0..n)
            .map(|i| a + (b - a) * i as f64 / (n - 1) as f64)
            .collect()),
    }
}

/// Column `j` (zero-based) as an Nx1 matrix; used by `for` loops over matrices.
pub fn column(m: &Matrix, j: usize) -> Matrix {
    col(m.column(j).to_vec())
}

/// Horizontal concatenation.
pub fn hcat(parts: &[Matrix]) -> Result<Matrix> {
    let parts: Vec<&Matrix> = parts.iter().filter(|p| !p.is_empty()).collect();
    let Some(first) = parts.first() else {
        return Ok(Matrix::zeros((0, 0)));
    };
    let r = first.nrows();
    if parts.iter().any(|p| p.nrows() != r) {
        return Err(Error::new("horizontal dimensions mismatch"));
    }
    let views: Vec<_> = parts.iter().map(|p| p.view()).collect();
    Ok(ndarray::concatenate(ndarray::Axis(1), &views).unwrap())
}

/// Vertical concatenation.
pub fn vcat(parts: &[Matrix]) -> Result<Matrix> {
    let parts: Vec<&Matrix> = parts.iter().filter(|p| !p.is_empty()).collect();
    let Some(first) = parts.first() else {
        return Ok(Matrix::zeros((0, 0)));
    };
    let c = first.ncols();
    if parts.iter().any(|p| p.ncols() != c) {
        return Err(Error::new("vertical dimensions mismatch"));
    }
    let views: Vec<_> = parts.iter().map(|p| p.view()).collect();
    Ok(ndarray::concatenate(ndarray::Axis(0), &views).unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ndarray_matmul_works() {
        let a = array![[1.0, 2.0], [3.0, 4.0]];
        let b = array![[5.0, 6.0], [7.0, 8.0]];
        assert_eq!(array![[19.0, 22.0], [43.0, 50.0]], a.dot(&b));
    }

    #[test]
    fn ranges() {
        assert_eq!(range(1.0, 1.0, 4.0), row(vec![1.0, 2.0, 3.0, 4.0]));
        assert_eq!(range(0.0, 0.1, 0.3).len(), 4);
        assert_eq!(range(5.0, -2.0, 0.0), row(vec![5.0, 3.0, 1.0]));
        assert!(range(3.0, 1.0, 1.0).is_empty());
        assert_eq!(linspace(0.0, 1.0, 3), row(vec![0.0, 0.5, 1.0]));
    }

    #[test]
    fn concatenation() {
        let a = row(vec![1.0, 2.0]);
        assert_eq!(vcat(&[a.clone(), a.clone()]).unwrap().dim(), (2, 2));
        assert_eq!(hcat(&[a.clone(), a.clone()]).unwrap().dim(), (1, 4));
        assert!(vcat(&[a, scalar(1.0)]).is_err());
    }
}
