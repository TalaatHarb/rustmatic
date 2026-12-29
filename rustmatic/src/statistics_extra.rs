//! Additional real-matrix statistics and numerical integration.
//!
//! The routines in this module operate on real, two-dimensional [`Matrix`] values.
//! Their behavior follows GNU Octave's `cumtrapz`, `cov`, and `corr` conventions
//! where documented. Complex values, higher-dimensional arrays, and optional
//! NaN-row policies are outside this module's scope.

use crate::{Error, Matrix, Result, scalar};

/// NaN-row handling for covariance calculations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CovNanPolicy {
    /// Include NaNs in arithmetic, so affected covariance values become NaN.
    #[default]
    Include,
    /// Discard each observation containing a NaN in any variable.
    OmitRows,
    /// Discard observations containing NaNs separately for each variable pair.
    PartialRows,
}

/// Returns the cumulative trapezoidal integral using unit spacing along Octave's
/// default dimension (the first non-singleton dimension).
///
/// For a row vector this integrates across columns; otherwise it integrates down
/// rows. Each first sample along the integration dimension has integral zero.
pub fn cumtrapz(y: &Matrix) -> Matrix {
    cumtrapz_dim(y, default_dim(y)).expect("the default dimension is valid")
}

/// Returns the cumulative trapezoidal integral using unit spacing along `dim`.
///
/// `dim` is 1 (down rows, independently for each column) or 2 (across columns,
/// independently for each row). Other dimensions return an error. Empty inputs
/// preserve their shape, and singleton integration axes produce zeros.
pub fn cumtrapz_dim(y: &Matrix, dim: usize) -> Result<Matrix> {
    cumtrapz_with_spacing(y, dim, None)
}

/// Returns the cumulative trapezoidal integral of `y` using sample coordinates
/// `x` along Octave's default dimension.
///
/// `x` can be a scalar spacing, a vector of coordinates matching the
/// integration axis, or a matrix of coordinates with the same shape as `y`.
pub fn cumtrapz_xy(x: &Matrix, y: &Matrix) -> Result<Matrix> {
    cumtrapz_xy_dim(x, y, default_dim(y))
}

/// Returns the cumulative trapezoidal integral of `y` using sample coordinates
/// `x` along `dim`.
///
/// `dim` is 1 (down rows) or 2 (across columns). `x` must be a real row/column
/// vector whose length equals the selected extent of `y`, a scalar spacing,
/// or a matrix with the same shape as `y`. Explicit coordinates may be
/// increasing, decreasing, or non-monotonic.
pub fn cumtrapz_xy_dim(x: &Matrix, y: &Matrix, dim: usize) -> Result<Matrix> {
    cumtrapz_with_spacing(y, dim, Some(x))
}

fn default_dim(a: &Matrix) -> usize {
    if a.nrows() == 1 { 2 } else { 1 }
}

fn cumtrapz_with_spacing(y: &Matrix, dim: usize, x: Option<&Matrix>) -> Result<Matrix> {
    if dim != 1 && dim != 2 {
        return Err(Error::new("cumtrapz: DIM must be 1 or 2"));
    }
    let extent = if dim == 1 { y.nrows() } else { y.ncols() };
    if let Some(x) = x {
        let is_vector = x.nrows() == 1 || x.ncols() == 1;
        if x.len() != 1 && is_vector && x.len() != extent {
            return Err(Error::new(format!(
                "cumtrapz: length of X ({}) must match dimension {dim} of Y ({extent})",
                x.len()
            )));
        }
        if x.len() != 1 && !is_vector && x.dim() != y.dim() {
            return Err(Error::new("cumtrapz: X and Y must have the same shape"));
        }
    }

    let mut out = Matrix::zeros(y.dim());
    if dim == 1 {
        for j in 0..y.ncols() {
            for i in 1..y.nrows() {
                let dx = x.map_or(1.0, |coords| {
                    if coords.len() == 1 {
                        coords[[0, 0]]
                    } else if coords.nrows() == 1 || coords.ncols() == 1 {
                        vector_value(coords, i) - vector_value(coords, i - 1)
                    } else {
                        coords[[i, j]] - coords[[i - 1, j]]
                    }
                });
                out[[i, j]] = out[[i - 1, j]] + dx * (y[[i - 1, j]] + y[[i, j]]) / 2.0;
            }
        }
    } else {
        for i in 0..y.nrows() {
            for j in 1..y.ncols() {
                let dx = x.map_or(1.0, |coords| {
                    if coords.len() == 1 {
                        coords[[0, 0]]
                    } else if coords.nrows() == 1 || coords.ncols() == 1 {
                        vector_value(coords, j) - vector_value(coords, j - 1)
                    } else {
                        coords[[i, j]] - coords[[i, j - 1]]
                    }
                });
                out[[i, j]] = out[[i, j - 1]] + dx * (y[[i, j - 1]] + y[[i, j]]) / 2.0;
            }
        }
    }
    Ok(out)
}

fn vector_value(vector: &Matrix, index: usize) -> f64 {
    if vector.nrows() == 1 {
        vector[[0, index]]
    } else {
        vector[[index, 0]]
    }
}

/// Computes the covariance matrix for one real vector or 2-D matrix, using
/// Octave's default sample normalization (divide by `N - 1`, or by `N` when
/// there is only one observation).
///
/// A vector is treated as one variable and returns a 1x1 variance. For a matrix,
/// rows are observations and columns are variables. Empty input behavior follows
/// Octave's shape-sensitive conventions: a 0xN input returns an NxN NaN matrix,
/// an Mx0 input returns 0x0, and a 0x0 input returns scalar NaN. NaNs are
/// included and propagate through arithmetic by default. [`cov_with_nan_policy`]
/// additionally supports global and pairwise row omission.
pub fn cov(x: &Matrix) -> Result<Matrix> {
    cov_with_normalization(x, 0)
}

/// Computes the covariance matrix for one input with Octave's normalization.
///
/// `normalization` is 0 for sample normalization (`N - 1`) or 1 for population
/// normalization (`N`). For a single observation, either choice yields zeros.
pub fn cov_with_normalization(x: &Matrix, normalization: usize) -> Result<Matrix> {
    cov_with_nan_policy(x, normalization, CovNanPolicy::Include)
}

/// Computes covariance using the selected NaN-row policy.
pub fn cov_with_nan_policy(
    x: &Matrix,
    normalization: usize,
    nan_policy: CovNanPolicy,
) -> Result<Matrix> {
    check_normalization(normalization)?;
    let data = if is_row_vector(x) {
        x.t().to_owned()
    } else {
        x.clone()
    };
    covariance_columns_with_policy(&data, normalization, nan_policy)
}

/// Computes Octave's two-input covariance matrix for real arrays of equal size.
///
/// Both inputs are flattened in column-major order and treated as two variables;
/// the result is 2x2. This matches GNU Octave 9.1+ `cov(x, y)`, not
/// `corr(x, y)`'s column-paired convention.
pub fn cov_xy(x: &Matrix, y: &Matrix) -> Result<Matrix> {
    cov_xy_with_normalization(x, y, 0)
}

/// Computes `cov_xy` with sample (`0`) or population (`1`) normalization.
pub fn cov_xy_with_normalization(x: &Matrix, y: &Matrix, normalization: usize) -> Result<Matrix> {
    cov_xy_with_nan_policy(x, y, normalization, CovNanPolicy::Include)
}

/// Computes two-input covariance using the selected NaN-row policy.
pub fn cov_xy_with_nan_policy(
    x: &Matrix,
    y: &Matrix,
    normalization: usize,
    nan_policy: CovNanPolicy,
) -> Result<Matrix> {
    check_normalization(normalization)?;
    if x.len() != y.len() {
        return Err(Error::new(
            "cov: X and Y must have the same number of observations",
        ));
    }
    if x.is_empty() {
        return Ok(Matrix::from_elem((2, 2), f64::NAN));
    }
    let (mut xv, mut yv) = (column_major_values(x), column_major_values(y));
    if nan_policy != CovNanPolicy::Include {
        let valid: Vec<usize> = (0..xv.len())
            .filter(|&i| !xv[i].is_nan() && !yv[i].is_nan())
            .collect();
        xv = valid.iter().map(|&i| xv[i]).collect();
        yv = valid.iter().map(|&i| yv[i]).collect();
    }
    covariance_pair(&xv, &yv, normalization)
}

fn covariance_columns_with_policy(
    x: &Matrix,
    normalization: usize,
    nan_policy: CovNanPolicy,
) -> Result<Matrix> {
    if nan_policy == CovNanPolicy::Include {
        return covariance_columns(x, normalization);
    }
    let (observations, variables) = x.dim();
    let mut filtered = Vec::new();
    if nan_policy == CovNanPolicy::OmitRows {
        for i in 0..observations {
            if (0..variables).all(|j| !x[[i, j]].is_nan()) {
                for j in 0..variables {
                    filtered.push(x[[i, j]]);
                }
            }
        }
        let rows = if variables == 0 {
            0
        } else {
            filtered.len() / variables
        };
        let clean = Matrix::from_shape_vec((rows, variables), filtered)
            .map_err(|_| Error::new("cov: unable to allocate result"))?;
        return covariance_columns(&clean, normalization);
    }

    let mut out = Matrix::from_elem((variables, variables), f64::NAN);
    for i in 0..variables {
        for j in i..variables {
            let mut left = Vec::new();
            let mut right = Vec::new();
            for row in 0..observations {
                let (a, b) = (x[[row, i]], x[[row, j]]);
                if !a.is_nan() && !b.is_nan() {
                    left.push(a);
                    right.push(b);
                }
            }
            let value = covariance_pair(&left, &right, normalization)?[[0, 1]];
            out[[i, j]] = value;
            out[[j, i]] = value;
        }
    }
    Ok(out)
}

fn covariance_pair(x: &[f64], y: &[f64], normalization: usize) -> Result<Matrix> {
    let n = x.len();
    if n != y.len() {
        return Err(Error::new(
            "cov: X and Y must have the same number of observations",
        ));
    }
    if n == 0 {
        return Ok(Matrix::from_elem((2, 2), f64::NAN));
    }
    let denom = covariance_denominator(n, normalization);
    let mx = mean(x);
    let my = mean(y);
    let vx = x.iter().map(|v| (v - mx).powi(2)).sum::<f64>() / denom;
    let vy = y.iter().map(|v| (v - my).powi(2)).sum::<f64>() / denom;
    let cxy = x
        .iter()
        .zip(y)
        .map(|(a, b)| (a - mx) * (b - my))
        .sum::<f64>()
        / denom;
    Ok(Matrix::from_shape_vec((2, 2), vec![vx, cxy, cxy, vy]).unwrap())
}

fn covariance_columns(x: &Matrix, normalization: usize) -> Result<Matrix> {
    let (observations, variables) = x.dim();
    if x.is_empty() {
        if observations == 0 && variables == 0 {
            return Ok(scalar(f64::NAN));
        }
        if observations == 0 {
            return Ok(Matrix::from_elem((variables, variables), f64::NAN));
        }
        return Ok(Matrix::zeros((0, 0)));
    }
    let mut out = Matrix::zeros((variables, variables));
    let denom = covariance_denominator(observations, normalization);
    let means: Vec<f64> = (0..variables)
        .map(|j| x.column(j).iter().sum::<f64>() / observations as f64)
        .collect();
    for i in 0..variables {
        for j in i..variables {
            let value = (0..observations)
                .map(|k| (x[[k, i]] - means[i]) * (x[[k, j]] - means[j]))
                .sum::<f64>()
                / denom;
            out[[i, j]] = value;
            out[[j, i]] = value;
        }
    }
    Ok(out)
}

fn covariance_denominator(observations: usize, normalization: usize) -> f64 {
    if observations == 1 {
        1.0
    } else {
        (observations - 1 + normalization) as f64
    }
}

fn check_normalization(normalization: usize) -> Result<()> {
    if normalization > 1 {
        Err(Error::new(
            "cov: normalization must be 0 (sample) or 1 (population)",
        ))
    } else {
        Ok(())
    }
}

fn is_row_vector(x: &Matrix) -> bool {
    x.nrows() == 1
}

fn column_major_values(x: &Matrix) -> Vec<f64> {
    x.t().iter().copied().collect()
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

/// Computes Octave's correlation coefficient matrix for columns of `x`.
///
/// Each row is an observation and each column is a variable. Constant variables
/// yield NaN correlations. Row-vector and single-observation inputs return an
/// all-NaN matrix, as in Octave. NaNs are included and propagate; higher
/// dimensional and complex inputs are not represented by [`Matrix`].
pub fn corr(x: &Matrix) -> Result<Matrix> {
    corr_xy(x, x)
}

/// Computes correlations between the columns of `x` and `y`.
///
/// Inputs must have the same number of rows. The result has shape
/// `x.ncols() x y.ncols()`. A row-vector input on either side produces an
/// all-NaN result of that shape, matching Octave's special handling of row
/// vectors; scalar and single-observation columns likewise have NaN
/// correlations. Empty row/column dimensions are preserved where possible.
pub fn corr_xy(x: &Matrix, y: &Matrix) -> Result<Matrix> {
    if x.nrows() != y.nrows() {
        return Err(Error::new(
            "corr: X and Y must have the same number of rows",
        ));
    }
    let (observations, xvars, yvars) = (x.nrows(), x.ncols(), y.ncols());
    if is_row_vector(x) || is_row_vector(y) || observations <= 1 {
        return Ok(Matrix::from_elem((xvars, yvars), f64::NAN));
    }

    let mut out = Matrix::zeros((xvars, yvars));
    if observations == 0 {
        return Ok(Matrix::from_elem((xvars, yvars), f64::NAN));
    }
    let means_x: Vec<f64> = (0..xvars)
        .map(|j| x.column(j).iter().sum::<f64>() / observations as f64)
        .collect();
    let means_y: Vec<f64> = (0..yvars)
        .map(|j| y.column(j).iter().sum::<f64>() / observations as f64)
        .collect();
    for i in 0..xvars {
        let ssx = (0..observations)
            .map(|k| (x[[k, i]] - means_x[i]).powi(2))
            .sum::<f64>();
        for j in 0..yvars {
            let ssy = (0..observations)
                .map(|k| (y[[k, j]] - means_y[j]).powi(2))
                .sum::<f64>();
            let cross = (0..observations)
                .map(|k| (x[[k, i]] - means_x[i]) * (y[[k, j]] - means_y[j]))
                .sum::<f64>();
            out[[i, j]] = cross / (ssx.sqrt() * ssy.sqrt());
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{array, col, row};

    #[test]
    fn cumtrapz_unit_spacing_handles_axes_and_shapes() {
        let y = array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];
        assert_eq!(
            cumtrapz_dim(&y, 1).unwrap(),
            array![[0.0, 0.0], [2.0, 3.0], [6.0, 8.0]]
        );
        assert_eq!(
            cumtrapz_dim(&y, 2).unwrap(),
            array![[0.0, 1.5], [0.0, 3.5], [0.0, 5.5]]
        );
        assert_eq!(
            cumtrapz(&row(vec![1.0, 3.0, 5.0])),
            row(vec![0.0, 2.0, 6.0])
        );
        assert_eq!(cumtrapz(&scalar(7.0)), scalar(0.0));
        assert_eq!(
            cumtrapz_dim(&Matrix::zeros((0, 3)), 1).unwrap().dim(),
            (0, 3)
        );
        assert_eq!(
            cumtrapz_dim(&Matrix::zeros((2, 0)), 2).unwrap().dim(),
            (2, 0)
        );
        assert!(cumtrapz_dim(&y, 0).is_err());
        assert!(cumtrapz_dim(&y, 3).is_err());
    }

    #[test]
    fn cumtrapz_coordinates_are_signed_and_validated() {
        let y = col(vec![2.0, 4.0, 6.0]);
        let x = row(vec![0.0, 2.0, 1.0]);
        assert_eq!(cumtrapz_xy(&x, &y).unwrap(), col(vec![0.0, 6.0, 1.0]));
        assert!(cumtrapz_xy_dim(&row(vec![1.0, 2.0]), &y, 1).is_err());
        assert!(cumtrapz_xy_dim(&array![[1.0, 2.0], [3.0, 4.0]], &y, 1).is_err());
        assert_eq!(
            cumtrapz_xy(&scalar(2.0), &y).unwrap(),
            col(vec![0.0, 6.0, 16.0])
        );
        let y = array![[1.0, 2.0], [3.0, 4.0]];
        let x = array![[0.0, 0.0], [2.0, 3.0]];
        assert_eq!(cumtrapz_xy(&x, &y).unwrap(), array![[0.0, 0.0], [4.0, 9.0]]);
        assert!(cumtrapz_xy_dim(&row(vec![]), &y, 1).is_err());
    }

    #[test]
    fn covariance_obeys_vector_matrix_and_normalization_rules() {
        let v = col(vec![1.0, 2.0, 3.0]);
        assert_eq!(cov(&v).unwrap(), scalar(1.0));
        assert_eq!(cov(&row(vec![1.0, 2.0, 3.0])).unwrap(), scalar(1.0));
        assert_eq!(cov_with_normalization(&v, 1).unwrap(), scalar(2.0 / 3.0));

        let observations = array![[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]];
        assert_eq!(cov(&observations).unwrap(), array![[1.0, 2.0], [2.0, 4.0]]);
        assert_eq!(
            cov_with_normalization(&observations, 1).unwrap(),
            array![[2.0 / 3.0, 4.0 / 3.0], [4.0 / 3.0, 8.0 / 3.0]]
        );
        assert_eq!(cov(&scalar(9.0)).unwrap(), scalar(0.0));
        assert!(cov(&scalar(f64::NAN)).unwrap()[[0, 0]].is_nan());
        let singleton = cov_xy(&scalar(f64::NAN), &scalar(4.0)).unwrap();
        assert!(singleton[[0, 0]].is_nan() && singleton[[0, 1]].is_nan());
        assert_eq!(singleton[[1, 1]], 0.0);
        assert!(cov_with_normalization(&v, 2).is_err());
    }

    #[test]
    fn covariance_nan_rows_support_global_and_pairwise_omission() {
        let x = array![[1.0, 1.0], [2.0, f64::NAN], [3.0, 3.0], [f64::NAN, 4.0]];
        let omit = cov_with_nan_policy(&x, 0, CovNanPolicy::OmitRows).unwrap();
        assert_eq!(omit, array![[2.0, 2.0], [2.0, 2.0]]);
        let partial = cov_with_nan_policy(&x, 0, CovNanPolicy::PartialRows).unwrap();
        assert_eq!(partial[[0, 0]], 1.0);
        assert_eq!(partial[[0, 1]], 2.0);
        assert_eq!(partial[[1, 0]], 2.0);
        assert!((partial[[1, 1]] - 7.0 / 3.0).abs() < 1e-12);

        let two = cov_xy_with_nan_policy(
            &row(vec![1.0, 2.0, f64::NAN]),
            &row(vec![1.0, 3.0, 5.0]),
            0,
            CovNanPolicy::OmitRows,
        )
        .unwrap();
        assert_eq!(two, array![[0.5, 1.0], [1.0, 2.0]]);
    }

    #[test]
    fn covariance_two_input_flattens_column_major_and_checks_sizes() {
        let x = array![[1.0, 3.0], [2.0, 4.0]];
        let y = array![[4.0, 2.0], [3.0, 1.0]];
        assert_eq!(
            cov_xy(&x, &y).unwrap(),
            array![[5.0 / 3.0, -5.0 / 3.0], [-5.0 / 3.0, 5.0 / 3.0]]
        );
        assert_eq!(
            cov_xy_with_normalization(&col(vec![5.0]), &row(vec![7.0]), 0).unwrap(),
            Matrix::zeros((2, 2))
        );
        assert!(
            cov_xy(&Matrix::zeros((0, 2)), &Matrix::zeros((1, 0)))
                .unwrap()
                .iter()
                .all(|v| v.is_nan())
        );
        assert!(cov_xy(&row(vec![1.0]), &row(vec![1.0, 2.0])).is_err());
    }

    #[test]
    fn covariance_empty_shapes_match_documented_octave_conventions() {
        assert!(cov(&Matrix::zeros((0, 0))).unwrap()[[0, 0]].is_nan());
        assert_eq!(cov(&Matrix::zeros((3, 0))).unwrap().dim(), (0, 0));
        assert!(
            cov(&Matrix::zeros((0, 2)))
                .unwrap()
                .iter()
                .all(|v| v.is_nan())
        );
        assert!(cov(&row(vec![])).unwrap()[[0, 0]].is_nan());
    }

    #[test]
    fn correlation_is_columnwise_and_nan_for_undefined_cases() {
        let x = array![[1.0, 3.0], [2.0, 2.0], [3.0, 1.0]];
        let expected = array![[1.0, -1.0], [-1.0, 1.0]];
        assert!(
            (corr(&x).unwrap() - expected)
                .iter()
                .all(|v| v.abs() < 1e-12)
        );
        let expected = array![[1.0], [-1.0]];
        assert!(
            (corr_xy(&x, &col(vec![10.0, 20.0, 30.0])).unwrap() - expected)
                .iter()
                .all(|v| v.abs() < 1e-12)
        );
        assert!(
            corr(&row(vec![1.0, 2.0]))
                .unwrap()
                .iter()
                .all(|v| v.is_nan())
        );
        assert!(corr(&scalar(1.0)).unwrap()[[0, 0]].is_nan());
        assert!(corr_xy(&x, &Matrix::zeros((2, 1))).is_err());
        let constant = array![[1.0], [1.0], [1.0]];
        assert!(corr_xy(&x, &constant).unwrap().iter().all(|v| v.is_nan()));
        for scale in [1e-100, 1e100] {
            let scaled = col(vec![scale, 2.0 * scale, 3.0 * scale]);
            assert!((corr(&scaled).unwrap()[[0, 0]] - 1.0).abs() < 1e-12);
        }
    }
}
