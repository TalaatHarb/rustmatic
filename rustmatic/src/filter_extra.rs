//! Additional real-valued, two-dimensional signal processing operations.
//!
//! These functions implement the real-matrix subset of GNU Octave's `filter`
//! and `detrend`. Complex inputs, filter initial/final state arguments, and
//! polynomial detrending above degree one are not supported by these APIs.

use crate::{Error, Matrix, Result};

/// Applies the digital filter defined by numerator `b` and denominator `a`
/// along Octave's default dimension of `x`.
///
/// Coefficients may be row or column vectors and are ordered in ascending
/// powers of `z^-1`. For each signal line, the output satisfies
/// `a[0] * y[n] + a[1] * y[n-1] + ... = b[0] * x[n] + b[1] * x[n-1] + ...`.
/// The leading denominator coefficient must be nonzero; coefficients are
/// normalized by it. Initial conditions are zero. The default dimension is
/// the first axis longer than one, or dimension 1 if neither axis is longer.
///
/// This API returns only the filtered signal; Octave's initial/final state
/// arguments are not implemented.
pub fn filter(b: &Matrix, a: &Matrix, x: &Matrix) -> Result<Matrix> {
    filter_dim(b, a, x, default_dim(x))
}

/// Applies `filter` along dimension `dim` (`1` down rows, `2` across columns).
///
/// Each line starts with zero filter state. `b` and `a` must be nonempty
/// vectors, and `a[0]` must be nonzero. Filter state input/output and
/// higher-dimensional arrays are not supported.
pub fn filter_dim(b: &Matrix, a: &Matrix, x: &Matrix, dim: usize) -> Result<Matrix> {
    if dim != 1 && dim != 2 {
        return Err(Error::new("filter: DIM must be 1 or 2"));
    }

    let b = coefficients(b, "B")?;
    let a = coefficients(a, "A")?;
    if a[0] == 0.0 {
        return Err(Error::new("filter: A(1) must be nonzero"));
    }

    let a0 = a[0];
    let b: Vec<f64> = b.into_iter().map(|value| value / a0).collect();
    let a: Vec<f64> = a.into_iter().map(|value| value / a0).collect();
    let (line_count, line_len) = if dim == 1 {
        (x.ncols(), x.nrows())
    } else {
        (x.nrows(), x.ncols())
    };
    let mut out = Matrix::zeros(x.dim());

    for line in 0..line_count {
        for n in 0..line_len {
            let mut value = 0.0;
            for (lag, &coefficient) in b.iter().enumerate().take(n + 1) {
                let (row, col) = if dim == 1 {
                    (n - lag, line)
                } else {
                    (line, n - lag)
                };
                value += coefficient * x[[row, col]];
            }
            for (lag, &coefficient) in a.iter().enumerate().skip(1).take(n) {
                let (row, col) = if dim == 1 {
                    (n - lag, line)
                } else {
                    (line, n - lag)
                };
                value -= coefficient * out[[row, col]];
            }

            let (row, col) = if dim == 1 { (n, line) } else { (line, n) };
            out[[row, col]] = value;
        }
    }

    Ok(out)
}

/// Removes the best-fit linear trend from `x`, using Octave's default degree.
///
/// A row vector is treated as one signal and its trend is fit across columns.
/// Otherwise, each column is detrended independently along rows. The input
/// shape is preserved.
pub fn detrend(x: &Matrix) -> Matrix {
    detrend_order(x, 1).expect("linear detrending is supported")
}

/// Removes a constant or linear polynomial trend from `x`.
///
/// `order` is `0` to subtract each signal's mean or `1` to remove its
/// least-squares linear trend. For a row vector, the single signal runs across
/// columns; for other matrices, each column is handled independently. The
/// input shape is preserved. Polynomial orders above one are intentionally
/// unsupported and return an error.
pub fn detrend_order(x: &Matrix, order: usize) -> Result<Matrix> {
    if order > 1 {
        return Err(Error::new(
            "detrend: polynomial order must be 0 (constant) or 1 (linear)",
        ));
    }

    let row_vector = x.nrows() == 1;
    let (line_count, line_len) = if row_vector {
        (1, x.ncols())
    } else {
        (x.ncols(), x.nrows())
    };
    let mut out = x.clone();

    for line in 0..line_count {
        if line_len == 0 {
            continue;
        }

        let value_at = |index: usize| {
            if row_vector {
                x[[0, index]]
            } else {
                x[[index, line]]
            }
        };
        let mean = (0..line_len).map(value_at).sum::<f64>() / line_len as f64;

        if order == 0 || line_len == 1 {
            for index in 0..line_len {
                let (row, col) = if row_vector {
                    (0, index)
                } else {
                    (index, line)
                };
                out[[row, col]] = value_at(index) - mean;
            }
            continue;
        }

        // Centering the sample coordinates makes the least-squares slope
        // calculation well-conditioned without changing the fitted line.
        let center = (line_len - 1) as f64 / 2.0;
        let denominator = (0..line_len)
            .map(|index| (index as f64 - center).powi(2))
            .sum::<f64>();
        let slope = (0..line_len)
            .map(|index| (index as f64 - center) * (value_at(index) - mean))
            .sum::<f64>()
            / denominator;

        for index in 0..line_len {
            let (row, col) = if row_vector {
                (0, index)
            } else {
                (index, line)
            };
            out[[row, col]] = value_at(index) - (mean + slope * (index as f64 - center));
        }
    }

    Ok(out)
}

fn coefficients(values: &Matrix, name: &str) -> Result<Vec<f64>> {
    if values.nrows() != 1 && values.ncols() != 1 {
        return Err(Error::new(format!(
            "filter: {name} must be a nonempty vector"
        )));
    }
    if values.is_empty() {
        return Err(Error::new(format!(
            "filter: {name} must be a nonempty vector"
        )));
    }
    Ok(values.iter().copied().collect())
}

fn default_dim(x: &Matrix) -> usize {
    if x.nrows() > 1 {
        1
    } else if x.ncols() > 1 {
        2
    } else {
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{array, col, row};

    #[test]
    fn filter_implements_normalized_iir_recurrence_and_default_axis() {
        let x = col(vec![1.0, 0.0, 0.0, 0.0]);
        let y = filter(&row(vec![1.0]), &row(vec![2.0, -1.0]), &x).unwrap();
        assert_eq!(y.dim(), x.dim());
        assert_eq!(y, col(vec![0.5, 0.25, 0.125, 0.0625]));

        let row_signal = row(vec![1.0, 2.0, 3.0]);
        assert_eq!(
            filter(&row(vec![1.0, 1.0]), &row(vec![1.0]), &row_signal).unwrap(),
            row(vec![1.0, 3.0, 5.0])
        );

        let matrix = array![[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]];
        assert_eq!(
            filter(&row(vec![1.0, 1.0]), &row(vec![1.0]), &matrix).unwrap(),
            array![[1.0, 10.0], [3.0, 30.0], [5.0, 50.0]]
        );
    }

    #[test]
    fn filter_dimension_shapes_empty_inputs_and_invalid_arguments() {
        let x = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
        assert_eq!(
            filter_dim(&row(vec![1.0, 1.0]), &row(vec![1.0]), &x, 2).unwrap(),
            array![[1.0, 3.0, 5.0], [4.0, 9.0, 11.0]]
        );
        assert_eq!(
            filter(&row(vec![1.0]), &row(vec![1.0]), &Matrix::zeros((0, 3)))
                .unwrap()
                .dim(),
            (0, 3)
        );
        assert!(filter_dim(&row(vec![1.0]), &row(vec![1.0]), &x, 0).is_err());
        assert!(filter(&row(vec![]), &row(vec![1.0]), &x).is_err());
        assert!(filter(&row(vec![1.0]), &row(vec![]), &x).is_err());
        assert!(filter(&row(vec![1.0]), &row(vec![0.0, 1.0]), &x).is_err());
        assert!(filter(&array![[1.0, 2.0], [3.0, 4.0]], &row(vec![1.0]), &x).is_err());
    }

    #[test]
    fn detrend_removes_constant_and_linear_trends_columnwise_and_for_rows() {
        let x = array![[3.0, 10.0], [5.0, 7.0], [7.0, 4.0], [9.0, 1.0]];
        let y = detrend(&x);
        assert_eq!(y.dim(), x.dim());
        assert!(y.iter().all(|value| value.abs() < 1e-12));

        let row_data = row(vec![4.0, 7.0, 10.0]);
        assert!(detrend(&row_data).iter().all(|value| value.abs() < 1e-12));

        let constant = array![[3.0, 8.0], [5.0, 4.0], [7.0, 6.0]];
        assert_eq!(
            detrend_order(&constant, 0).unwrap(),
            array![[-2.0, 2.0], [0.0, -2.0], [2.0, 0.0]]
        );
        assert_eq!(detrend_order(&col(vec![5.0]), 1).unwrap(), col(vec![0.0]));
        assert_eq!(
            detrend_order(&Matrix::zeros((0, 3)), 1).unwrap().dim(),
            (0, 3)
        );
        assert_eq!(
            detrend_order(&row(vec![1.0, 2.0]), 2)
                .unwrap_err()
                .to_string(),
            "detrend: polynomial order must be 0 (constant) or 1 (linear)"
        );
    }
}
