//! Additional real-valued signal processing operations.
//!
//! The functions here cover the real-matrix subset of Octave's `sinc`,
//! `unwrap`, and symmetric window functions.  Optional string window modes and
//! complex inputs are intentionally not represented by these numeric APIs.

use crate::{Error, Matrix, Result};

/// Computes the normalized sinc function elementwise:
/// `sinc(x) = sin(pi * x) / (pi * x)`, with `sinc(0) = 1`.
///
/// The returned matrix has the same shape as `x`.  This is Octave's normalized
/// sinc (not the unnormalized `sin(x) / x`).
pub fn sinc(x: &Matrix) -> Matrix {
    x.mapv(|value| {
        if value == 0.0 {
            1.0
        } else {
            let scaled = std::f64::consts::PI * value;
            scaled.sin() / scaled
        }
    })
}

/// Unwraps radian phases along Octave's default dimension, with tolerance `pi`.
///
/// For a 2-D matrix, the default dimension is the first axis whose length is
/// greater than one (dimension 1 first), or dimension 1 if neither axis is
/// longer than one.  Non-finite values are preserved and ignored when
/// detecting jumps, matching Octave's behavior.
pub fn unwrap(x: &Matrix) -> Matrix {
    unwrap_with_options(x, None, None).expect("the default dimension is valid")
}

/// Unwraps radian phases along the default dimension using `tol`.
///
/// The magnitude of `tol` is used, as in Octave.  A jump is corrected only
/// when its magnitude is strictly greater than this threshold.
pub fn unwrap_with_tol(x: &Matrix, tol: f64) -> Matrix {
    unwrap_with_options(x, Some(tol), None).expect("the default dimension is valid")
}

/// Unwraps radian phases along dimension `dim` using the default tolerance `pi`.
///
/// Dimension 1 unwraps each column; dimension 2 unwraps each row.  Other
/// dimensions are unsupported for this 2-D matrix API and return an error.
pub fn unwrap_dim(x: &Matrix, dim: usize) -> Result<Matrix> {
    unwrap_with_options(x, None, Some(dim))
}

/// Unwraps radian phases with optional tolerance and dimension controls.
///
/// `tol = None` uses `pi`; otherwise its absolute value is used.  `dim = None`
/// selects the first axis with length greater than one, defaulting to axis 1.
/// Explicit dimensions must be 1 (down rows) or 2 (across columns).
///
/// At each finite sample after the first finite sample on a line, this applies
/// the cumulative correction
/// `2*pi*round(abs(d)/(2*pi))*sign(d)` when `d > tol` or `d < -tol`, where
/// `d` is the negative difference from the preceding finite sample.  This
/// removes phase jumps by multiples of `2*pi`; non-finite samples are retained
/// and skipped in the jump calculation.
pub fn unwrap_with_options(x: &Matrix, tol: Option<f64>, dim: Option<usize>) -> Result<Matrix> {
    let dim = dim.unwrap_or_else(|| default_dim(x));
    if dim != 1 && dim != 2 {
        return Err(Error::new("unwrap: DIM must be 1 or 2"));
    }

    let tol = tol.unwrap_or(std::f64::consts::PI).abs();
    let mut out = x.clone();
    let range = 2.0 * std::f64::consts::PI;

    let (line_count, line_len) = if dim == 1 {
        (x.ncols(), x.nrows())
    } else {
        (x.nrows(), x.ncols())
    };

    for line in 0..line_count {
        let mut previous: Option<f64> = None;
        let mut correction = 0.0;
        for i in 0..line_len {
            let (row, col) = if dim == 1 { (i, line) } else { (line, i) };
            let value = x[[row, col]];
            if !value.is_finite() {
                continue;
            }

            if let Some(previous_value) = previous {
                let delta = value - previous_value;
                let d = -delta;
                if d > tol {
                    correction += (d / range).round() * range;
                } else if d < -tol {
                    correction -= (d.abs() / range).round() * range;
                }
            }

            out[[row, col]] = value + correction;
            previous = Some(value);
        }
    }

    Ok(out)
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

/// Returns an `n`-sample symmetric Bartlett (triangular) window as an `n x 1`
/// column matrix.
///
/// For `n > 1`, the coefficient at zero-based index `k` is
/// `1 - abs((k - (n-1)/2) / ((n-1)/2))`.  A one-sample window is `[1]`;
/// the two-sample window is `[0, 0]`.  Length zero is invalid.
pub fn bartlett(n: usize) -> Result<Matrix> {
    window(n, "bartlett", |k, n| {
        let half = (n - 1) as f64 / 2.0;
        1.0 - ((k as f64 - half) / half).abs()
    })
}

/// Returns an `n`-sample symmetric Blackman window as an `n x 1` column.
///
/// For `n > 1`, coefficient `k` is
/// `0.42 - 0.5*cos(2*pi*k/(n-1)) + 0.08*cos(4*pi*k/(n-1))`.
/// The one-sample window is `[1]`; the two-sample window is `[0, 0]`.
/// Length zero is invalid.
pub fn blackman(n: usize) -> Result<Matrix> {
    window(n, "blackman", |k, n| {
        let phase = 2.0 * std::f64::consts::PI * k as f64 / (n - 1) as f64;
        0.42 - 0.5 * phase.cos() + 0.08 * (2.0 * phase).cos()
    })
}

/// Returns an `n`-sample symmetric Hamming window as an `n x 1` column.
///
/// For `n > 1`, coefficient `k` is
/// `0.54 - 0.46*cos(2*pi*k/(n-1))`.  The one-sample window is `[1]`;
/// the two-sample window is `[0.08, 0.08]`.  Length zero is invalid.
pub fn hamming(n: usize) -> Result<Matrix> {
    window(n, "hamming", |k, n| {
        let phase = 2.0 * std::f64::consts::PI * k as f64 / (n - 1) as f64;
        0.54 - 0.46 * phase.cos()
    })
}

/// Returns an `n`-sample symmetric Hann (Octave `hanning`) window as an `n x 1`
/// column.
///
/// For `n > 1`, coefficient `k` is
/// `0.5 - 0.5*cos(2*pi*k/(n-1))`.  The one-sample window is `[1]`; the
/// two-sample window is `[0, 0]`.  Length zero is invalid.
pub fn hanning(n: usize) -> Result<Matrix> {
    window(n, "hanning", |k, n| {
        let phase = 2.0 * std::f64::consts::PI * k as f64 / (n - 1) as f64;
        0.5 - 0.5 * phase.cos()
    })
}

fn window(n: usize, name: &str, coefficient: impl Fn(usize, usize) -> f64) -> Result<Matrix> {
    if n == 0 {
        return Err(Error::new(format!("{name}: M must be a positive integer")));
    }
    let mut values = Vec::new();
    values
        .try_reserve_exact(n)
        .map_err(|_| Error::new(format!("{name}: unable to allocate window")))?;
    if n == 1 {
        values.push(1.0);
    } else {
        values.extend((0..n).map(|k| coefficient(k, n)));
    }
    Ok(Matrix::from_shape_vec((n, 1), values).expect("window shape matches coefficient count"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{array, row};

    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "expected {expected}, got {actual}"
        );
    }

    #[test]
    fn sinc_is_normalized_elementwise_and_preserves_shape() {
        let x = array![[0.0, 0.5], [1.0, -0.5]];
        let y = sinc(&x);
        assert_eq!(y.dim(), x.dim());
        assert_eq!(y[[0, 0]], 1.0);
        assert_close(y[[0, 1]], 2.0 / std::f64::consts::PI, 1e-14);
        assert_close(y[[1, 0]], 0.0, 1e-15);
        assert_close(y[[1, 1]], 2.0 / std::f64::consts::PI, 1e-14);
        assert_eq!(sinc(&Matrix::zeros((0, 3))).dim(), (0, 3));
    }

    #[test]
    fn unwrap_uses_default_axis_and_preserves_shapes() {
        let col = crate::col(vec![0.0, 4.0, 8.0]);
        let unwrapped = unwrap(&col);
        assert_eq!(unwrapped.dim(), (3, 1));
        assert_close(unwrapped[[1, 0]], 4.0 - 2.0 * std::f64::consts::PI, 1e-14);
        assert_close(unwrapped[[2, 0]], 8.0 - 4.0 * std::f64::consts::PI, 1e-14);

        let row = row(vec![0.0, 4.0]);
        assert_close(
            unwrap(&row)[[0, 1]],
            4.0 - 2.0 * std::f64::consts::PI,
            1e-14,
        );
        assert_eq!(unwrap(&Matrix::zeros((0, 2))).dim(), (0, 2));
    }

    #[test]
    fn unwrap_dimension_and_tolerance_controls_are_applied() {
        let x = array![[0.0, 0.0], [0.0, 4.0]];
        let down = unwrap_with_options(&x, None, Some(1)).unwrap();
        let across = unwrap_with_options(&x, None, Some(2)).unwrap();
        assert_close(down[[1, 1]], 4.0 - 2.0 * std::f64::consts::PI, 1e-14);
        assert_eq!(down[[1, 0]], 0.0);
        assert_close(across[[0, 1]], 0.0, 1e-14);
        assert_close(across[[1, 1]], 4.0 - 2.0 * std::f64::consts::PI, 1e-14);

        let row = row(vec![0.0, 4.0]);
        assert_eq!(unwrap_with_tol(&row, 4.0), row);
        assert_close(
            unwrap_with_options(&row, Some(-3.9), Some(2)).unwrap()[[0, 1]],
            4.0 - 2.0 * std::f64::consts::PI,
            1e-14,
        );
        assert!(unwrap_dim(&row, 0).is_err());
        assert!(unwrap_dim(&row, 3).is_err());
    }

    #[test]
    fn unwrap_skips_nonfinite_samples_without_changing_them() {
        let x = row(vec![0.0, f64::NAN, 4.0, f64::INFINITY, 8.0]);
        let y = unwrap(&x);
        assert!(y[[0, 1]].is_nan());
        assert_eq!(y[[0, 3]], f64::INFINITY);
        assert_close(y[[0, 2]], 4.0 - 2.0 * std::f64::consts::PI, 1e-14);
        assert_close(y[[0, 4]], 8.0 - 4.0 * std::f64::consts::PI, 1e-14);
    }

    #[test]
    fn symmetric_windows_cover_short_lengths_shapes_and_coefficients() {
        for window_fn in [
            bartlett as fn(usize) -> Result<Matrix>,
            blackman,
            hamming,
            hanning,
        ] {
            assert!(window_fn(0).is_err());
            assert_eq!(window_fn(1).unwrap(), crate::array![[1.0]]);
            assert_eq!(window_fn(2).unwrap().dim(), (2, 1));
        }

        assert_eq!(bartlett(2).unwrap(), array![[0.0], [0.0]]);
        assert_eq!(hanning(2).unwrap(), array![[0.0], [0.0]]);
        assert_close(hamming(2).unwrap()[[0, 0]], 0.08, 1e-14);
        assert_close(hamming(2).unwrap()[[1, 0]], 0.08, 1e-14);

        let bartlett_five = bartlett(5).unwrap();
        let blackman_five = blackman(5).unwrap();
        let hamming_five = hamming(5).unwrap();
        let hanning_five = hanning(5).unwrap();
        assert_eq!(bartlett_five, array![[0.0], [0.5], [1.0], [0.5], [0.0]]);
        assert_close(blackman_five[[0, 0]], 0.0, 1e-14);
        assert_close(blackman_five[[2, 0]], 1.0, 1e-14);
        assert_close(hamming_five[[0, 0]], 0.08, 1e-14);
        assert_close(hamming_five[[2, 0]], 1.0, 1e-14);
        assert_close(hanning_five[[0, 0]], 0.0, 1e-14);
        assert_close(hanning_five[[2, 0]], 1.0, 1e-14);

        for result in [bartlett_five, blackman_five, hamming_five, hanning_five] {
            assert_eq!(result.ncols(), 1);
            for i in 0..result.nrows() {
                assert_close(result[[i, 0]], result[[result.nrows() - 1 - i, 0]], 1e-14);
            }
        }
    }
}
