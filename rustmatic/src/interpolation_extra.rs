//! Real linear interpolation and polynomial least-squares fitting.
//!
//! The interpolation API implements the linear subset of Octave's `interp1`.
//! Polynomial fitting uses a centered and scaled Vandermonde matrix and the
//! core QR decomposition; `polyfit` converts its coefficients back to powers
//! of the original abscissa.

use crate::complex::CMatrix;
use crate::{Error, Matrix, Result, row};

fn vector_values(a: &Matrix, name: &str) -> Result<Vec<f64>> {
    if a.is_empty() || (a.nrows() != 1 && a.ncols() != 1) {
        return Err(Error::new(format!("{name} must be a non-empty vector")));
    }
    Ok(a.iter().copied().collect())
}

fn validate_finite(values: &[f64], name: &str) -> Result<()> {
    if values.iter().any(|value| !value.is_finite()) {
        return Err(Error::new(format!(
            "{name} must contain only finite values"
        )));
    }
    Ok(())
}

/// Performs linear `interp1` with Octave's default out-of-domain result (`NaN`).
///
/// `x` must contain at least two finite sample locations.  `y` may be a vector
/// of the same length or a matrix with one sample per row and one data series
/// per column.  Sample locations are sorted with their corresponding values.
/// Duplicate sample locations are rejected.
///
/// For vector `y`, the output has the same row/column shape as `xi`; for
/// multiple columns, `xi` must be a vector and the result is
/// `numel(xi) × size(y, 2)`.  Out-of-domain queries produce `NaN`.
///
/// All inputs, including query locations, must be finite.
pub fn interp1(x: &Matrix, y: &Matrix, xi: &Matrix) -> Result<Matrix> {
    interp1_impl(x, y, xi, false)
}

/// Linear `interp1` that extrapolates outside the sample range using the
/// nearest endpoint segment.
///
/// Input validation, sorting, duplicate handling, and output shapes are the
/// same as [`interp1`].  This corresponds to Octave's `"extrap"` option.
pub fn interp1_extrapolate(x: &Matrix, y: &Matrix, xi: &Matrix) -> Result<Matrix> {
    interp1_impl(x, y, xi, true)
}

fn interp1_impl(x: &Matrix, y: &Matrix, xi: &Matrix, extrapolate: bool) -> Result<Matrix> {
    let xs = vector_values(x, "interp1: X")?;
    if xs.len() < 2 {
        return Err(Error::new(
            "interp1: at least two sample points are required",
        ));
    }
    let ys_is_vector = y.nrows() == 1 || y.ncols() == 1;
    if y.is_empty() {
        return Err(Error::new("interp1: Y must not be empty"));
    }
    let ncols = if ys_is_vector {
        if y.len() != xs.len() {
            return Err(Error::new(
                "interp1: X and Y must have the same number of points",
            ));
        }
        1
    } else {
        if y.nrows() != xs.len() || y.ncols() == 0 {
            return Err(Error::new(
                "interp1: rows of Y must match the number of points in X",
            ));
        }
        y.ncols()
    };
    if !ys_is_vector && !xi.is_empty() && xi.nrows() != 1 && xi.ncols() != 1 {
        return Err(Error::new(
            "interp1: query locations must be a vector when Y has multiple columns",
        ));
    }
    let queries: Vec<f64> = xi.iter().copied().collect();
    validate_finite(&xs, "interp1: X")?;
    if y.iter().any(|value| !value.is_finite()) {
        return Err(Error::new("interp1: Y must contain only finite values"));
    }
    validate_finite(&queries, "interp1: XI")?;

    let mut order: Vec<usize> = (0..xs.len()).collect();
    order.sort_by(|&a, &b| xs[a].partial_cmp(&xs[b]).unwrap().then_with(|| a.cmp(&b)));

    let mut knots = Vec::with_capacity(xs.len());
    let mut values = Vec::with_capacity(xs.len() * ncols);
    let mut i = 0;
    while i < order.len() {
        let start = i;
        i += 1;
        while i < order.len() && xs[order[i]] == xs[order[start]] {
            i += 1;
        }
        if i - start > 1 {
            return Err(Error::new(
                "interp1: duplicate sample points are not supported",
            ));
        }
        let chosen = order[start];
        knots.push(xs[chosen]);
        for column in 0..ncols {
            let value = if ys_is_vector {
                if y.nrows() == 1 {
                    y[[0, chosen]]
                } else {
                    y[[chosen, 0]]
                }
            } else {
                y[[chosen, column]]
            };
            values.push(value);
        }
    }
    if knots.len() < 2 {
        return Err(Error::new(
            "interp1: at least two distinct sample points are required",
        ));
    }

    let out_rows = if ys_is_vector {
        xi.nrows()
    } else {
        queries.len()
    };
    let out_cols = if ys_is_vector { xi.ncols() } else { ncols };
    let mut output = Matrix::zeros((out_rows, out_cols));
    for (qi, &query) in queries.iter().enumerate() {
        let out_of_domain = query < knots[0] || query > knots[knots.len() - 1];
        for column in 0..ncols {
            let default_out_of_domain = out_of_domain && !extrapolate;
            let value = if default_out_of_domain {
                f64::NAN
            } else {
                let upper = knots.partition_point(|&knot| knot <= query);
                let segment = if upper == 0 {
                    0
                } else if upper == knots.len() {
                    knots.len() - 2
                } else {
                    upper - 1
                };
                let x0 = knots[segment];
                let x1 = knots[segment + 1];
                let y0 = values[segment * ncols + column];
                let y1 = values[(segment + 1) * ncols + column];
                if query == x0 {
                    y0
                } else if query == x1 {
                    y1
                } else {
                    let t = interpolation_fraction(query, x0, x1);
                    if (0.0..=1.0).contains(&t) {
                        y0.mul_add(1.0 - t, y1 * t)
                    } else {
                        (y1 - y0).mul_add(t, y0)
                    }
                }
            };
            if !default_out_of_domain && !value.is_finite() {
                return Err(Error::new("interp1: non-finite interpolation result"));
            }
            if ys_is_vector {
                output[[qi / out_cols, qi % out_cols]] = value;
            } else {
                output[[qi, column]] = value;
            }
        }
    }
    Ok(output)
}

fn interpolation_fraction(query: f64, x0: f64, x1: f64) -> f64 {
    let width = x1 - x0;
    let offset = query - x0;
    if width.is_finite() && offset.is_finite() {
        offset / width
    } else {
        let scale = query.abs().max(x0.abs()).max(x1.abs());
        (query / scale - x0 / scale) / (x1 / scale - x0 / scale)
    }
}

fn fit_scaled(x: &[f64], y: &[f64], degree: usize) -> Result<(Matrix, f64, f64)> {
    if degree >= x.len() {
        return Err(Error::new(
            "polyfit: polynomial degree must be less than the number of points",
        ));
    }
    let xscale = x.iter().map(|value| value.abs()).fold(0.0_f64, f64::max);
    let mean_scaled = if xscale == 0.0 {
        0.0
    } else {
        x.iter().map(|value| value / xscale).sum::<f64>() / x.len() as f64
    };
    let mean = mean_scaled * xscale;
    if !mean.is_finite() {
        return Err(Error::new("polyfit: non-finite centered sample location"));
    }

    let (mu, z): (f64, Vec<f64>) = if x.len() == 1 {
        (1.0, vec![0.0])
    } else {
        let centered: Vec<f64> = if xscale == 0.0 {
            vec![0.0; x.len()]
        } else {
            x.iter().map(|value| value / xscale - mean_scaled).collect()
        };
        let largest = centered
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max);
        if largest == 0.0 {
            if degree != 0 {
                return Err(Error::new(
                    "polyfit: sample locations do not determine the degree",
                ));
            }
            (1.0, vec![0.0; x.len()])
        } else {
            let normalized_ss = centered
                .iter()
                .map(|value| (value / largest).powi(2))
                .sum::<f64>();
            let scale_factor = (normalized_ss / (x.len() - 1) as f64).sqrt();
            let mu = (largest * scale_factor) * xscale;
            if !mu.is_finite() || mu == 0.0 {
                return Err(Error::new("polyfit: sample-location scale is not finite"));
            }
            (
                mu,
                centered
                    .iter()
                    .map(|value| value / largest / scale_factor)
                    .collect(),
            )
        }
    };

    let ncoeff = degree + 1;
    let mut vandermonde = Matrix::zeros((x.len(), ncoeff));
    for i in 0..x.len() {
        let mut power = 1.0;
        for j in (0..ncoeff).rev() {
            vandermonde[[i, j]] = power;
            power *= z[i];
        }
    }
    if vandermonde.iter().any(|value| !value.is_finite()) {
        return Err(Error::new("polyfit: non-finite Vandermonde matrix"));
    }

    let (q, r) = crate::decomp::qr(&CMatrix::from_real(vandermonde), true);
    let r = r.re;
    let q = q.re;
    let rscale = r.iter().map(|value| value.abs()).fold(0.0_f64, f64::max);
    let tolerance = x.len().max(ncoeff) as f64 * f64::EPSILON * rscale;
    let mut rhs = vec![0.0; ncoeff];
    for j in 0..ncoeff {
        rhs[j] = (0..x.len()).map(|i| q[[i, j]] * y[i]).sum();
    }
    let mut coefficients = vec![0.0; ncoeff];
    for i in (0..ncoeff).rev() {
        let diagonal = r[[i, i]];
        if !diagonal.is_finite() || diagonal.abs() <= tolerance {
            return Err(Error::new("polyfit: sample data are rank deficient"));
        }
        let tail = ((i + 1)..ncoeff)
            .map(|j| r[[i, j]] * coefficients[j])
            .sum::<f64>();
        coefficients[i] = (rhs[i] - tail) / diagonal;
    }
    if coefficients.iter().any(|value| !value.is_finite()) {
        return Err(Error::new("polyfit: non-finite fitted coefficients"));
    }
    Ok((row(coefficients), mean, mu))
}

/// Fits a degree-`degree` real polynomial to vector samples by least squares.
///
/// Returns coefficients in descending powers of the original `x`, as a row
/// vector, so they can be passed directly to `polyval`.  The computation
/// centers and scales the design matrix before a QR least-squares solve.
/// Inputs must be nonempty finite vectors of equal length, and the degree
/// must be less than the number of points.  Rank-deficient abscissae (for
/// example, too few distinct locations for the requested degree) are rejected.
/// Only a single `y` series is supported.
///
/// Converting the centered/scaled result back to powers of the original `x`
/// can be ill-conditioned for extreme abscissae or high degrees; a
/// non-finite result is reported as an error.
pub fn polyfit(x: &Matrix, y: &Matrix, degree: usize) -> Result<Matrix> {
    let xs = vector_values(x, "polyfit: X")?;
    let ys = vector_values(y, "polyfit: Y")?;
    if xs.len() != ys.len() {
        return Err(Error::new(
            "polyfit: X and Y must have the same number of points",
        ));
    }
    validate_finite(&xs, "polyfit: X")?;
    validate_finite(&ys, "polyfit: Y")?;
    let (scaled, mean, scale) = fit_scaled(&xs, &ys, degree)?;
    let coefficients = crate::polynomial_extra::polyaffine(&scaled, &row(vec![mean, scale]))?;
    if coefficients.iter().any(|value| !value.is_finite()) {
        return Err(Error::new(
            "polyfit: non-finite coefficients in original coordinates",
        ));
    }
    Ok(coefficients)
}

/// Fits a polynomial in the centered, scaled coordinate
/// `z = (x - mu[0]) / mu[1]`.
///
/// Returns `(p, mu)`, where `p` is a descending-power row coefficient vector
/// and `mu` is `[mean(x), sample_std(x)]`.  For a single sample or constant
/// abscissae with degree zero, the scale is one.  This form avoids the
/// potentially ill-conditioned conversion back to powers of the original
/// coordinate.  Validation and degree limits match [`polyfit`].
pub fn polyfit_scaled(x: &Matrix, y: &Matrix, degree: usize) -> Result<(Matrix, Matrix)> {
    let xs = vector_values(x, "polyfit: X")?;
    let ys = vector_values(y, "polyfit: Y")?;
    if xs.len() != ys.len() {
        return Err(Error::new(
            "polyfit: X and Y must have the same number of points",
        ));
    }
    validate_finite(&xs, "polyfit: X")?;
    validate_finite(&ys, "polyfit: Y")?;
    let (coefficients, mean, scale) = fit_scaled(&xs, &ys, degree)?;
    Ok((coefficients, row(vec![mean, scale])))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{array, col, polynomial};

    #[test]
    fn interp1_linear_shape_sorting_and_default_extrapolation() {
        let x = row(vec![2.0, 0.0, 1.0]);
        let y = col(vec![20.0, 0.0, 10.0]);
        let xi = row(vec![-1.0, 0.0, 0.5, 2.0, 3.0]);
        let actual = interp1(&x, &y, &xi).unwrap();
        assert_eq!(actual.dim(), xi.dim());
        assert!(actual[[0, 0]].is_nan());
        assert_eq!(actual[[0, 1]], 0.0);
        assert_eq!(actual[[0, 2]], 5.0);
        assert_eq!(actual[[0, 3]], 20.0);
        assert!(actual[[0, 4]].is_nan());

        let column_queries = col(vec![0.5, 1.5]);
        assert_eq!(
            interp1(
                &row(vec![0.0, 1.0, 2.0]),
                &row(vec![0.0, 2.0, 4.0]),
                &column_queries
            )
            .unwrap(),
            col(vec![1.0, 3.0])
        );

        let matrix_queries = array![[0.0, 0.5], [1.0, 1.5]];
        let shaped = interp1(
            &row(vec![0.0, 1.0, 2.0]),
            &row(vec![0.0, 2.0, 4.0]),
            &matrix_queries,
        )
        .unwrap();
        assert_eq!(shaped.dim(), matrix_queries.dim());
        assert_eq!(shaped, array![[0.0, 1.0], [2.0, 3.0]]);
    }

    #[test]
    fn interp1_matrix_columns_and_extrapolation() {
        let x = col(vec![0.0, 1.0, 2.0]);
        let y = array![[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]];
        let xi = col(vec![-1.0, 0.5, 3.0]);
        let actual = interp1(&x, &y, &xi).unwrap();
        assert!(actual[[0, 0]].is_nan() && actual[[0, 1]].is_nan());
        assert_eq!(actual[[1, 0]], 1.0);
        assert_eq!(actual[[1, 1]], 2.0);
        assert!(actual[[2, 0]].is_nan() && actual[[2, 1]].is_nan());
        assert_eq!(
            interp1_extrapolate(&x, &y, &xi).unwrap(),
            array![[-2.0, -1.0], [1.0, 2.0], [6.0, 7.0]]
        );
    }

    #[test]
    fn interp1_rejects_duplicate_samples() {
        let xi = row(vec![0.5, 1.0, 1.5]);
        assert!(
            interp1(
                &row(vec![0.0, 1.0, 1.0, 2.0]),
                &row(vec![0.0, 1.0, 4.0, 8.0]),
                &xi,
            )
            .is_err()
        );
    }

    #[test]
    fn interp1_rejects_invalid_shapes_nonfinite_and_excess_duplicates() {
        assert!(interp1(&row(vec![1.0]), &row(vec![1.0]), &row(vec![1.0])).is_err());
        assert!(interp1(&row(vec![0.0, 1.0]), &row(vec![1.0]), &row(vec![0.5])).is_err());
        assert!(
            interp1(
                &row(vec![0.0, 1.0]),
                &array![[1.0, 2.0], [3.0, 4.0]],
                &array![[0.0, 1.0], [0.5, 0.75]],
            )
            .is_err()
        );
        assert!(
            interp1(
                &row(vec![0.0, 1.0, 1.0, 1.0, 2.0]),
                &row(vec![0.0, 1.0, 2.0, 3.0, 4.0]),
                &row(vec![1.0]),
            )
            .is_err()
        );
        assert!(
            interp1(
                &row(vec![0.0, f64::INFINITY]),
                &row(vec![0.0, 1.0]),
                &row(vec![0.5]),
            )
            .is_err()
        );
        assert!(
            interp1(
                &row(vec![0.0, 1.0]),
                &row(vec![0.0, 1.0]),
                &row(vec![f64::NAN]),
            )
            .is_err()
        );
    }

    #[test]
    fn polyfit_fits_polynomials_and_scaled_form_evaluates() {
        let x = row(vec![-2.0, -1.0, 0.0, 1.0, 2.0]);
        let y = row(vec![7.0, 2.0, 1.0, 4.0, 11.0]);
        let p = polyfit(&x, &y, 2).unwrap();
        assert!(
            p.iter()
                .zip([2.0, 1.0, 1.0])
                .all(|(a, b)| (a - b).abs() < 1e-10)
        );
        let fitted = polynomial::polyval(&p, &x).unwrap();
        assert!(
            fitted
                .iter()
                .zip(y.iter())
                .all(|(a, b)| (a - b).abs() < 1e-10)
        );

        let (scaled, mu) = polyfit_scaled(&x, &y, 2).unwrap();
        let z = x.mapv(|value| (value - mu[[0, 0]]) / mu[[0, 1]]);
        let fitted = polynomial::polyval(&scaled, &z).unwrap();
        assert!(
            fitted
                .iter()
                .zip(y.iter())
                .all(|(a, b)| (a - b).abs() < 1e-10)
        );
    }

    #[test]
    fn polyfit_supports_least_squares_and_rejects_underdetermined_data() {
        let x = row(vec![0.0, 1.0, 2.0, 3.0]);
        let y = row(vec![1.0, 2.0, 2.0, 4.0]);
        let p = polyfit(&x, &y, 1).unwrap();
        let fitted = polynomial::polyval(&p, &x).unwrap();
        assert!(
            fitted
                .iter()
                .zip(y.iter())
                .map(|(a, b)| (a - b).abs())
                .sum::<f64>()
                < 2.0
        );
        assert!(polyfit(&x, &y, 4).is_err());
        assert!(polyfit(&x, &y, 0).is_ok());
        assert!(polyfit(&row(vec![1.0, 1.0, 1.0]), &y, 1).is_err());
        assert!(polyfit(&row(vec![1.0, 1.0, 1.0]), &row(vec![2.0, 3.0, 4.0]), 0).is_ok());
        assert!(polyfit(&row(vec![0.0, f64::NAN]), &row(vec![0.0, 1.0]), 1).is_err());
        assert!(polyfit(&row(vec![0.0, 1.0]), &array![[0.0, 1.0], [1.0, 2.0]], 1).is_err());
    }
}
