//! Real-valued sample quantiles and percentiles for two-dimensional matrices.
//!
//! [`quantile`] and [`prctile`] use GNU Octave's default sample quantile
//! interpolation (method 5): for sorted non-NaN observations
//! `x[1] <= ... <= x[n]`, the knots are at probabilities
//! `(k - 0.5) / n`, and values between knots are linearly interpolated. NaNs
//! in the samples are omitted. An empty slice or a slice containing only NaNs
//! yields NaN for every requested probability.
//!
//! The implementation is deliberately limited to real 2-D matrices, one
//! reduction dimension (1 or 2), and a scalar/row/column vector of finite
//! probabilities. An empty probability argument selects the default five
//! probabilities; a scalar integer `n > 1` to [`quantile`] selects `n`
//! evenly-spaced probabilities `k/(n+1)`. When the result is itself a
//! nonscalar vector, its orientation follows the input probability vector.
//! Empty scalar/vector data with the default dimension returns a NaN array
//! shaped like the probability vector.
//!
//! Alternative interpolation methods, `"all"`/`vecdim`, higher-dimensional
//! or complex inputs, and NaN policy options are not exposed.

use crate::{Error, Matrix, Result};

const DEFAULT_PROBABILITIES: [f64; 5] = [0.0, 0.25, 0.5, 0.75, 1.0];

/// Computes the default quartiles and endpoints along Octave's default
/// dimension, using method-5 interpolation.
///
/// The returned axis corresponding to the reduction has length five, for
/// probabilities `[0, 0.25, 0.5, 0.75, 1]`. NaNs are omitted independently
/// from each slice. The module documentation describes the supported 2-D
/// subset and empty-slice behavior.
pub fn quantile_default(x: &Matrix) -> Matrix {
    quantile_default_values(x, &default_probability_set())
        .expect("default probabilities and result fit memory")
}

/// Computes sample quantiles at `probabilities` along Octave's default
/// dimension, using method-5 interpolation.
///
/// Each probability must be finite and in `[0, 1]`. An empty matrix selects
/// the default probabilities `[0, 0.25, 0.5, 0.75, 1]`; otherwise,
/// `probabilities` must be a scalar, row vector, or column vector. A scalar
/// integer `n > 1` instead requests the `n` evenly-spaced probabilities
/// `k/(n+1)`, for `k = 1..=n`. NaNs in `x` are ignored; an empty/all-NaN
/// slice returns NaN. If the result is a nonscalar vector, its orientation
/// follows the probability vector.
///
/// # Errors
///
/// Returns an error if `probabilities` is not a scalar/vector, contains
/// non-finite values or out-of-range probabilities, or requests an
/// unrepresentable/unallocatable count.
pub fn quantile(x: &Matrix, probabilities: &Matrix) -> Result<Matrix> {
    let values = parse_probabilities(probabilities, 1.0, "quantile", &DEFAULT_PROBABILITIES, true)?;
    quantile_default_values(x, &values)
}

/// Computes sample quantiles at `probabilities` along one-based dimension
/// `dim`, using method-5 interpolation.
///
/// For `dim == 1`, each column is reduced independently; for `dim == 2`, each
/// row is reduced independently. The reduction axis is replaced by the number
/// of probabilities. If the result is a nonscalar vector, its orientation
/// follows the probability vector. NaNs in each sample are omitted;
/// empty/all-NaN samples yield NaN. Empty `probabilities` selects the default
/// probabilities, and scalar integer `n > 1` selects `n` evenly-spaced
/// probabilities `k/(n+1)`.
///
/// Only dimensions 1 and 2 are represented by this 2-D API. `probabilities`
/// must be empty, a scalar, or a row/column vector of finite values in `[0, 1]`
/// (or a scalar integer count greater than one).
///
/// # Errors
///
/// Returns an error for a dimension other than 1 or 2, or invalid probability
/// input.
pub fn quantile_dim(x: &Matrix, probabilities: &Matrix, dim: usize) -> Result<Matrix> {
    if dim != 1 && dim != 2 {
        return Err(Error::new("quantile: DIM must be 1 or 2"));
    }
    let values = parse_probabilities(probabilities, 1.0, "quantile", &DEFAULT_PROBABILITIES, true)?;
    quantile_values(x, &values, dim)
}

/// Computes default percentiles and endpoints along Octave's default
/// dimension, using method-5 interpolation.
///
/// The returned axis corresponding to the reduction has length five, for
/// percentiles `[0, 25, 50, 75, 100]`. NaNs are omitted independently from
/// each slice.
pub fn prctile_default(x: &Matrix) -> Matrix {
    quantile_default_values(x, &default_probability_set())
        .expect("default probabilities and result fit memory")
}

/// Computes percentiles at `percentages` along Octave's default dimension,
/// using method-5 interpolation.
///
/// Each percentage must be finite and in `[0, 100]`. An empty matrix selects
/// `[0, 25, 50, 75, 100]`; otherwise, `percentages` must be a scalar, row
/// vector, or column vector. NaNs in `x` are ignored; an empty/all-NaN slice
/// returns NaN. If the result is a nonscalar vector, its orientation follows
/// the percentage vector.
///
/// # Errors
///
/// Returns an error if `percentages` is not a scalar/vector, contains a
/// non-finite value or a value outside `[0, 100]`.
pub fn prctile(x: &Matrix, percentages: &Matrix) -> Result<Matrix> {
    let values = parse_probabilities(
        percentages,
        100.0,
        "prctile",
        &[0.0, 25.0, 50.0, 75.0, 100.0],
        false,
    )?;
    quantile_default_values(x, &values.map_percentages())
}

/// Computes percentiles at `percentages` along one-based dimension `dim`,
/// using method-5 interpolation.
///
/// For `dim == 1`, each column is reduced independently; for `dim == 2`, each
/// row is reduced independently. The reduction axis is replaced by the number
/// of percentages. If the result is a nonscalar vector, its orientation
/// follows the percentage vector. NaNs are omitted; empty/all-NaN samples
/// yield NaN. Only dimensions 1 and 2 are supported. Empty `percentages`
/// selects `[0, 25, 50, 75, 100]`; otherwise it must be a scalar or
/// row/column vector of finite values in `[0, 100]`.
///
/// # Errors
///
/// Returns an error for a dimension other than 1 or 2, or invalid percentage
/// input.
pub fn prctile_dim(x: &Matrix, percentages: &Matrix, dim: usize) -> Result<Matrix> {
    if dim != 1 && dim != 2 {
        return Err(Error::new("prctile: DIM must be 1 or 2"));
    }
    let values = parse_probabilities(
        percentages,
        100.0,
        "prctile",
        &[0.0, 25.0, 50.0, 75.0, 100.0],
        false,
    )?;
    quantile_values(x, &values.map_percentages(), dim)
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum Orientation {
    Row,
    Column,
}

struct ProbabilitySet {
    values: Vec<f64>,
    orientation: Orientation,
    scalar: bool,
}

impl ProbabilitySet {
    fn map_percentages(mut self) -> Self {
        for value in &mut self.values {
            *value /= 100.0;
        }
        self
    }
}

fn default_probability_set() -> ProbabilitySet {
    ProbabilitySet {
        values: DEFAULT_PROBABILITIES.to_vec(),
        orientation: Orientation::Row,
        scalar: false,
    }
}

fn parse_probabilities(
    input: &Matrix,
    maximum: f64,
    name: &str,
    defaults: &[f64],
    allow_count: bool,
) -> Result<ProbabilitySet> {
    if input.is_empty() {
        return Ok(ProbabilitySet {
            values: defaults.to_vec(),
            orientation: Orientation::Row,
            scalar: false,
        });
    }
    if input.nrows() != 1 && input.ncols() != 1 {
        return Err(Error::new(format!(
            "{name}: probabilities must be a scalar or vector"
        )));
    }
    let orientation = if input.nrows() == 1 {
        Orientation::Row
    } else {
        Orientation::Column
    };
    let scalar = input.len() == 1;
    if scalar && allow_count {
        let count_value = input[[0, 0]];
        if count_value.is_finite() && count_value > 1.0 && count_value.fract() == 0.0 {
            if count_value >= usize::MAX as f64 {
                return Err(Error::new(format!(
                    "{name}: quantile count is too large to represent"
                )));
            }
            let count = count_value as usize;
            let mut values = Vec::new();
            values.try_reserve_exact(count).map_err(|_| {
                Error::new(format!("{name}: unable to allocate quantile probabilities"))
            })?;
            let denominator = count as f64 + 1.0;
            for k in 1..=count {
                values.push(k as f64 / denominator);
            }
            return Ok(ProbabilitySet {
                values,
                orientation: Orientation::Row,
                scalar: false,
            });
        }
    }
    let mut values = Vec::new();
    values
        .try_reserve_exact(input.len())
        .map_err(|_| Error::new(format!("{name}: unable to allocate probabilities")))?;
    if input.nrows() == 1 {
        values.extend(input.row(0).iter().copied());
    } else {
        values.extend(input.column(0).iter().copied());
    }
    if values
        .iter()
        .any(|value| !value.is_finite() || *value < 0.0 || *value > maximum)
    {
        return Err(Error::new(format!(
            "{name}: probabilities must be finite values in [0, {maximum}]"
        )));
    }
    Ok(ProbabilitySet {
        values,
        orientation,
        scalar,
    })
}

fn quantile_default_values(x: &Matrix, probabilities: &ProbabilitySet) -> Result<Matrix> {
    if x.is_empty() && x.nrows() <= 1 && x.ncols() <= 1 {
        let shape = oriented_vector_shape(probabilities.values.len(), probabilities.orientation);
        return filled_matrix(shape, f64::NAN, "quantile");
    }
    quantile_values(x, probabilities, default_dim(x))
}

fn quantile_values(x: &Matrix, probabilities: &ProbabilitySet, dim: usize) -> Result<Matrix> {
    if dim != 1 && dim != 2 {
        return Err(Error::new("quantile: DIM must be 1 or 2"));
    }
    let count = probabilities.values.len();
    let mut shape = x.dim();
    if dim == 1 {
        shape.0 = count;
    } else {
        shape.1 = count;
    }
    let mut reoriented = false;
    if !x.is_empty() && !probabilities.scalar && count > 1 {
        let output_len = shape
            .0
            .checked_mul(shape.1)
            .ok_or_else(|| Error::new("quantile: result dimensions are too large"))?;
        if output_len > 1 && (shape.0 == 1 || shape.1 == 1) {
            let oriented = oriented_vector_shape(count, probabilities.orientation);
            reoriented = oriented != shape;
            shape = oriented;
        }
    }
    let mut out = filled_matrix(shape, f64::NAN, "quantile")?;
    let slices = if dim == 1 { x.ncols() } else { x.nrows() };
    let extent = if dim == 1 { x.nrows() } else { x.ncols() };
    let mut sample = Vec::new();
    sample
        .try_reserve_exact(extent)
        .map_err(|_| Error::new("quantile: unable to allocate sample"))?;

    for slice in 0..slices {
        sample.clear();
        for offset in 0..extent {
            let value = if dim == 1 {
                x[[offset, slice]]
            } else {
                x[[slice, offset]]
            };
            if !value.is_nan() {
                sample.push(value);
            }
        }
        sample.sort_by(f64::total_cmp);
        for (index, &probability) in probabilities.values.iter().enumerate() {
            let value = sample_quantile_method_5(&sample, probability);
            if reoriented && dim == 1 {
                out[[0, index]] = value;
            } else if reoriented {
                out[[index, 0]] = value;
            } else if dim == 1 {
                out[[index, slice]] = value;
            } else {
                out[[slice, index]] = value;
            }
        }
    }
    Ok(out)
}

fn oriented_vector_shape(count: usize, orientation: Orientation) -> (usize, usize) {
    match orientation {
        Orientation::Row => (1, count),
        Orientation::Column => (count, 1),
    }
}

fn filled_matrix(shape: (usize, usize), value: f64, name: &str) -> Result<Matrix> {
    let len = shape
        .0
        .checked_mul(shape.1)
        .ok_or_else(|| Error::new(format!("{name}: result dimensions are too large")))?;
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|_| Error::new(format!("{name}: unable to allocate result")))?;
    data.resize(len, value);
    Matrix::from_shape_vec(shape, data)
        .map_err(|_| Error::new(format!("{name}: invalid result shape")))
}

fn sample_quantile_method_5(sorted: &[f64], probability: f64) -> f64 {
    let n = sorted.len();
    if n == 0 {
        return f64::NAN;
    }

    // Method 5 places order statistic k at probability (k - 0.5) / n.
    // Clamp outside the first/last knot to the corresponding endpoint.
    let rank = n as f64 * probability + 0.5;
    if rank <= 1.0 {
        return sorted[0];
    }
    if rank >= n as f64 {
        return sorted[n - 1];
    }

    let lower_rank = rank.floor();
    let lower = lower_rank as usize;
    let fraction = rank - lower_rank;
    interpolate(sorted[lower - 1], sorted[lower], fraction)
}

fn interpolate(lower: f64, upper: f64, fraction: f64) -> f64 {
    if fraction == 0.0 || lower == upper {
        return lower;
    }
    if fraction == 1.0 {
        return upper;
    }
    lower * (1.0 - fraction) + upper * fraction
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{array, col, row, scalar};

    #[test]
    fn default_method_five_quantiles_and_percentiles() {
        let x = col(vec![4.0, 1.0, 3.0, 2.0]);
        let probabilities = row(vec![0.0, 0.25, 0.5, 0.75, 1.0]);
        assert_eq!(
            quantile(&x, &probabilities).unwrap(),
            row(vec![1.0, 1.5, 2.5, 3.5, 4.0])
        );
        assert_eq!(
            prctile(&x, &row(vec![0.0, 25.0, 50.0, 75.0, 100.0])).unwrap(),
            row(vec![1.0, 1.5, 2.5, 3.5, 4.0])
        );
        assert_eq!(quantile_default(&x), quantile(&x, &probabilities).unwrap());
        assert_eq!(
            prctile_default(&x),
            prctile(&x, &row(vec![0.0, 25.0, 50.0, 75.0, 100.0])).unwrap()
        );
        assert_eq!(
            quantile(&scalar(8.0), &row(vec![0.2, 0.8])).unwrap(),
            row(vec![8.0, 8.0])
        );
        assert_eq!(
            quantile(&scalar(8.0), &col(vec![0.2, 0.8])).unwrap(),
            col(vec![8.0, 8.0])
        );
    }

    #[test]
    fn quantiles_reduce_columns_rows_and_use_output_axis_shape() {
        let x = array![[1.0, 10.0], [3.0, 30.0], [5.0, 50.0]];
        let probs = col(vec![0.0, 0.5, 1.0]);
        assert_eq!(
            quantile(&x, &probs).unwrap(),
            array![[1.0, 10.0], [3.0, 30.0], [5.0, 50.0]]
        );
        assert_eq!(
            quantile_dim(&x, &probs, 2).unwrap(),
            array![[1.0, 5.5, 10.0], [3.0, 16.5, 30.0], [5.0, 27.5, 50.0]]
        );
        assert_eq!(
            quantile_dim(&row(vec![1.0, 5.0, 9.0]), &scalar(0.5), 2).unwrap(),
            scalar(5.0)
        );
        assert_eq!(
            prctile_dim(&x, &scalar(50.0), 2).unwrap(),
            col(vec![5.5, 16.5, 27.5])
        );
        assert_eq!(
            quantile_dim(&x, &scalar(0.5), 3).unwrap_err().to_string(),
            "quantile: DIM must be 1 or 2"
        );
    }

    #[test]
    fn vector_results_follow_probability_orientation() {
        let column = col(vec![1.0, 2.0, 3.0, 4.0]);
        let row_probabilities = row(vec![0.25, 0.75]);
        assert_eq!(
            quantile(&column, &row_probabilities).unwrap(),
            row(vec![1.5, 3.5])
        );
        assert_eq!(
            prctile(&column, &row(vec![25.0, 75.0])).unwrap(),
            row(vec![1.5, 3.5])
        );

        let row_data = row(vec![1.0, 2.0, 3.0, 4.0]);
        let column_probabilities = col(vec![0.25, 0.75]);
        assert_eq!(
            quantile(&row_data, &column_probabilities).unwrap(),
            col(vec![1.5, 3.5])
        );
        assert_eq!(
            prctile(&row_data, &col(vec![25.0, 75.0])).unwrap(),
            col(vec![1.5, 3.5])
        );

        assert_eq!(
            quantile_dim(&column, &row_probabilities, 1).unwrap(),
            row(vec![1.5, 3.5])
        );
        assert_eq!(
            quantile_dim(&row_data, &column_probabilities, 2).unwrap(),
            col(vec![1.5, 3.5])
        );
    }

    #[test]
    fn empty_inputs_use_default_probabilities_and_octave_shapes() {
        let empty = Matrix::zeros((0, 0));
        let custom_row = row(vec![0.2, 0.5, 0.8]);
        let custom_column = col(vec![0.2, 0.5, 0.8]);
        assert_eq!(quantile_default(&empty).dim(), (1, 5));
        assert_eq!(
            quantile(&empty, &Matrix::zeros((1, 0))).unwrap().dim(),
            (1, 5)
        );
        assert_eq!(
            prctile(&empty, &Matrix::zeros((1, 0))).unwrap().dim(),
            (1, 5)
        );
        assert!(
            quantile(&empty, &custom_row)
                .unwrap()
                .iter()
                .all(|v| v.is_nan())
        );
        assert_eq!(quantile(&empty, &custom_row).unwrap().dim(), (1, 3));
        assert_eq!(quantile(&empty, &custom_column).unwrap().dim(), (3, 1));
        assert_eq!(prctile_default(&Matrix::zeros((1, 0))).dim(), (1, 5));
        assert_eq!(quantile_default(&Matrix::zeros((0, 3))).dim(), (0, 5));
        assert_eq!(
            quantile_dim(&Matrix::zeros((0, 1)), &custom_row, 1)
                .unwrap()
                .dim(),
            (3, 1)
        );
    }

    #[test]
    fn quantile_integer_count_generates_even_probabilities_safely() {
        let x = col(vec![1.0, 2.0, 3.0]);
        assert_eq!(quantile(&x, &scalar(2.0)).unwrap(), row(vec![1.5, 2.5]));
        assert_eq!(quantile_dim(&x, &scalar(1.0), 1).unwrap(), row(vec![3.0]));
        assert!(quantile(&x, &scalar(2.5)).is_err());
        assert!(quantile(&x, &scalar(1e100)).is_err());
    }

    #[test]
    fn quantiles_omit_nan_and_preserve_empty_reduction_shapes() {
        let x = array![[1.0, f64::NAN], [f64::NAN, f64::NAN], [5.0, f64::NAN]];
        let result = quantile(&x, &row(vec![0.0, 0.5, 1.0])).unwrap();
        assert_eq!(result.column(0).to_vec(), vec![1.0, 3.0, 5.0]);
        assert!(result.column(1).iter().all(|value| value.is_nan()));

        assert_eq!(
            quantile_dim(&Matrix::zeros((0, 3)), &row(vec![0.25, 0.75]), 1)
                .unwrap()
                .dim(),
            (2, 3)
        );
        assert_eq!(
            quantile_dim(&Matrix::zeros((3, 0)), &scalar(0.5), 2)
                .unwrap()
                .dim(),
            (3, 1)
        );
        assert!(
            quantile_dim(&Matrix::zeros((0, 2)), &scalar(0.5), 1)
                .unwrap()
                .iter()
                .all(|value| value.is_nan())
        );
    }

    #[test]
    fn probabilities_are_validated_and_infinities_are_ordered() {
        let x = col(vec![f64::NEG_INFINITY, 0.0, f64::INFINITY]);
        let q = quantile(&x, &row(vec![0.0, 0.25, 0.5, 0.75, 1.0])).unwrap();
        assert_eq!(q[[0, 0]], f64::NEG_INFINITY);
        assert_eq!(q[[0, 1]], f64::NEG_INFINITY);
        assert_eq!(q[[0, 2]], 0.0);
        assert!(q[[0, 3]].is_infinite() && q[[0, 3]].is_sign_positive());
        assert_eq!(q[[0, 4]], f64::INFINITY);

        assert_eq!(quantile(&x, &row(vec![])).unwrap(), q);
        assert!(quantile(&x, &array![[0.1, 0.2], [0.3, 0.4]]).is_err());
        assert!(quantile(&x, &scalar(f64::NAN)).is_err());
        assert!(quantile(&x, &scalar(f64::INFINITY)).is_err());
        assert!(quantile(&x, &scalar(-0.1)).is_err());
        assert!(quantile(&x, &scalar(1.1)).is_err());
        assert!(prctile(&x, &scalar(100.1)).is_err());
        assert!(prctile_dim(&x, &scalar(50.0), 0).is_err());
    }
}
