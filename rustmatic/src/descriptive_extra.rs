//! Additional real-matrix descriptive statistics.
//!
//! These functions implement the GNU Octave-style real, two-dimensional
//! behavior of `mode`, `histc`, and `meansq`.  Dimensions are one-based at the
//! public API boundary, as in Octave.

use crate::{Error, Matrix, Result};

/// Returns the most frequent value of `x` along Octave's default dimension.
///
/// The default dimension is the first dimension whose extent is not one
/// (dimension 1 if both extents are one). For matrices, this means each column
/// is processed independently, except that a row vector is processed across
/// its columns. Equal-frequency values are resolved to the smallest numeric
/// value. NaNs are treated as distinct values, matching Octave's comparison
/// semantics; an empty reduction produces NaN.
///
/// This operation uses the real-valued, two-dimensional form of Octave
/// `mode`; vecdim, `"all"`, non-real values, and the optional list of all
/// tied modes are not represented by this API.
pub fn mode(x: &Matrix) -> Matrix {
    mode_with_count(x).0
}

/// Returns the most frequent value of `x` along one-based dimension `dim`.
///
/// For `dim == 1`, each column is reduced to one row; for `dim == 2`, each row
/// is reduced to one column. Any positive `dim > 2` is a singleton dimension
/// for a 2-D matrix, so the input shape and values are returned unchanged.
/// Empty reductions contain NaN. Ties choose the smallest numeric value, and
/// NaNs are treated as distinct values, as in Octave's `mode`.
///
/// # Errors
///
/// Returns an error when `dim` is zero.
pub fn mode_dim(x: &Matrix, dim: usize) -> Result<Matrix> {
    mode_dim_with_count(x, dim).map(|(values, _)| values)
}

/// Returns the mode and its frequency along Octave's default dimension.
///
/// The frequency matrix has the same shape as the mode result. Empty
/// reductions have frequency zero; all other slices report the number of
/// occurrences of the selected mode. See [`mode`] for tie and NaN semantics.
pub fn mode_with_count(x: &Matrix) -> (Matrix, Matrix) {
    if x.dim() == (0, 0) {
        return (Matrix::from_elem((1, 1), f64::NAN), Matrix::zeros((1, 1)));
    }
    mode_dim_with_count(x, default_dim(x)).expect("the default dimension is valid")
}

/// Returns the mode and its frequency along one-based dimension `dim`.
///
/// The frequency matrix has the same shape as the mode result. Empty
/// reductions have frequency zero; singleton dimensions greater than two
/// return `x` and a matrix of ones. Ties choose the smallest numeric value.
/// Each NaN is considered a distinct value, following the comparisons used by
/// Octave's sorting-based implementation.
///
/// # Errors
///
/// Returns an error when `dim` is zero.
pub fn mode_dim_with_count(x: &Matrix, dim: usize) -> Result<(Matrix, Matrix)> {
    if dim == 0 {
        return Err(Error::new("mode: DIM must be a positive integer"));
    }
    if dim > 2 {
        return Ok((x.clone(), Matrix::ones(x.dim())));
    }

    let axis = dim - 1;
    let mut out_shape = x.dim();
    out_shape.0 = if axis == 0 { 1 } else { out_shape.0 };
    out_shape.1 = if axis == 1 { 1 } else { out_shape.1 };
    let (mut values, mut frequencies) = (
        Matrix::from_elem(out_shape, f64::NAN),
        Matrix::zeros(out_shape),
    );
    let slices = if axis == 0 { x.ncols() } else { x.nrows() };
    let extent = if axis == 0 { x.nrows() } else { x.ncols() };

    for slice in 0..slices {
        let samples: Vec<f64> = if axis == 0 {
            (0..extent).map(|i| x[[i, slice]]).collect()
        } else {
            (0..extent).map(|j| x[[slice, j]]).collect()
        };
        let (value, frequency) = slice_mode(&samples);
        if axis == 0 {
            values[[0, slice]] = value;
            frequencies[[0, slice]] = frequency as f64;
        } else {
            values[[slice, 0]] = value;
            frequencies[[slice, 0]] = frequency as f64;
        }
    }

    Ok((values, frequencies))
}

fn slice_mode(samples: &[f64]) -> (f64, usize) {
    if samples.is_empty() {
        return (f64::NAN, 0);
    }

    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mut best = sorted[0];
    let mut best_count = 0;
    let mut start = 0;

    while start < sorted.len() {
        let mut end = start + 1;
        while end < sorted.len() && sorted[start] == sorted[end] {
            end += 1;
        }
        let value = sorted[start];
        let count = end - start;
        if count > best_count || (count == best_count && is_less(value, best)) {
            best = value;
            best_count = count;
        }
        start = end;
    }
    (best, best_count)
}

fn is_less(a: f64, b: f64) -> bool {
    if a.is_nan() {
        false
    } else if b.is_nan() {
        true
    } else {
        a < b
    }
}

/// Counts values in histogram bins defined by `edges` along Octave's default
/// dimension, returning `(counts, indices)`.
///
/// For edges `e`, each bin `k < e.len()` counts values in
/// `e[k] <= x < e[k + 1]`; the last bin counts values exactly equal to the
/// final edge. Indices are represented as one-based numeric values in a matrix
/// shaped like `x`; zero indicates that a value fell outside all bins or was
/// NaN. The counts matrix replaces the operating dimension of `x` by the
/// number of edges. `edges` must be a nonempty row or column vector in
/// nondecreasing order; repeated edges are allowed and define empty bins.
///
/// This implements the real 2-D `histc` form. Higher-dimensional arrays and
/// non-vector edge arrays are not supported.
///
/// # Errors
///
/// Returns an error if `edges` is empty, is not a row or column vector,
/// contains NaN, is decreasing, or if the selected dimension is not 1 or 2.
pub fn histc(x: &Matrix, edges: &Matrix) -> Result<(Matrix, Matrix)> {
    histc_dim(x, edges, default_dim(x))
}

/// Counts values in bins defined by `edges` along one-based dimension `dim`.
///
/// The count and index conventions are those documented for [`histc`].
/// `dim` must be 1 (down rows) or 2 (across columns). Edges must form a
/// nonempty, nondecreasing row or column vector; repeated edges are permitted.
///
/// # Errors
///
/// Returns an error for an invalid dimension, an empty or non-vector edge
/// array, NaN edges, or decreasing edges.
pub fn histc_dim(x: &Matrix, edges: &Matrix, dim: usize) -> Result<(Matrix, Matrix)> {
    if dim != 1 && dim != 2 {
        return Err(Error::new("histc: DIM must be 1 or 2"));
    }
    if edges.is_empty() || (edges.nrows() != 1 && edges.ncols() != 1) {
        return Err(Error::new("histc: EDGES must be a nonempty vector"));
    }
    let edge_values = if edges.nrows() == 1 {
        edges.row(0).to_vec()
    } else {
        edges.column(0).to_vec()
    };
    if edge_values.iter().any(|edge| edge.is_nan())
        || edge_values.windows(2).any(|pair| pair[0] > pair[1])
    {
        return Err(Error::new(
            "histc: EDGES must be monotonically nondecreasing and contain no NaN",
        ));
    }

    let axis = dim - 1;
    let mut count_shape = x.dim();
    if axis == 0 {
        count_shape.0 = edge_values.len();
    } else {
        count_shape.1 = edge_values.len();
    }
    let mut counts = Matrix::zeros(count_shape);
    let mut indices = Matrix::zeros(x.dim());
    let slices = if axis == 0 { x.ncols() } else { x.nrows() };
    let extent = if axis == 0 { x.nrows() } else { x.ncols() };

    for slice in 0..slices {
        for offset in 0..extent {
            let value = if axis == 0 {
                x[[offset, slice]]
            } else {
                x[[slice, offset]]
            };
            let bin = histogram_bin(value, &edge_values);
            if bin != 0 {
                if axis == 0 {
                    counts[[bin - 1, slice]] += 1.0;
                    indices[[offset, slice]] = bin as f64;
                } else {
                    counts[[slice, bin - 1]] += 1.0;
                    indices[[slice, offset]] = bin as f64;
                }
            }
        }
    }
    Ok((counts, indices))
}

fn histogram_bin(value: f64, edges: &[f64]) -> usize {
    if value.is_nan() || value < edges[0] || value > edges[edges.len() - 1] {
        return 0;
    }
    // upper_bound - 1 gives the last edge not greater than `value`, expressed
    // as a one-based bin. Equality with the final edge is the final bin.
    let mut low = 0;
    let mut high = edges.len();
    while low < high {
        let mid = low + (high - low) / 2;
        if edges[mid] <= value {
            low = mid + 1;
        } else {
            high = mid;
        }
    }
    low
}

/// Computes the mean of the squared real values along Octave's default
/// dimension.
///
/// For a nonempty reduction this is
/// `sum(x_i^2) / N`. The default dimension is the first extent not equal to
/// one, or dimension 1 if both extents equal one. NaNs propagate, as in
/// Octave's default `"includenan"` behavior. An empty reduction yields NaN
/// values because its sum and divisor are both zero. This API does not expose
/// Octave's `"omitnan"`, `"all"`, or `vecdim` argument forms.
pub fn meansq(x: &Matrix) -> Matrix {
    if x.dim() == (0, 0) {
        return crate::scalar(f64::NAN);
    }
    meansq_dim(x, default_dim(x)).expect("the default dimension is valid")
}

/// Computes the mean of squared values along one-based dimension `dim`.
///
/// For a nonempty reduction, each output element is
/// `sum(x_i^2) / N`, where `N` is the extent along `dim`. NaNs propagate.
/// Empty reductions yield NaN; a positive dimension greater than two is a
/// singleton dimension and returns `x.^2` without changing its shape.
///
/// # Errors
///
/// Returns an error when `dim` is zero.
pub fn meansq_dim(x: &Matrix, dim: usize) -> Result<Matrix> {
    meansq_impl(x, dim, false)
}

/// Computes mean square along Octave's default dimension while omitting NaNs.
///
/// Non-NaN values are squared and averaged independently in each slice. A
/// slice containing only NaNs, or an empty slice, returns NaN. This is the
/// 2-D equivalent of Octave's `"omitnan"` option.
pub fn meansq_omitnan(x: &Matrix) -> Matrix {
    meansq_impl(x, default_dim(x), true).expect("the default dimension is valid")
}

/// Computes mean square along one-based `dim`, omitting NaN values.
///
/// If a slice contains no non-NaN values, its result is NaN. Positive
/// dimensions greater than two are singleton dimensions and return `x.^2`.
///
/// # Errors
///
/// Returns an error when `dim` is zero.
pub fn meansq_dim_omitnan(x: &Matrix, dim: usize) -> Result<Matrix> {
    meansq_impl(x, dim, true)
}

fn meansq_impl(x: &Matrix, dim: usize, omit_nan: bool) -> Result<Matrix> {
    if dim == 0 {
        return Err(Error::new("meansq: DIM must be a positive integer"));
    }
    if dim > 2 {
        return Ok(x.mapv(|value| value * value));
    }

    let axis = dim - 1;
    let mut out_shape = x.dim();
    if axis == 0 {
        out_shape.0 = 1;
    } else {
        out_shape.1 = 1;
    }
    let mut out = Matrix::from_elem(out_shape, f64::NAN);
    let slices = if axis == 0 { x.ncols() } else { x.nrows() };
    let extent = if axis == 0 { x.nrows() } else { x.ncols() };

    for slice in 0..slices {
        let mut sum = 0.0;
        let mut count = 0usize;
        for offset in 0..extent {
            let value = if axis == 0 {
                x[[offset, slice]]
            } else {
                x[[slice, offset]]
            };
            if omit_nan && value.is_nan() {
                continue;
            }
            sum += value * value;
            count += 1;
        }
        let result = if count == 0 {
            f64::NAN
        } else {
            sum / count as f64
        };
        if axis == 0 {
            out[[0, slice]] = result;
        } else {
            out[[slice, 0]] = result;
        }
    }
    Ok(out)
}

fn default_dim(x: &Matrix) -> usize {
    if x.nrows() != 1 {
        1
    } else if x.ncols() != 1 {
        2
    } else {
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{array, col, row, scalar};

    #[test]
    fn empty_default_reductions_return_scalar_nan() {
        let empty = Matrix::zeros((0, 0));
        assert!(mode(&empty)[[0, 0]].is_nan());
        assert!(meansq(&empty)[[0, 0]].is_nan());
    }

    #[test]
    fn mode_uses_smallest_tie_and_returns_frequency() {
        let x = array![[4.0, 3.0], [2.0, 3.0], [4.0, 1.0], [2.0, 1.0]];
        let (m, f) = mode_with_count(&x);
        assert_eq!(m, row(vec![2.0, 1.0]));
        assert_eq!(f, row(vec![2.0, 2.0]));
        assert_eq!(mode_dim(&x, 2).unwrap(), col(vec![3.0, 2.0, 1.0, 1.0]));
        assert_eq!(
            mode_dim_with_count(&x, 2).unwrap().1,
            col(vec![1.0, 1.0, 1.0, 1.0])
        );
        assert!(mode_dim(&x, 0).is_err());
        assert_eq!(mode_dim(&x, 3).unwrap(), x);
    }

    #[test]
    fn mode_handles_nan_infinity_empty_and_singleton_slices() {
        let x = col(vec![f64::NAN, 2.0, f64::NAN, f64::INFINITY, f64::INFINITY]);
        let (m, f) = mode_with_count(&x);
        assert_eq!(m[[0, 0]], f64::INFINITY);
        assert_eq!(f[[0, 0]], 2.0);
        assert!(mode(&col(vec![f64::NAN, f64::NAN]))[[0, 0]].is_nan());
        assert_eq!(mode_with_count(&Matrix::zeros((3, 0))).0.dim(), (1, 0));
        assert_eq!(mode_with_count(&Matrix::zeros((3, 0))).1.dim(), (1, 0));
        let (m, f) = mode_with_count(&Matrix::zeros((0, 3)));
        assert!(m.iter().all(|v| v.is_nan()));
        assert_eq!(f, Matrix::zeros((1, 3)));
        let (m, f) = mode_with_count(&Matrix::zeros((0, 0)));
        assert!(m[[0, 0]].is_nan());
        assert_eq!(f, scalar(0.0));
        assert_eq!(mode_with_count(&scalar(7.0)), (scalar(7.0), scalar(1.0)));
    }

    #[test]
    fn histc_counts_bins_and_returns_one_based_indices() {
        let x = row(vec![-1.0, 0.0, 0.5, 1.0, 2.0, 3.0, 4.0, f64::NAN]);
        let (counts, indices) = histc(&x, &row(vec![0.0, 1.0, 3.0])).unwrap();
        assert_eq!(counts, row(vec![2.0, 2.0, 1.0]));
        assert_eq!(indices, row(vec![0.0, 1.0, 1.0, 2.0, 2.0, 3.0, 0.0, 0.0]));
    }

    #[test]
    fn histc_operates_on_both_axes_and_validates_edges_and_dimensions() {
        let x = array![[0.0, 1.0, 2.0], [1.0, 2.0, 3.0]];
        let edges = col(vec![0.0, 2.0, 3.0]);
        let (counts, idx) = histc_dim(&x, &edges, 1).unwrap();
        assert_eq!(
            counts,
            array![[2.0, 1.0, 0.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]]
        );
        assert_eq!(idx, array![[1.0, 1.0, 2.0], [1.0, 2.0, 3.0]]);
        let (counts, idx) = histc_dim(&x, &edges, 2).unwrap();
        assert_eq!(counts, array![[2.0, 1.0, 0.0], [1.0, 1.0, 1.0]]);
        assert_eq!(idx, array![[1.0, 1.0, 2.0], [1.0, 2.0, 3.0]]);
        assert_eq!(
            histc(&Matrix::zeros((0, 3)), &edges).unwrap().0.dim(),
            (3, 3)
        );
        assert!(histc_dim(&x, &edges, 0).is_err());
        assert!(histc_dim(&x, &edges, 3).is_err());
        assert!(histc(&x, &Matrix::zeros((0, 0))).is_err());
        assert!(histc(&x, &array![[0.0, 1.0], [2.0, 3.0]]).is_err());
        assert!(histc(&x, &row(vec![0.0, 2.0, 1.0])).is_err());
        assert!(histc(&x, &row(vec![0.0, f64::NAN])).is_err());
    }

    #[test]
    fn histc_allows_repeated_edges_and_infinite_endpoints() {
        let x = row(vec![f64::NEG_INFINITY, 0.0, 1.0, f64::INFINITY]);
        let (counts, indices) =
            histc(&x, &row(vec![f64::NEG_INFINITY, 0.0, 0.0, f64::INFINITY])).unwrap();
        assert_eq!(counts, row(vec![1.0, 0.0, 2.0, 1.0]));
        assert_eq!(indices, row(vec![1.0, 3.0, 3.0, 4.0]));
    }

    #[test]
    fn meansq_obeys_default_and_explicit_axes_and_nan_policy() {
        let x = array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];
        assert_eq!(meansq(&x), row(vec![35.0 / 3.0, 56.0 / 3.0]));
        assert_eq!(meansq_dim(&x, 2).unwrap(), col(vec![2.5, 12.5, 30.5]));
        assert_eq!(meansq_dim(&x, 3).unwrap(), x.mapv(|v| v * v));
        assert!(meansq_dim(&x, 0).is_err());
        let with_nan = col(vec![3.0, f64::NAN, 4.0]);
        assert!(meansq(&with_nan)[[0, 0]].is_nan());
        assert_eq!(meansq_omitnan(&with_nan), scalar(12.5));
        assert!(meansq_dim_omitnan(&col(vec![f64::NAN, f64::NAN]), 1).unwrap()[[0, 0]].is_nan());
    }

    #[test]
    fn meansq_handles_infinities_singletons_and_empty_shapes() {
        assert!(meansq(&col(vec![f64::INFINITY, 1.0]))[[0, 0]].is_infinite());
        assert_eq!(meansq(&scalar(3.0)), scalar(9.0));
        let empty_column_slices = meansq_dim(&Matrix::zeros((0, 3)), 1).unwrap();
        assert_eq!(empty_column_slices.dim(), (1, 3));
        assert!(empty_column_slices.iter().all(|value| value.is_nan()));
        assert_eq!(meansq(&Matrix::zeros((3, 0))).dim(), (1, 0));
    }
}
