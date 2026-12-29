//! Reductions and reshaping helpers (`sum`, `max`, `sort`, `reshape`, ...).

use crate::{Error, Matrix, Result, col, row};

/// Octave default dimension: first non-singleton (1 = down columns, 2 = along rows).
pub fn default_dim(a: &Matrix) -> usize {
    if a.nrows() == 1 { 2 } else { 1 }
}

/// Applies `f` to each column (dim 1) or row (dim 2) and collects the results.
pub fn along(a: &Matrix, dim: usize, f: impl Fn(&[f64]) -> f64) -> Matrix {
    if dim == 1 {
        row(a.columns().into_iter().map(|c| f(&c.to_vec())).collect())
    } else {
        col(a.rows().into_iter().map(|r| f(&r.to_vec())).collect())
    }
}

/// Sums entries along a dimension, returning the sum of each column or row.
pub fn sum(a: &Matrix, dim: usize) -> Matrix {
    if a.is_empty() {
        return crate::scalar(0.0);
    }
    along(a, dim, |v| v.iter().sum())
}

/// Multiplies entries along a dimension, returning the product of each column or row.
pub fn prod(a: &Matrix, dim: usize) -> Matrix {
    if a.is_empty() {
        return crate::scalar(1.0);
    }
    along(a, dim, |v| v.iter().product())
}

/// Returns the arithmetic mean `sum(v) / n` along each column or row.
pub fn mean(a: &Matrix, dim: usize) -> Matrix {
    along(a, dim, |v| v.iter().sum::<f64>() / v.len() as f64)
}

/// Returns the middle value of each sorted column or row; for even lengths it averages the two middle values.
pub fn median(a: &Matrix, dim: usize) -> Matrix {
    along(a, dim, |v| {
        let mut s = v.to_vec();
        s.sort_by(f64::total_cmp);
        let n = s.len();
        if n == 0 {
            f64::NAN
        } else if n % 2 == 1 {
            s[n / 2]
        } else {
            (s[n / 2 - 1] + s[n / 2]) / 2.0
        }
    })
}

/// Returns the sample variance along a dimension, dividing by `n - 1`:
/// `sum((x - mean)^2) / (n - 1)`.
pub fn var(a: &Matrix, dim: usize) -> Matrix {
    along(a, dim, |v| {
        let n = v.len() as f64;
        if n == 1.0 {
            return 0.0;
        }
        let m = v.iter().sum::<f64>() / n;
        v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1.0)
    })
}

/// Returns the sample standard deviation, the square root of [`var`].
pub fn std(a: &Matrix, dim: usize) -> Matrix {
    var(a, dim).mapv(f64::sqrt)
}

/// Dimension selection for `var`/`std`: a single dimension or all elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VarDim {
    /// A one-based dimension, or a dimension greater than two.
    Dim(usize),
    /// Collapse every element (`"all"` or a dimension vector covering both axes).
    All,
}

fn var_shape(a: &Matrix, dim: usize) -> (usize, usize) {
    let (r, c) = a.dim();
    if dim == 1 { (1, c) } else { (r, 1) }
}

/// Shared implementation of Octave's `var` and `std` with normalization weights.
///
/// `w` is `None` or empty for the default normalization (`0`, divide by `n - 1`), a scalar
/// `0`/`1` normalization, or a nonnegative weight vector matching the extent along `dim`.
/// The second returned matrix is the (weighted) mean used, matching Octave's optional second
/// output of `var`. An empty default normalization of a 0-by-0 matrix returns scalar NaN;
/// callers that need the explicit-dimension empty shape can use [`VarDim::Dim`].
pub fn var_with_weights(
    a: &Matrix,
    w: Option<&Matrix>,
    dim: VarDim,
    name: &str,
) -> Result<(Matrix, Matrix)> {
    let w = w.filter(|m| !m.is_empty());
    if let VarDim::All = dim {
        if let Some(weights) = w {
            if weights.len() != 1 {
                return Err(Error::new(format!(
                    "{name}: W must be either 0 or 1 when using 'all' as dimension"
                )));
            }
        }
        let flat = col(a.t().iter().copied().collect());
        return var_with_weights(&flat, w, VarDim::Dim(1), name);
    }
    let dim = match dim {
        VarDim::Dim(d) => d,
        VarDim::All => unreachable!(),
    };
    if dim == 0 {
        return Err(Error::new(format!(
            "{name}: DIM must be a positive integer scalar, vector, or 'all'"
        )));
    }
    let (nrows, ncols) = a.dim();
    let n = match dim {
        1 => nrows,
        2 => ncols,
        _ => 1,
    };
    let shape = if dim > 2 { a.dim() } else { var_shape(a, dim) };
    // Validate W before computing so error precedence matches Octave.
    let scalar_weight = match w {
        None => None,
        Some(m) if m.len() == 1 => Some(crate::as_scalar(m)?),
        Some(m) if m.nrows() != 1 && m.ncols() != 1 => {
            return Err(Error::new(format!(
                "{name}: W must be 0, 1, or a vector of nonnegative integers"
            )));
        }
        Some(_) => None,
    };
    if let Some(v) = scalar_weight {
        if !v.is_finite() || (v != 0.0 && v != 1.0) {
            return Err(Error::new(format!(
                "{name}: W must be 0, 1, or a vector of nonnegative integers"
            )));
        }
    }
    let weight_vec: Option<Vec<f64>> = match w {
        Some(m) if scalar_weight.is_none() => {
            let vals: Vec<f64> = m.iter().copied().collect();
            if vals
                .iter()
                .any(|&v| !v.is_finite() || v < 0.0 || v.fract() != 0.0)
            {
                return Err(Error::new(format!(
                    "{name}: W must be 0, 1, or a vector of nonnegative integers"
                )));
            }
            if vals.len() != n {
                return Err(Error::new(format!(
                    "{name}: the length of W must be equal to the size of X in the dimension along which variance is calculated"
                )));
            }
            if n == 1 {
                return Err(Error::new(format!(
                    "{name}: the length of W must be equal to the size of X in the dimension along which variance is calculated"
                )));
            }
            Some(vals)
        }
        _ => None,
    };

    let mut values = Matrix::from_elem(shape, f64::NAN);
    let mut means = Matrix::from_elem(shape, f64::NAN);
    if dim > 2 {
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                let x = a[[i, j]];
                values[[i, j]] = if x.is_finite() { 0.0 } else { f64::NAN };
                means[[i, j]] = x;
            }
        }
        return Ok((values, means));
    }
    if a.is_empty() {
        return Ok((values, means));
    }

    let slices = if dim == 1 { ncols } else { nrows };
    for slice in 0..slices {
        let sample: Vec<f64> = (0..n)
            .map(|k| {
                if dim == 1 {
                    a[[k, slice]]
                } else {
                    a[[slice, k]]
                }
            })
            .collect();
        let (v, mu) = if n == 1 {
            let x = sample[0];
            (if x.is_finite() { 0.0 } else { f64::NAN }, x)
        } else if let Some(weights) = &weight_vec {
            let den: f64 = weights.iter().sum();
            let mu = weights.iter().zip(&sample).map(|(w, x)| w * x).sum::<f64>() / den;
            let v = weights
                .iter()
                .zip(&sample)
                .map(|(w, x)| w * (x - mu).powi(2))
                .sum::<f64>()
                / den;
            (v, mu)
        } else {
            let mu = sample.iter().sum::<f64>() / n as f64;
            let den = (n as f64 - 1.0) + scalar_weight.unwrap_or(0.0);
            let v = sample.iter().map(|x| (x - mu).powi(2)).sum::<f64>() / den;
            (v, mu)
        };
        if dim == 1 {
            values[[0, slice]] = v;
            means[[0, slice]] = mu;
        } else {
            values[[slice, 0]] = v;
            means[[slice, 0]] = mu;
        }
    }
    Ok((values, means))
}

/// Computes `std` with the same weight and dimension options as [`var_with_weights`].
pub fn std_with_weights(
    a: &Matrix,
    w: Option<&Matrix>,
    dim: VarDim,
    name: &str,
) -> Result<(Matrix, Matrix)> {
    let (v, mu) = var_with_weights(a, w, dim, name)?;
    Ok((v.mapv(f64::sqrt), mu))
}

/// Maximum (or minimum) along a dimension, returning values and 1-based indices.
pub fn extreme(a: &Matrix, dim: usize, want_max: bool) -> (Matrix, Matrix) {
    let pick = |v: &[f64]| -> (f64, f64) {
        let mut best: Option<(usize, f64)> = None;
        for (i, &x) in v.iter().enumerate() {
            if x.is_nan() {
                continue;
            }
            if best.is_none_or(|(_, b)| if want_max { x > b } else { x < b }) {
                best = Some((i, x));
            }
        }
        best.map_or((f64::NAN, 1.0), |(i, x)| (x, (i + 1) as f64))
    };
    let vals = along(a, dim, |v| pick(v).0);
    let idx = along(a, dim, |v| pick(v).1);
    (vals, idx)
}

/// Applies a binary accumulator down columns or across rows, producing one cumulative result per prefix.
/// Used for sums and min/max accumulations.
pub fn cumulative(a: &Matrix, dim: usize, f: impl Fn(f64, f64) -> f64) -> Matrix {
    let mut out = a.clone();
    let (r, c) = a.dim();
    if dim == 1 {
        for j in 0..c {
            for i in 1..r {
                out[[i, j]] = f(out[[i - 1, j]], out[[i, j]]);
            }
        }
    } else {
        for i in 0..r {
            for j in 1..c {
                out[[i, j]] = f(out[[i, j - 1]], out[[i, j]]);
            }
        }
    }
    out
}

/// Returns 1 if at least one entry is nonzero in each column or row, otherwise 0.
pub fn any(a: &Matrix, dim: usize) -> Matrix {
    along(a, dim, |v| v.iter().any(|&x| x != 0.0) as u8 as f64)
}

/// Returns 1 only if every entry is nonzero in each column or row, otherwise 0.
pub fn all(a: &Matrix, dim: usize) -> Matrix {
    along(a, dim, |v| v.iter().all(|&x| x != 0.0) as u8 as f64)
}

/// Sorts a vector (or each column of a matrix), returning values and 1-based permutation.
pub fn sort(a: &Matrix, descending: bool) -> (Matrix, Matrix) {
    let sort_vec = |v: Vec<f64>| -> (Vec<f64>, Vec<f64>) {
        let mut idx: Vec<usize> = (0..v.len()).collect();
        idx.sort_by(|&i, &j| {
            let o = v[i].total_cmp(&v[j]);
            if descending { o.reverse() } else { o }
        });
        (
            idx.iter().map(|&i| v[i]).collect(),
            idx.iter().map(|&i| (i + 1) as f64).collect(),
        )
    };
    if a.nrows() == 1 {
        let (v, i) = sort_vec(a.iter().copied().collect());
        return (row(v), row(i));
    }
    let (mut vals, mut idxs) = (a.clone(), a.clone());
    for j in 0..a.ncols() {
        let (v, i) = sort_vec(a.column(j).to_vec());
        for k in 0..v.len() {
            vals[[k, j]] = v[k];
            idxs[[k, j]] = i[k];
        }
    }
    (vals, idxs)
}

/// 1-based linear indices (column-major) of non-zero elements, as a row or column vector.
pub fn find(a: &Matrix) -> Matrix {
    let r = a.nrows();
    let mut hits = vec![];
    for j in 0..a.ncols() {
        for i in 0..r {
            if a[[i, j]] != 0.0 {
                hits.push((j * r + i + 1) as f64);
            }
        }
    }
    if a.nrows() == 1 { row(hits) } else { col(hits) }
}

/// Column-major flatten into a column vector.
pub fn flatten(a: &Matrix) -> Matrix {
    col(a.t().iter().copied().collect())
}

/// Column-major reshape.
pub fn reshape(a: &Matrix, r: usize, c: usize) -> Result<Matrix> {
    if r * c != a.len() {
        return Err(Error::new(format!(
            "reshape: can't reshape {}x{} array to {r}x{c} array",
            a.nrows(),
            a.ncols()
        )));
    }
    let flat: Vec<f64> = a.t().iter().copied().collect();
    Ok(Matrix::from_shape_vec((c, r), flat).unwrap().t().to_owned())
}

/// Tiles matrix `a` `m` times vertically and `n` times horizontally.
pub fn repmat(a: &Matrix, m: usize, n: usize) -> Matrix {
    Matrix::from_shape_fn((a.nrows() * m, a.ncols() * n), |(i, j)| {
        a[[i % a.nrows(), j % a.ncols()]]
    })
}

/// Vector -> diagonal matrix, matrix -> column of its diagonal.
pub fn diag(a: &Matrix) -> Matrix {
    if a.nrows() == 1 || a.ncols() == 1 {
        let v: Vec<f64> = a.iter().copied().collect();
        Matrix::from_shape_fn((v.len(), v.len()), |(i, j)| if i == j { v[i] } else { 0.0 })
    } else {
        col((0..a.nrows().min(a.ncols())).map(|i| a[[i, i]]).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{array, scalar};

    #[test]
    fn reductions_follow_octave_dims() {
        let a = array![[1.0, 2.0], [3.0, 4.0]];
        assert_eq!(sum(&a, 1), row(vec![4.0, 6.0]));
        assert_eq!(sum(&a, 2), col(vec![3.0, 7.0]));
        assert_eq!(
            sum(
                &row(vec![1.0, 2.0, 3.0]),
                default_dim(&row(vec![1.0, 2.0, 3.0]))
            ),
            scalar(6.0)
        );
        assert_eq!(mean(&a, 1), row(vec![2.0, 3.0]));
        assert_eq!(median(&row(vec![3.0, 1.0, 2.0, 10.0]), 2), scalar(2.5));
    }

    #[test]
    fn variance_normalization_weights_and_all_dimension() {
        let x = array![[1.0, 2.0], [3.0, 6.0]];
        let (sample, mean) = var_with_weights(&x, None, VarDim::Dim(1), "var").unwrap();
        assert_eq!(sample, row(vec![2.0, 8.0]));
        assert_eq!(mean, row(vec![2.0, 4.0]));

        let (population, _) =
            var_with_weights(&x, Some(&scalar(1.0)), VarDim::Dim(1), "var").unwrap();
        assert_eq!(population, row(vec![1.0, 4.0]));

        let weights = row(vec![1.0, 3.0]);
        let (weighted, weighted_mean) =
            var_with_weights(&col(vec![1.0, 5.0]), Some(&weights), VarDim::Dim(1), "var").unwrap();
        assert_eq!(weighted, scalar(3.0));
        assert_eq!(weighted_mean, scalar(4.0));

        let (all, _) = var_with_weights(&x, None, VarDim::All, "var").unwrap();
        assert_eq!(all, scalar(14.0 / 3.0));
        assert!(var_with_weights(&x, Some(&scalar(2.0)), VarDim::Dim(1), "var").is_err());
        assert!(var_with_weights(&x, Some(&row(vec![1.5, 2.0])), VarDim::Dim(1), "var").is_err());
    }

    #[test]
    fn max_returns_indices() {
        let (v, i) = extreme(&row(vec![3.0, 9.0, 2.0]), 2, true);
        assert_eq!((v, i), (scalar(9.0), scalar(2.0)));
    }

    #[test]
    fn sorting_and_find() {
        let (v, i) = sort(&row(vec![3.0, 1.0, 2.0]), false);
        assert_eq!(v, row(vec![1.0, 2.0, 3.0]));
        assert_eq!(i, row(vec![2.0, 3.0, 1.0]));
        assert_eq!(find(&row(vec![0.0, 5.0, 0.0, 1.0])), row(vec![2.0, 4.0]));
    }

    #[test]
    fn reshape_is_column_major() {
        let a = row(vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(reshape(&a, 2, 2).unwrap(), array![[1.0, 3.0], [2.0, 4.0]]);
        assert!(reshape(&a, 3, 2).is_err());
    }
}
