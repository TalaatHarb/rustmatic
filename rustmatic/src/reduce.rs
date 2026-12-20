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
    if a.is_empty() { return crate::scalar(0.0); }
    along(a, dim, |v| v.iter().sum())
}

/// Multiplies entries along a dimension, returning the product of each column or row.
pub fn prod(a: &Matrix, dim: usize) -> Matrix {
    if a.is_empty() { return crate::scalar(1.0); }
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
        if n == 0 { f64::NAN } else if n % 2 == 1 { s[n / 2] } else { (s[n / 2 - 1] + s[n / 2]) / 2.0 }
    })
}

/// Returns the sample variance along a dimension, dividing by `n - 1`:
/// `sum((x - mean)^2) / (n - 1)`.
pub fn var(a: &Matrix, dim: usize) -> Matrix {
    along(a, dim, |v| {
        let n = v.len() as f64;
        if n == 1.0 { return 0.0; }
        let m = v.iter().sum::<f64>() / n;
        v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1.0)
    })
}

/// Returns the sample standard deviation, the square root of [`var`].
pub fn std(a: &Matrix, dim: usize) -> Matrix {
    var(a, dim).mapv(f64::sqrt)
}

/// Maximum (or minimum) along a dimension, returning values and 1-based indices.
pub fn extreme(a: &Matrix, dim: usize, want_max: bool) -> (Matrix, Matrix) {
    let pick = |v: &[f64]| -> (f64, f64) {
        let mut best: Option<(usize, f64)> = None;
        for (i, &x) in v.iter().enumerate() {
            if x.is_nan() { continue; }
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
        for j in 0..c { for i in 1..r { out[[i, j]] = f(out[[i - 1, j]], out[[i, j]]); } }
    } else {
        for i in 0..r { for j in 1..c { out[[i, j]] = f(out[[i, j - 1]], out[[i, j]]); } }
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
        (idx.iter().map(|&i| v[i]).collect(), idx.iter().map(|&i| (i + 1) as f64).collect())
    };
    if a.nrows() == 1 {
        let (v, i) = sort_vec(a.iter().copied().collect());
        return (row(v), row(i));
    }
    let (mut vals, mut idxs) = (a.clone(), a.clone());
    for j in 0..a.ncols() {
        let (v, i) = sort_vec(a.column(j).to_vec());
        for k in 0..v.len() { vals[[k, j]] = v[k]; idxs[[k, j]] = i[k]; }
    }
    (vals, idxs)
}

/// 1-based linear indices (column-major) of non-zero elements, as a row or column vector.
pub fn find(a: &Matrix) -> Matrix {
    let r = a.nrows();
    let mut hits = vec![];
    for j in 0..a.ncols() { for i in 0..r { if a[[i, j]] != 0.0 { hits.push((j * r + i + 1) as f64); } } }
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
            "reshape: can't reshape {}x{} array to {r}x{c} array", a.nrows(), a.ncols()
        )));
    }
    let flat: Vec<f64> = a.t().iter().copied().collect();
    Ok(Matrix::from_shape_vec((c, r), flat).unwrap().t().to_owned())
}

/// Tiles matrix `a` `m` times vertically and `n` times horizontally.
pub fn repmat(a: &Matrix, m: usize, n: usize) -> Matrix {
    Matrix::from_shape_fn((a.nrows() * m, a.ncols() * n), |(i, j)| a[[i % a.nrows(), j % a.ncols()]])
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
        assert_eq!(sum(&row(vec![1.0, 2.0, 3.0]), default_dim(&row(vec![1.0, 2.0, 3.0]))), scalar(6.0));
        assert_eq!(mean(&a, 1), row(vec![2.0, 3.0]));
        assert_eq!(median(&row(vec![3.0, 1.0, 2.0, 10.0]), 2), scalar(2.5));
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
