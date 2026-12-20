//! Sorted set operations on real matrices.
//!
//! These functions implement the default, element-wise `"sorted"` behavior of
//! Octave's set operations. Matrices are treated as vectors in column-major
//! order. Results from `unique`, `union`, `intersect`, `setdiff`, and `setxor`
//! follow Octave's vector orientation rules. `ismember` instead
//! preserves the shape of its first input.
//!
//! This module intentionally does not implement option parsing, `"stable"` or
//! `"rows"` modes, complex values, or cell arrays. NaNs sort last and do not
//! compare equal, even to another NaN;
//! positive and negative zero compare equal. When a representative value is
//! needed, the earliest matching input element is retained.

use crate::{Matrix, col, row};
use std::cmp::Ordering;

#[derive(Clone, Copy, Debug)]
struct Entry {
    value: f64,
    /// One-based column-major linear index in its source.
    index: usize,
}

fn compare_values(a: f64, b: f64) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => a.partial_cmp(&b).expect("non-NaN values are comparable"),
    }
}

fn same_value(a: f64, b: f64) -> bool {
    a == b
}

fn entries(a: &Matrix) -> Vec<Entry> {
    let mut result = Vec::with_capacity(a.len());
    let mut index = 1;
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            result.push(Entry {
                value: a[[i, j]],
                index,
            });
            index += 1;
        }
    }
    result
}

fn sorted_unique(mut values: Vec<Entry>) -> Vec<Entry> {
    values.sort_by(|a, b| compare_values(a.value, b.value).then_with(|| a.index.cmp(&b.index)));

    let mut unique: Vec<Entry> = Vec::with_capacity(values.len());
    for entry in values {
        if unique
            .last()
            .is_none_or(|last| !same_value(last.value, entry.value))
        {
            unique.push(entry);
        }
    }
    unique
}

fn contains(sorted_values: &[Entry], value: f64) -> bool {
    !value.is_nan()
        && sorted_values
            .binary_search_by(|entry| compare_values(entry.value, value))
            .is_ok()
}

fn vector(values: Vec<f64>, as_row: bool) -> Matrix {
    if as_row { row(values) } else { col(values) }
}

fn values(entries: &[Entry]) -> Vec<f64> {
    entries.iter().map(|entry| entry.value).collect()
}

/// Return the sorted unique elements of `a`.
///
/// The elements of `a` are read in column-major linear order. A column-vector
/// input produces a column vector, as does a non-vector matrix; nonempty row
/// vectors remain rows. NaNs remain distinct. Signed zeros compare equal.
pub fn unique(a: &Matrix) -> Matrix {
    if a.is_empty() {
        return if a.dim() == (0, 0) {
            a.clone()
        } else {
            col(vec![])
        };
    }
    vector(values(&sorted_unique(entries(a))), a.nrows() == 1)
}

/// Return sorted unique elements and their first source indices.
///
/// The index vector is always a column vector of one-based column-major linear
/// indices, matching Octave's default `"first"` index selection. The value
/// vector has the same orientation as [`unique`].
pub fn unique_with_indices(a: &Matrix) -> (Matrix, Matrix) {
    if a.is_empty() {
        return (unique(a), Matrix::zeros((0, 0)));
    }
    let unique = sorted_unique(entries(a));
    (
        vector(values(&unique), a.nrows() == 1),
        col(unique.iter().map(|entry| entry.index as f64).collect()),
    )
}

/// Return the sorted union of the elements in `a` and `b`.
///
/// The output is a row vector only when both inputs are row vectors; otherwise
/// it is a column vector. NaNs remain distinct and signed zeros compare equal.
pub fn union(a: &Matrix, b: &Matrix) -> Matrix {
    let mut all = entries(a);
    let offset = all.len();
    all.extend(entries(b).into_iter().map(|mut entry| {
        // Keep equal values from `a` ahead of values from `b`, so the retained
        // representative for signed zero (and other equal encodings) comes
        // from the first input whenever possible.
        entry.index += offset;
        entry
    }));
    let result = vector(
        values(&sorted_unique(all)),
        a.nrows() == 1 && b.nrows() == 1,
    );
    if result.is_empty() {
        col(vec![])
    } else {
        result
    }
}

/// Return the sorted elements common to `a` and `b`.
///
/// The output is a row vector only when both inputs are row vectors; otherwise
/// it is a column vector. For equal values, the representative is taken from
/// the first occurrence in `a`.
pub fn intersect(a: &Matrix, b: &Matrix) -> Matrix {
    if a.is_empty() || b.is_empty() {
        return Matrix::zeros((0, 0));
    }
    let left = sorted_unique(entries(a));
    let right = sorted_unique(entries(b));
    let common: Vec<Entry> = left
        .into_iter()
        .filter(|entry| contains(&right, entry.value))
        .collect();
    vector(values(&common), a.nrows() == 1 && b.nrows() == 1)
}

/// Return the sorted unique elements of `a` that are not in `b`.
///
/// The output is a row vector when `a` is a row vector and a column vector
/// otherwise. For equal values, the representative is taken from `a`.
pub fn setdiff(a: &Matrix, b: &Matrix) -> Matrix {
    if a.is_empty() {
        return unique(a);
    }
    let left = sorted_unique(entries(a));
    let right = sorted_unique(entries(b));
    let difference: Vec<Entry> = left
        .into_iter()
        .filter(|entry| !contains(&right, entry.value))
        .collect();
    vector(values(&difference), a.nrows() == 1)
}

/// Return the sorted elements present in exactly one of `a` and `b`.
///
/// The output is a row vector only when both inputs are row vectors; otherwise
/// it is a column vector.
pub fn setxor(a: &Matrix, b: &Matrix) -> Matrix {
    if a.is_empty() {
        return unique(b);
    }
    if b.is_empty() {
        return unique(a);
    }
    let left = sorted_unique(entries(a));
    let right = sorted_unique(entries(b));
    let left_only: Vec<Entry> = left
        .iter()
        .copied()
        .filter(|entry| !contains(&right, entry.value))
        .collect();
    let right_only: Vec<Entry> = right
        .iter()
        .copied()
        .filter(|entry| !contains(&left, entry.value))
        .collect();
    let mut exclusive: Vec<Entry> = left_only.into_iter().chain(right_only).collect();
    exclusive.sort_by(|a, b| compare_values(a.value, b.value));
    vector(values(&exclusive), a.nrows() == 1 && b.nrows() == 1)
}

/// Test whether each element of `a` occurs in `s`.
///
/// Returns `(tf, s_idx)`. Both matrices have the same shape as `a`; `tf`
/// contains numeric 1/0 values, and `s_idx` contains the first matching
/// one-based column-major linear index into `s`, or zero when absent. Duplicate
/// values in `s` use the lowest linear index. NaNs never match and signed
/// zeros compare equal.
pub fn ismember(a: &Matrix, s: &Matrix) -> (Matrix, Matrix) {
    let sorted_s = sorted_unique(entries(s));
    let mut tf = Matrix::zeros(a.dim());
    let mut indices = Matrix::zeros(a.dim());
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            let value = a[[i, j]];
            if value.is_nan() {
                continue;
            }
            if let Ok(position) =
                sorted_s.binary_search_by(|entry| compare_values(entry.value, value))
            {
                tf[[i, j]] = 1.0;
                indices[[i, j]] = sorted_s[position].index as f64;
            }
        }
    }
    (tf, indices)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{array, from_rows};

    #[test]
    fn unique_uses_column_major_values_and_octave_vector_orientation() {
        let a = array![[3.0, 1.0, 2.0], [1.0, 4.0, 3.0]];
        assert_eq!(unique(&a), col(vec![1.0, 2.0, 3.0, 4.0]));
        assert_eq!(unique(&col(vec![3.0, 1.0, 1.0])), col(vec![1.0, 3.0]));
        assert_eq!(unique(&row(vec![3.0, 1.0, 1.0])), row(vec![1.0, 3.0]));
    }

    #[test]
    fn unique_indices_are_first_one_based_column_major_positions() {
        let a = array![[3.0, 1.0], [1.0, 3.0]];
        let (values, indices) = unique_with_indices(&a);
        assert_eq!(values, col(vec![1.0, 3.0]));
        assert_eq!(indices, col(vec![2.0, 1.0]));
    }

    #[test]
    fn binary_operations_are_sorted_and_have_documented_orientations() {
        let a = row(vec![3.0, 1.0, 1.0, 5.0]);
        let b = row(vec![2.0, 3.0, 4.0]);
        assert_eq!(union(&a, &b), row(vec![1.0, 2.0, 3.0, 4.0, 5.0]));
        assert_eq!(intersect(&a, &b), row(vec![3.0]));
        assert_eq!(setdiff(&a, &b), row(vec![1.0, 5.0]));
        assert_eq!(setxor(&a, &b), row(vec![1.0, 2.0, 4.0, 5.0]));
        assert_eq!(
            union(&a, &col(vec![3.0, 4.0])),
            col(vec![1.0, 3.0, 4.0, 5.0])
        );
        assert_eq!(
            setdiff(&array![[1.0, 2.0]], &row(vec![2.0])),
            row(vec![1.0])
        );
    }

    #[test]
    fn ismember_preserves_shape_and_returns_first_linear_match_or_zero() {
        let a = array![[3.0, 8.0], [1.0, 3.0]];
        let s = array![[1.0, 3.0], [3.0, 7.0]];
        let (tf, indices) = ismember(&a, &s);
        assert_eq!(tf, array![[1.0, 0.0], [1.0, 1.0]]);
        assert_eq!(indices, array![[2.0, 0.0], [1.0, 2.0]]);
    }

    #[test]
    fn nan_and_signed_zero_follow_octave_set_equality() {
        let nan = f64::NAN;
        let a = row(vec![0.0, -0.0, nan, nan, f64::INFINITY]);
        let unique_values = unique(&a);
        assert_eq!(unique_values.len(), 4);
        assert_eq!(unique_values[[0, 0]], 0.0);
        assert!(!unique_values[[0, 0]].is_sign_negative());
        assert!(unique_values[[0, 1]].is_infinite());
        assert!(unique_values[[0, 2]].is_nan());
        assert!(unique_values[[0, 3]].is_nan());

        let common = intersect(&row(vec![nan, -0.0]), &row(vec![nan, 0.0]));
        assert_eq!(common[[0, 0]], 0.0);
        assert_eq!(common.len(), 1);
        let diff = setdiff(&row(vec![nan, -0.0]), &row(vec![nan]));
        assert_eq!(diff[[0, 0]], -0.0);
        assert!(diff[[0, 1]].is_nan());
        let xor = setxor(&row(vec![nan]), &row(vec![nan, 2.0]));
        assert_eq!(xor[[0, 0]], 2.0);
        assert!(xor[[0, 1]].is_nan() && xor[[0, 2]].is_nan());

        let (tf, idx) = ismember(&row(vec![nan, -0.0]), &row(vec![0.0, nan, nan]));
        assert_eq!(tf, row(vec![0.0, 1.0]));
        assert_eq!(idx, row(vec![0.0, 1.0]));
    }

    #[test]
    fn empty_inputs_keep_operation_orientation_and_ismember_shape() {
        let empty_row = Matrix::zeros((1, 0));
        let empty_column = Matrix::zeros((0, 1));
        assert_eq!(unique(&empty_row).dim(), (0, 1));
        assert_eq!(unique(&empty_column).dim(), (0, 1));
        assert_eq!(union(&empty_row, &row(vec![1.0])).dim(), (1, 1));
        assert_eq!(union(&empty_row, &empty_column).dim(), (0, 1));
        assert_eq!(setdiff(&empty_row, &row(vec![1.0])).dim(), (0, 1));
        let (tf, idx) = ismember(&empty_column, &row(vec![1.0]));
        assert_eq!(tf.dim(), (0, 1));
        assert_eq!(idx.dim(), (0, 1));
    }

    #[test]
    fn nonvector_matrices_are_linearized_column_major() {
        let a = from_rows(vec![vec![2.0, 1.0], vec![1.0, 2.0]]).unwrap();
        let (unique_values, indices) = unique_with_indices(&a);
        assert_eq!(unique_values, col(vec![1.0, 2.0]));
        assert_eq!(indices, col(vec![2.0, 1.0]));
    }
}
