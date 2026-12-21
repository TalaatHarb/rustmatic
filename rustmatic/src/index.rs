//! One-based Octave-style indexing and indexed assignment (with auto-growth).

use crate::{Error, Matrix, Result};

/// A resolved index along one dimension (zero-based).
#[derive(Debug, Clone, PartialEq)]
pub enum Idx {
    All,
    List(Vec<usize>),
}

/// Converts index values (1-based, or a logical mask) into an [`Idx`].
pub fn to_idx(m: &Matrix, is_mask: bool) -> Result<Idx> {
    if is_mask {
        // Linear indices are column-major, so walk the mask in that order.
        return Ok(Idx::List(m.t().iter().enumerate().filter(|(_, v)| **v != 0.0).map(|(i, _)| i).collect()));
    }
    let mut out = Vec::with_capacity(m.len());
    for &v in m.t().iter() {
        if v.fract() != 0.0 {
            return Err(Error::new(format!("subscript indices must be either positive integers or logicals (got {v})")));
        }
        if v < 1.0 {
            return Err(Error::new(if v == 0.0 {
                "index (0): out of bound; value 0 out of bound".to_string()
            } else {
                format!("index ({v}): out of bound; value {v} out of bound")
            }));
        }
        out.push(v as usize - 1);
    }
    Ok(Idx::List(out))
}

fn expand(i: &Idx, n: usize) -> Vec<usize> {
    match i {
        Idx::All => (0..n).collect(),
        Idx::List(v) => v.clone(),
    }
}

/// `a(idx)`: linear indexing; the result takes the shape of `a` for vectors, of the index otherwise.
pub fn get_linear(a: &Matrix, idx: &Idx, idx_shape: (usize, usize)) -> Result<Matrix> {
    let r = a.nrows();
    let flat = |k: usize| a[[k % r.max(1), k / r.max(1)]];
    let list = expand(idx, a.len());
    if let Some(&bad) = list.iter().find(|&&k| k >= a.len()) {
        return Err(Error::new(format!("index ({}): out of bound {}", bad + 1, a.len())));
    }
    let vals: Vec<f64> = list.iter().map(|&k| flat(k)).collect();
    let n = vals.len();
    let src_row = a.nrows() == 1 && a.ncols() != 1;
    let src_col = a.ncols() == 1 && a.nrows() != 1;
    let idx_matrix = idx_shape.0 != 1 && idx_shape.1 != 1;
    let (r, c) = match idx {
        Idx::All => (n, 1),
        // Masks (and any index whose count differs from its shape) yield a vector.
        Idx::List(_) if idx_shape.0 * idx_shape.1 != n => if src_row || idx_shape.0 == 1 { (1, n) } else { (n, 1) },
        Idx::List(_) if idx_matrix => idx_shape,
        Idx::List(_) if src_row => (1, n),
        Idx::List(_) if src_col => (n, 1),
        Idx::List(_) => idx_shape,
    };
    // Values come in column-major order of the target shape.
    Ok(Matrix::from_shape_vec((c, r), vals).unwrap().t().to_owned())
}

/// `a(rows, cols)`.
pub fn get_2d(a: &Matrix, rows: &Idx, cols: &Idx) -> Result<Matrix> {
    let rs = expand(rows, a.nrows());
    let cs = expand(cols, a.ncols());
    if let Some(&b) = rs.iter().find(|&&i| i >= a.nrows()) {
        return Err(Error::new(format!("out of bound; value {} out of bound {}", b + 1, a.nrows())));
    }
    if let Some(&b) = cs.iter().find(|&&j| j >= a.ncols()) {
        return Err(Error::new(format!("out of bound; value {} out of bound {}", b + 1, a.ncols())));
    }
    Ok(Matrix::from_shape_fn((rs.len(), cs.len()), |(i, j)| a[[rs[i], cs[j]]]))
}

fn grow(a: &Matrix, r: usize, c: usize) -> Matrix {
    if r <= a.nrows() && c <= a.ncols() {
        return a.clone();
    }
    let mut out = Matrix::zeros((r.max(a.nrows()), c.max(a.ncols())));
    out.slice_mut(ndarray::s![..a.nrows(), ..a.ncols()]).assign(a);
    out
}

fn rhs_at(rhs: &Matrix, k: usize, n: usize) -> Result<f64> {
    if rhs.len() == 1 {
        Ok(rhs[[0, 0]])
    } else if rhs.len() == n {
        Ok(rhs.t().iter().copied().nth(k).unwrap())
    } else {
        Err(Error::new("=: nonconformant arguments"))
    }
}

/// `a(idx) = rhs`, growing vectors as needed.
pub fn set_linear(a: &Matrix, idx: &Idx, rhs: &Matrix) -> Result<Matrix> {
    let list = expand(idx, a.len());
    let n = list.len();
    let max = list.iter().copied().max().map_or(0, |m| m + 1);
    let mut out = if max > a.len() {
        if a.is_empty() || a.nrows() == 1 {
            grow(&if a.is_empty() { Matrix::zeros((1, 0)) } else { a.clone() }, 1, max)
        } else if a.ncols() == 1 {
            grow(a, max, 1)
        } else {
            return Err(Error::new("Octave:index-out-of-bounds: A(I) = X: X must have the same size as I"));
        }
    } else {
        a.clone()
    };
    let r = out.nrows();
    for (k, &p) in list.iter().enumerate() {
        out[[p % r, p / r]] = rhs_at(rhs, k, n)?;
    }
    Ok(out)
}

/// `a(rows, cols) = rhs`, growing as needed.
pub fn set_2d(a: &Matrix, rows: &Idx, cols: &Idx, rhs: &Matrix) -> Result<Matrix> {
    let rs = expand(rows, a.nrows().max(if a.is_empty() { rhs.nrows() } else { 0 }));
    let cs = expand(cols, a.ncols().max(if a.is_empty() { rhs.ncols() } else { 0 }));
    let mut out = grow(a, rs.iter().copied().max().map_or(0, |m| m + 1), cs.iter().copied().max().map_or(0, |m| m + 1));
    let n = rs.len() * cs.len();
    if rhs.len() != 1 && (rhs.nrows() != rs.len() || rhs.ncols() != cs.len()) {
        return Err(Error::new("=: nonconformant arguments"));
    }
    let mut k = 0;
    for &j in &cs {
        for &i in &rs {
            out[[i, j]] = rhs_at(rhs, k, n)?;
            k += 1;
        }
    }
    Ok(out)
}

/// Deletes elements/rows/columns (`a(idx) = []`).
pub fn delete(a: &Matrix, rows: Option<&Idx>, cols: Option<&Idx>) -> Result<Matrix> {
    match (rows, cols) {
        (Some(i), None) => {
            let del = expand(i, a.len());
            let keep: Vec<f64> = a.t().iter().enumerate().filter(|(k, _)| !del.contains(k)).map(|(_, v)| *v).collect();
            Ok(if a.ncols() == 1 && a.nrows() != 1 { crate::col(keep) } else { crate::row(keep) })
        }
        (Some(Idx::All), Some(c)) => {
            let del = expand(c, a.ncols());
            let keep: Vec<usize> = (0..a.ncols()).filter(|j| !del.contains(j)).collect();
            get_2d(a, &Idx::All, &Idx::List(keep))
        }
        (Some(r), Some(Idx::All)) => {
            let del = expand(r, a.nrows());
            let keep: Vec<usize> = (0..a.nrows()).filter(|i| !del.contains(i)).collect();
            get_2d(a, &Idx::List(keep), &Idx::All)
        }
        _ => Err(Error::new("a null assignment can only have one non-colon index")),
    }
}

/// An index argument as written in `a(...)`: a bare `:` or a value.
#[derive(Debug, Clone, Copy)]
pub enum Arg<'a> {
    All,
    Val(&'a Matrix),
}

/// There is no separate logical type, so a 0/1 array with more than one element is treated as a mask
/// when its length matches the indexed extent.
fn looks_like_mask(i: &Matrix, extent_matches: bool) -> bool {
    extent_matches && i.len() > 1 && i.iter().all(|&v| v == 0.0 || v == 1.0)
}

fn resolve(arg: &Arg, extent: usize) -> Result<Idx> {
    match arg {
        Arg::All => Ok(Idx::All),
        Arg::Val(m) => to_idx(m, looks_like_mask(m, m.len() == extent)),
    }
}

/// Value of `end` inside the `pos`-th of `n` index arguments of `a`.
pub fn end_value(a: &Matrix, pos: usize, n: usize) -> f64 {
    (match (n, pos) {
        (1, _) => a.len(),
        (_, 0) => a.nrows(),
        (_, 1) => a.ncols(),
        _ => 1,
    }) as f64
}

/// `a(args...)` with one or two subscripts.
pub fn get(a: &Matrix, args: &[Arg]) -> Result<Matrix> {
    match args {
        [] => Ok(a.clone()),
        [Arg::All] => get_linear(a, &Idx::All, (1, 1)),
        [Arg::Val(i)] => get_linear(a, &to_idx(i, looks_like_mask(i, i.dim() == a.dim()))?, i.dim()),
        [r, c] => get_2d(a, &resolve(r, a.nrows())?, &resolve(c, a.ncols())?),
        _ => Err(Error::new("only 1-D and 2-D indexing is supported")),
    }
}

/// `a(args...) = rhs`; assigning a 0x0 matrix deletes the selected elements.
pub fn set(a: &Matrix, args: &[Arg], rhs: &Matrix) -> Result<Matrix> {
    let deleting = rhs.dim() == (0, 0);
    match args {
        [Arg::All] if !deleting => set_linear(a, &Idx::All, rhs),
        [Arg::Val(i)] => {
            let idx = to_idx(i, looks_like_mask(i, i.dim() == a.dim()))?;
            if deleting { delete(a, Some(&idx), None) } else { set_linear(a, &idx, rhs) }
        }
        [r, c] => {
            let (ri, ci) = (resolve(r, a.nrows())?, resolve(c, a.ncols())?);
            if deleting { delete(a, Some(&ri), Some(&ci)) } else { set_2d(a, &ri, &ci, rhs) }
        }
        _ => Err(Error::new("unsupported indexed assignment")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{array, col, row, scalar};

    fn l(v: &[usize]) -> Idx { Idx::List(v.to_vec()) }

    #[test]
    fn linear_get_keeps_vector_orientation() {
        let v = row(vec![10.0, 20.0, 30.0]);
        assert_eq!(get_linear(&v, &l(&[2]), (1, 1)).unwrap(), scalar(30.0));
        assert_eq!(get_linear(&v, &l(&[0, 1]), (2, 1)).unwrap(), row(vec![10.0, 20.0]));
        assert!(get_linear(&v, &l(&[3]), (1, 1)).is_err());
        let m = array![[1.0, 2.0], [3.0, 4.0]];
        assert_eq!(get_linear(&m, &Idx::All, (1, 1)).unwrap(), col(vec![1.0, 3.0, 2.0, 4.0]));
    }

    #[test]
    fn two_d_get_set() {
        let m = array![[1.0, 2.0], [3.0, 4.0]];
        assert_eq!(get_2d(&m, &l(&[1]), &Idx::All).unwrap(), row(vec![3.0, 4.0]));
        let s = set_2d(&m, &l(&[2]), &l(&[2]), &scalar(9.0)).unwrap();
        assert_eq!(s.dim(), (3, 3));
        assert_eq!(s[[2, 2]], 9.0);
        let c = set_2d(&m, &Idx::All, &l(&[0]), &col(vec![7.0, 8.0])).unwrap();
        assert_eq!(c, array![[7.0, 2.0], [8.0, 4.0]]);
    }

    #[test]
    fn growing_and_delete() {
        let g = set_linear(&Matrix::zeros((0, 0)), &l(&[2]), &scalar(5.0)).unwrap();
        assert_eq!(g, row(vec![0.0, 0.0, 5.0]));
        let d = delete(&row(vec![1.0, 2.0, 3.0]), Some(&l(&[1])), None).unwrap();
        assert_eq!(d, row(vec![1.0, 3.0]));
    }

    #[test]
    fn masks_and_args() {
        let v = row(vec![5.0, 6.0, 7.0]);
        let mask = row(vec![1.0, 0.0, 1.0]);
        assert_eq!(get(&v, &[Arg::Val(&mask)]).unwrap(), row(vec![5.0, 7.0]));
        assert_eq!(get(&v, &[Arg::Val(&scalar(1.0))]).unwrap(), scalar(5.0));
        assert_eq!(set(&v, &[Arg::Val(&mask)], &scalar(0.0)).unwrap(), row(vec![0.0, 6.0, 0.0]));
        assert_eq!(set(&v, &[Arg::Val(&scalar(2.0))], &Matrix::zeros((0, 0))).unwrap(), row(vec![5.0, 7.0]));
        assert_eq!(end_value(&v, 0, 1), 3.0);
    }

    #[test]
    fn matrix_masks_use_column_major_order() {
        let m = array![[16.0, 2.0], [5.0, 11.0]];
        let mask = array![[1.0, 1.0], [0.0, 0.0]];
        assert_eq!(set(&m, &[Arg::Val(&mask)], &scalar(0.0)).unwrap(), array![[0.0, 0.0], [5.0, 11.0]]);
        let mask = array![[0.0, 1.0], [1.0, 0.0]];
        assert_eq!(get(&m, &[Arg::Val(&mask)]).unwrap(), crate::col(vec![5.0, 2.0]));
        assert_eq!(set(&m, &[Arg::Val(&mask)], &row(vec![7.0, 8.0])).unwrap(), array![[16.0, 8.0], [7.0, 11.0]]);
    }

    #[test]
    fn index_validation() {
        assert!(to_idx(&scalar(0.0), false).is_err());
        assert!(to_idx(&scalar(1.5), false).is_err());
        assert_eq!(to_idx(&row(vec![1.0, 0.0, 1.0]), true).unwrap(), l(&[0, 2]));
    }
}
