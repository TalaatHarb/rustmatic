//! Octave's sparse-matrix API implemented on dense storage.
//!
//! Rustmatic has no sparse storage type. As a deliberate design choice every function in this
//! module accepts and returns ordinary full matrices: `sparse(...)` builds a full matrix holding
//! the requested entries, `issparse` always returns `0` and `nzmax` reports the number of
//! nonzeros. Structural algorithms (orderings, elimination trees, matchings) treat exact zeros
//! as structurally absent entries, so they behave as they would on the equivalent sparse matrix.
//!
//! The module covers Octave's categories "Creation and Manipulation of Sparse Matrices",
//! "Linear Algebra on Sparse Matrices" and "Iterative Techniques Applied to Sparse Matrices".
//! Iterative solvers are exposed as generic functions taking closures for the operator
//! `x -> A*x` and the preconditioner solve `x -> M\x`, so callers holding function handles can
//! reuse them; the name-based [`dispatch`] wraps them for matrix-valued arguments.

use crate::builtin::rand_f64;
use crate::complex::CMatrix;
use crate::{Error, Matrix, Result, col, decomp, row, scalar};
use std::collections::{BTreeSet, VecDeque};

const EPS: f64 = f64::EPSILON;

/// Name-based dispatch for this module's builtins; `Ok(None)` when `name` is not handled.
pub fn dispatch(name: &str, args: &[Matrix], nargout: usize) -> Result<Option<Vec<Matrix>>> {
    let out = match name {
        "sparse" => {
            check(name, args, 1, 6, nargout, 1)?;
            vec![match args.len() {
                1 => args[0].clone(),
                2 => Matrix::zeros((uint(name, &args[0])?, uint(name, &args[1])?)),
                3 => sparse(&args[0], &args[1], &args[2], None, false)?,
                4 => return Err(invalid(name)),
                _ => {
                    let unique = args
                        .get(5)
                        .and_then(str_arg)
                        .is_some_and(|s| s.eq_ignore_ascii_case("unique"));
                    let size = (uint(name, &args[3])?, uint(name, &args[4])?);
                    sparse(&args[0], &args[1], &args[2], Some(size), unique)?
                }
            }]
        }
        "full" => {
            check(name, args, 1, 1, nargout, 1)?;
            vec![args[0].clone()]
        }
        "spalloc" => {
            check(name, args, 2, 3, nargout, 1)?;
            vec![Matrix::zeros((
                uint(name, &args[0])?,
                uint(name, &args[1])?,
            ))]
        }
        "speye" => {
            check(name, args, 1, 2, nargout, 1)?;
            let (m, n) = size_args(name, args)?;
            vec![Matrix::from_shape_fn((m, n), |(i, j)| {
                f64::from(u8::from(i == j))
            })]
        }
        "spones" => {
            check(name, args, 1, 1, nargout, 1)?;
            vec![spones(&args[0])]
        }
        "spdiags" => {
            check(name, args, 1, 4, nargout, 2)?;
            match args.len() {
                1 => {
                    let (b, d) = spdiags_extract(&args[0], None);
                    vec![b, col(d.into_iter().map(|k| k as f64).collect())]
                }
                2 => {
                    check(name, args, 2, 2, nargout, 1)?;
                    let d = int_list(name, &args[1])?;
                    vec![spdiags_extract(&args[0], Some(&d)).0]
                }
                3 => {
                    check(name, args, 3, 3, nargout, 1)?;
                    let d = int_list(name, &args[1])?;
                    vec![spdiags_replace(&args[0], &d, &args[2])?]
                }
                _ => {
                    check(name, args, 4, 4, nargout, 1)?;
                    let d = int_list(name, &args[1])?;
                    vec![spdiags_build(
                        &args[0],
                        &d,
                        uint(name, &args[2])?,
                        uint(name, &args[3])?,
                    )?]
                }
            }
        }
        "sprand" | "sprandn" => {
            check(name, args, 1, 3, nargout, 1)?;
            let normal = name == "sprandn";
            vec![match args.len() {
                1 => sprand_like(&args[0], normal),
                3 => sprand(
                    uint(name, &args[0])?,
                    uint(name, &args[1])?,
                    num(name, &args[2])?,
                    normal,
                )?,
                _ => return Err(invalid(name)),
            }]
        }
        "sprandsym" => {
            check(name, args, 1, 2, nargout, 1)?;
            vec![if args.len() == 1 {
                sprandsym_like(&args[0])?
            } else {
                sprandsym(uint(name, &args[0])?, num(name, &args[1])?)?
            }]
        }
        "spconvert" => {
            check(name, args, 1, 1, nargout, 1)?;
            vec![spconvert(&args[0])?]
        }
        "issparse" => {
            check(name, args, 1, 1, nargout, 1)?;
            vec![scalar(0.0)]
        }
        "nzmax" => {
            check(name, args, 1, 1, nargout, 1)?;
            vec![scalar(nnz(&args[0]) as f64)]
        }
        "spstats" => {
            check(name, args, 1, 1, nargout, 3)?;
            let (c, m, v) = spstats(&args[0]);
            vec![c, m, v]
        }
        "etree" => {
            check(name, args, 1, 2, nargout, 2)?;
            let column = match args.get(1) {
                None => false,
                Some(t) => match str_arg(t).as_deref() {
                    Some("sym") => false,
                    Some("col") => true,
                    _ => return Err(Error::new("etree: TYP must be one of \"sym\" or \"col\"")),
                },
            };
            let parent = etree(&args[0], column)?;
            let post = postorder(&parent);
            vec![to_row_1based(&parent), to_row_1based_plain(&post)]
        }
        "colperm" => {
            check(name, args, 1, 1, nargout, 1)?;
            vec![to_row_1based_plain(&colperm(&args[0]))]
        }
        "symrcm" => {
            check(name, args, 1, 1, nargout, 1)?;
            vec![to_row_1based_plain(&symrcm(&args[0])?)]
        }
        "amd" | "symamd" | "colamd" | "csymamd" | "ccolamd" => {
            check(name, args, 1, 3, nargout, 1)?;
            let cmember = match (name, args.get(2)) {
                ("csymamd" | "ccolamd", Some(c)) if !c.is_empty() => {
                    Some(c.iter().copied().collect::<Vec<f64>>())
                }
                ("csymamd" | "ccolamd", _) => None,
                (_, Some(_)) => return Err(invalid(name)),
                _ => None,
            };
            let p = if name.contains("col") {
                colamd(&args[0], cmember.as_deref())?
            } else {
                symamd(&args[0], cmember.as_deref())?
            };
            vec![to_row_1based_plain(&p)]
        }
        "dmperm" => {
            check(name, args, 1, 1, nargout, 1)?;
            let m = max_matching(&args[0]);
            vec![row(m
                .iter()
                .map(|r| r.map_or(0.0, |r| (r + 1) as f64))
                .collect())]
        }
        "sprank" => {
            check(name, args, 1, 1, nargout, 1)?;
            vec![scalar(sprank(&args[0]) as f64)]
        }
        "symbfact" => {
            check(name, args, 1, 2, nargout, 5)?;
            let typ = match args.get(1) {
                None => "sym".to_string(),
                Some(t) => {
                    str_arg(t).ok_or_else(|| Error::new("symbfact: TYP must be a string"))?
                }
            };
            let s = symbfact(&args[0], &typ)?;
            vec![
                col(s.count.iter().map(|&c| c as f64).collect()),
                scalar(s.height as f64),
                to_row_1based(&s.parent),
                to_row_1based_plain(&s.post),
                s.r,
            ]
        }
        "spaugment" => {
            check(name, args, 1, 2, nargout, 1)?;
            let c = args.get(1).map(|c| num(name, c)).transpose()?;
            vec![spaugment(&args[0], c)]
        }
        "normest" => {
            check(name, args, 1, 2, nargout, 2)?;
            let tol = opt(args, 1)
                .map(|t| num(name, t))
                .transpose()?
                .unwrap_or(1e-6);
            let (e, c) = normest(&args[0], tol);
            vec![scalar(e), scalar(c as f64)]
        }
        "normest1" => {
            check(name, args, 1, 2, nargout, 4)?;
            let (est, v, w) = normest1(&args[0]);
            vec![scalar(est), v, w, scalar(1.0)]
        }
        "condest" => {
            check(name, args, 1, 1, nargout, 2)?;
            let (c, v) = condest(&args[0])?;
            vec![scalar(c), v]
        }
        "eigs" => {
            check(name, args, 1, 3, nargout, 3)?;
            let a = &args[0];
            if let Some(b) = args.get(1) {
                if b.dim() == a.dim() && a.len() > 1 {
                    return Err(Error::new(
                        "eigs: generalized eigenvalue problems are not supported",
                    ));
                }
            }
            let k = opt(args, 1)
                .map(|k| uint(name, k))
                .transpose()?
                .unwrap_or(6);
            let (v, d) = match args.get(2) {
                None => eigs(a, k, "lm")?,
                Some(s) => match str_arg(s) {
                    Some(s) if s.len() > 1 => eigs(a, k, &s)?,
                    _ => eigs_sigma(a, k, num(name, s)?)?,
                },
            };
            if nargout <= 1 {
                vec![col((0..d.nrows()).map(|i| d[[i, i]]).collect())]
            } else {
                vec![v, d, scalar(0.0)]
            }
        }
        "svds" => {
            check(name, args, 1, 3, nargout, 4)?;
            let k = opt(args, 1)
                .map(|k| uint(name, k))
                .transpose()?
                .unwrap_or(6);
            let sigma = match args.get(2) {
                None => None,
                Some(s) => match str_arg(s).map(|s| s.to_ascii_lowercase()).as_deref() {
                    Some("l" | "largest") => None,
                    Some("s" | "smallest") => Some(0.0),
                    _ => Some(num(name, s)?),
                },
            };
            let (u, s, v) = svds(&args[0], k, sigma)?;
            if nargout <= 1 {
                vec![col((0..s.nrows()).map(|i| s[[i, i]]).collect())]
            } else {
                vec![u, s, v, scalar(0.0)]
            }
        }
        "pcg" | "pcr" | "gmres" | "bicg" | "bicgstab" | "cgs" | "qmr" | "tfqmr" => {
            let sol = run_solver(name, args, nargout)?;
            let all = vec![
                sol.x,
                scalar(f64::from(sol.flag)),
                scalar(sol.relres),
                row(sol.iter),
                col(sol.resvec),
            ];
            all.into_iter().take(nargout.max(1)).collect()
        }
        "ichol" => {
            check(name, args, 1, 1, nargout, 1)?;
            vec![ichol(&args[0])?]
        }
        "ilu" => {
            check(name, args, 1, 1, nargout, 3)?;
            let (l, u) = ilu(&args[0])?;
            if nargout <= 1 {
                vec![&l + &u - Matrix::eye(l.nrows())]
            } else {
                let p = Matrix::eye(l.nrows());
                vec![l, u, p]
            }
        }
        _ => return Ok(None),
    };
    let keep = nargout.max(1).min(out.len());
    Ok(Some(out.into_iter().take(keep).collect()))
}

// ---------------------------------------------------------------------------------------------
// Argument helpers
// ---------------------------------------------------------------------------------------------

fn invalid(name: &str) -> Error {
    Error::new(format!("Invalid call to {name}"))
}

fn check(
    name: &str,
    args: &[Matrix],
    min: usize,
    max: usize,
    nargout: usize,
    maxout: usize,
) -> Result<()> {
    if args.len() < min || args.len() > max {
        return Err(invalid(name));
    }
    if nargout > maxout {
        return Err(Error::new(format!(
            "{name}: function called with too many outputs"
        )));
    }
    Ok(())
}

fn num(name: &str, m: &Matrix) -> Result<f64> {
    if m.len() == 1 {
        Ok(m[[0, 0]])
    } else {
        Err(Error::new(format!("{name}: argument must be a scalar")))
    }
}

fn uint(name: &str, m: &Matrix) -> Result<usize> {
    let v = num(name, m)?;
    if v < 0.0 || v.fract() != 0.0 || !v.is_finite() {
        return Err(Error::new(format!(
            "{name}: dimensions must be non-negative integers"
        )));
    }
    Ok(v as usize)
}

fn int_list(name: &str, m: &Matrix) -> Result<Vec<i64>> {
    colmajor(m)
        .into_iter()
        .map(|v| {
            if v.fract() == 0.0 && v.is_finite() {
                Ok(v as i64)
            } else {
                Err(Error::new(format!(
                    "{name}: diagonal indices must be integers"
                )))
            }
        })
        .collect()
}

/// Optional argument; empty matrices (`[]`) request the default.
fn opt(args: &[Matrix], i: usize) -> Option<&Matrix> {
    args.get(i).filter(|m| !m.is_empty())
}

/// Interprets a row of character codes (how the interpreter passes strings) as text.
fn str_arg(m: &Matrix) -> Option<String> {
    if m.nrows() != 1
        || m.is_empty()
        || !m
            .iter()
            .all(|&c| c.fract() == 0.0 && (32.0..127.0).contains(&c))
    {
        return None;
    }
    Some(
        m.iter()
            .map(|&c| c as u8 as char)
            .collect::<String>()
            .to_ascii_lowercase(),
    )
}

fn size_args(name: &str, args: &[Matrix]) -> Result<(usize, usize)> {
    match args {
        [s] if s.len() == 2 => {
            let v = colmajor(s);
            Ok((uint(name, &scalar(v[0]))?, uint(name, &scalar(v[1]))?))
        }
        [m] => {
            let m = uint(name, m)?;
            Ok((m, m))
        }
        [m, n] => Ok((uint(name, m)?, uint(name, n)?)),
        _ => Err(invalid(name)),
    }
}

fn colmajor(m: &Matrix) -> Vec<f64> {
    m.t().iter().copied().collect()
}

fn to_row_1based(v: &[Option<usize>]) -> Matrix {
    row(v
        .iter()
        .map(|p| p.map_or(0.0, |p| (p + 1) as f64))
        .collect())
}

fn to_row_1based_plain(v: &[usize]) -> Matrix {
    row(v.iter().map(|&p| (p + 1) as f64).collect())
}

fn randn() -> f64 {
    let (u1, u2) = (1.0 - rand_f64(), rand_f64());
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

fn nnz(a: &Matrix) -> usize {
    a.iter().filter(|&&x| x != 0.0).count()
}

fn square(name: &str, a: &Matrix) -> Result<usize> {
    if a.nrows() != a.ncols() {
        return Err(Error::new(format!("{name}: A must be a square matrix")));
    }
    Ok(a.nrows())
}

// ---------------------------------------------------------------------------------------------
// Creation and manipulation
// ---------------------------------------------------------------------------------------------

/// Builds the `m x n` matrix `S` with `S(i(k), j(k)) = sv(k)` from 1-based triplets, the dense
/// equivalent of Octave's `sparse(i, j, sv[, m, n])`. Scalar `i`, `j` or `sv` are expanded to
/// the common length; duplicate positions are summed unless `unique` is set, in which case the
/// last value wins. Without `size` the result is `max(i) x max(j)`.
pub fn sparse(
    i: &Matrix,
    j: &Matrix,
    sv: &Matrix,
    size: Option<(usize, usize)>,
    unique: bool,
) -> Result<Matrix> {
    let (iv, jv, vv) = (colmajor(i), colmajor(j), colmajor(sv));
    let lens = [iv.len(), jv.len(), vv.len()];
    let len = lens.iter().copied().filter(|&l| l != 1).max().unwrap_or(1);
    if lens.iter().any(|&l| l != 1 && l != len) {
        return Err(Error::new("sparse: dimension mismatch"));
    }
    let at = |v: &[f64], k: usize| if v.len() == 1 { v[0] } else { v[k] };
    let mut entries = Vec::with_capacity(len);
    for k in 0..len {
        let (r, c) = (at(&iv, k), at(&jv, k));
        for (x, what) in [(r, "row"), (c, "column")] {
            if x < 1.0 || x.fract() != 0.0 || !x.is_finite() {
                return Err(Error::new(format!(
                    "sparse: {what} index {x} out of bound; value must be a positive integer"
                )));
            }
        }
        entries.push((r as usize - 1, c as usize - 1, at(&vv, k)));
    }
    let (m, n) = size.unwrap_or_else(|| {
        let m = entries.iter().map(|e| e.0 + 1).max().unwrap_or(0);
        let n = entries.iter().map(|e| e.1 + 1).max().unwrap_or(0);
        (m, n)
    });
    let mut s = Matrix::zeros((m, n));
    for (r, c, v) in entries {
        if r >= m {
            return Err(Error::new(format!(
                "sparse: row index {} out of bound {m}",
                r + 1
            )));
        }
        if c >= n {
            return Err(Error::new(format!(
                "sparse: column index {} out of bound {n}",
                c + 1
            )));
        }
        if unique {
            s[[r, c]] = v;
        } else {
            s[[r, c]] += v;
        }
    }
    Ok(s)
}

/// Replaces every nonzero entry by `1`, keeping the sparsity pattern (`spones`).
pub fn spones(a: &Matrix) -> Matrix {
    a.mapv(|x| if x != 0.0 { 1.0 } else { 0.0 })
}

/// Row of `B` that stores element `(i, j)` of diagonal `j - i` of an `m x n` matrix, following
/// the MATLAB-compatible alignment: column-aligned (`j`) when `m >= n`, row-aligned (`i`) otherwise.
fn diag_slot(m: usize, n: usize, i: usize, j: usize) -> usize {
    if m >= n { j } else { i }
}

/// Extracts diagonals into the columns of `B` (`B = spdiags(A, d)`, or `[B, d] = spdiags(A)`
/// when `d` is `None`, in which case `d` lists every diagonal holding a nonzero, ascending).
/// Diagonal `k` contains the elements `A(i, j)` with `j - i = k`. `B` has `min(m, n)` rows;
/// element `A(i, j)` is stored in row `j` of `B` when `m >= n` and in row `i` otherwise.
pub fn spdiags_extract(a: &Matrix, d: Option<&[i64]>) -> (Matrix, Vec<i64>) {
    let (m, n) = a.dim();
    let d: Vec<i64> = match d {
        Some(d) => d.to_vec(),
        None => {
            let set: BTreeSet<i64> = a
                .indexed_iter()
                .filter(|(_, v)| **v != 0.0)
                .map(|((i, j), _)| j as i64 - i as i64)
                .collect();
            set.into_iter().collect()
        }
    };
    let mut b = Matrix::zeros((m.min(n), d.len()));
    for (k, &dk) in d.iter().enumerate() {
        for i in 0..m {
            let j = i as i64 + dk;
            if j >= 0 && (j as usize) < n {
                b[[diag_slot(m, n, i, j as usize), k]] = a[[i, j as usize]];
            }
        }
    }
    (b, d)
}

fn spdiags_place(target: &mut Matrix, v: &Matrix, d: &[i64]) -> Result<()> {
    let (m, n) = target.dim();
    let v = if d.len() == 1 && v.nrows() == 1 {
        v.t().to_owned()
    } else {
        v.clone()
    };
    if v.ncols() != d.len() {
        return Err(Error::new(
            "spdiags: number of columns of V must match the number of diagonals D",
        ));
    }
    for (k, &dk) in d.iter().enumerate() {
        for r in 0..v.nrows() {
            let (i, j) = if m >= n {
                (r as i64 - dk, r as i64)
            } else {
                (r as i64, r as i64 + dk)
            };
            if i >= 0 && j >= 0 && (i as usize) < m && (j as usize) < n {
                target[[i as usize, j as usize]] += v[[r, k]];
            }
        }
    }
    Ok(())
}

/// Builds the `m x n` matrix whose diagonal `d(k)` is taken from column `k` of `v`
/// (`A = spdiags(v, d, m, n)`). With `m >= n` element `A(j - d(k), j)` comes from `v(j, k)`;
/// otherwise `A(i, i + d(k))` comes from `v(i, k)`. Values falling outside the matrix are ignored
/// and repeated diagonals are summed, as with `sparse`.
pub fn spdiags_build(v: &Matrix, d: &[i64], m: usize, n: usize) -> Result<Matrix> {
    let mut a = Matrix::zeros((m, n));
    spdiags_place(&mut a, v, d)?;
    Ok(a)
}

/// Replaces the diagonals `d` of `a` with the columns of `v` (`A = spdiags(v, d, A)`), using the
/// same alignment as [`spdiags_build`].
pub fn spdiags_replace(v: &Matrix, d: &[i64], a: &Matrix) -> Result<Matrix> {
    let mut out = a.clone();
    let (m, n) = a.dim();
    for &dk in d {
        for i in 0..m {
            let j = i as i64 + dk;
            if j >= 0 && (j as usize) < n {
                out[[i, j as usize]] = 0.0;
            }
        }
    }
    spdiags_place(&mut out, v, d)?;
    Ok(out)
}

/// Chooses `k` distinct indices from `0..total` with a partial Fisher-Yates shuffle.
fn choose(total: usize, k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..total).collect();
    for t in 0..k.min(total) {
        let r = t + ((rand_f64() * (total - t) as f64) as usize).min(total - t - 1);
        idx.swap(t, r);
    }
    idx.truncate(k.min(total));
    idx
}

/// Random `m x n` matrix with `round(density * m * n)` nonzeros at random positions, uniform on
/// `[0, 1)` (`sprand`) or standard normal (`sprandn`, when `normal` is set).
pub fn sprand(m: usize, n: usize, density: f64, normal: bool) -> Result<Matrix> {
    if !(0.0..=1.0).contains(&density) {
        return Err(Error::new("sprand: density D must be between 0 and 1"));
    }
    let total = m * n;
    let k = (density * total as f64).round() as usize;
    let mut a = Matrix::zeros((m, n));
    for p in choose(total, k) {
        a[[p % m, p / m]] = if normal { randn() } else { rand_f64() };
    }
    Ok(a)
}

/// Random matrix with the nonzero pattern of `s` (`sprand(S)` / `sprandn(S)`).
pub fn sprand_like(s: &Matrix, normal: bool) -> Matrix {
    s.mapv(|x| {
        if x == 0.0 {
            0.0
        } else if normal {
            randn()
        } else {
            rand_f64()
        }
    })
}

/// Random symmetric `n x n` matrix with standard normal entries, picking
/// `round(density * n (n + 1) / 2)` positions of the lower triangle and mirroring them, so the
/// overall density is approximately `density` (`sprandsym(n, d)`).
pub fn sprandsym(n: usize, density: f64) -> Result<Matrix> {
    if !(0.0..=1.0).contains(&density) {
        return Err(Error::new("sprandsym: density D must be between 0 and 1"));
    }
    let lower: Vec<(usize, usize)> = (0..n).flat_map(|j| (j..n).map(move |i| (i, j))).collect();
    let k = (density * lower.len() as f64).round() as usize;
    let mut a = Matrix::zeros((n, n));
    for p in choose(lower.len(), k) {
        let (i, j) = lower[p];
        let v = randn();
        a[[i, j]] = v;
        a[[j, i]] = v;
    }
    Ok(a)
}

/// Random symmetric matrix with the pattern of `tril(S)` mirrored (`sprandsym(S)`).
pub fn sprandsym_like(s: &Matrix) -> Result<Matrix> {
    let n = square("sprandsym", s)?;
    let mut a = Matrix::zeros((n, n));
    for j in 0..n {
        for i in j..n {
            if s[[i, j]] != 0.0 {
                let v = randn();
                a[[i, j]] = v;
                a[[j, i]] = v;
            }
        }
    }
    Ok(a)
}

/// Converts a `[i, j, v]` (or `[i, j, re, im]`) triplet table into a matrix, summing duplicates
/// (`spconvert`). Rows with zero values may be used to fix the final size.
pub fn spconvert(m: &Matrix) -> Result<Matrix> {
    if m.ncols() != 3 && m.ncols() != 4 {
        return Err(Error::new(
            "spconvert: argument must be sparse or real matrix with 3 or 4 columns",
        ));
    }
    if m.ncols() == 4 && m.column(3).iter().any(|&x| x != 0.0) {
        return Err(Error::new("spconvert: complex values are not supported"));
    }
    let c = |k: usize| col(m.column(k).to_vec());
    sparse(&c(0), &c(1), &c(2), None, false)
}

/// Per-column statistics over the nonzero entries (`[count, mean, var] = spstats(S)`):
/// `count` is the number of nonzeros, `mean = sum / count` and
/// `var = sum((s - mean)^2) / (count - 1)` over the nonzeros, all as row vectors.
pub fn spstats(s: &Matrix) -> (Matrix, Matrix, Matrix) {
    let n = s.ncols();
    let mut count = vec![0.0; n];
    let mut mean = vec![0.0; n];
    let mut var = vec![0.0; n];
    for j in 0..n {
        let nz: Vec<f64> = s.column(j).iter().copied().filter(|&x| x != 0.0).collect();
        let c = nz.len() as f64;
        let mu = s.column(j).sum() / c;
        count[j] = c;
        mean[j] = mu;
        var[j] = nz.iter().map(|x| (x - mu) * (x - mu)).sum::<f64>() / (c - 1.0);
    }
    (row(count), row(mean), row(var))
}

// ---------------------------------------------------------------------------------------------
// Graph structure and orderings
// ---------------------------------------------------------------------------------------------

/// Adjacency sets of the graph of `A + A'` (diagonal excluded).
fn sym_graph(a: &Matrix) -> Vec<BTreeSet<usize>> {
    let n = a.nrows();
    let mut g = vec![BTreeSet::new(); n];
    for ((i, j), &v) in a.indexed_iter() {
        if v != 0.0 && i != j {
            g[i].insert(j);
            g[j].insert(i);
        }
    }
    g
}

/// Adjacency sets of the column-intersection graph, the pattern of `A' * A`.
fn ata_graph(a: &Matrix) -> Vec<BTreeSet<usize>> {
    let n = a.ncols();
    let mut g = vec![BTreeSet::new(); n];
    for r in a.rows() {
        let nz: Vec<usize> = r
            .iter()
            .enumerate()
            .filter(|(_, v)| **v != 0.0)
            .map(|(j, _)| j)
            .collect();
        for &p in &nz {
            for &q in &nz {
                if p != q {
                    g[p].insert(q);
                }
            }
        }
    }
    g
}

/// Liu's elimination tree algorithm with path compression; `upper(j)` yields the rows `i < j`
/// of the structurally nonzero entries of column `j` of the upper triangle.
fn etree_from(n: usize, upper: impl Fn(usize) -> Vec<usize>) -> Vec<Option<usize>> {
    let mut parent = vec![None; n];
    let mut ancestor: Vec<Option<usize>> = vec![None; n];
    for j in 0..n {
        for mut i in upper(j) {
            while i < j {
                let next = ancestor[i];
                ancestor[i] = Some(j);
                match next {
                    None => {
                        parent[i] = Some(j);
                        break;
                    }
                    Some(nx) => i = nx,
                }
            }
        }
    }
    parent
}

/// Elimination tree (0-based parent per node, `None` for roots). With `column == false` the
/// matrix is assumed symmetric and its upper triangle is used (`etree(S)`); with `column` set the
/// column elimination tree of `S' * S` is returned (`etree(S, "col")`). Node `j`'s parent is the
/// row index of the first off-diagonal nonzero in column `j` of the Cholesky factor `L`.
pub fn etree(a: &Matrix, column: bool) -> Result<Vec<Option<usize>>> {
    if column {
        let g = ata_graph(a);
        Ok(etree_from(a.ncols(), |j| {
            g[j].range(..j).copied().collect()
        }))
    } else {
        let n = square("etree", a)?;
        Ok(etree_from(n, |j| {
            (0..j).filter(|&i| a[[i, j]] != 0.0).collect()
        }))
    }
}

/// Depth-first postorder of a forest given by parent pointers (children and roots visited in
/// increasing order).
pub fn postorder(parent: &[Option<usize>]) -> Vec<usize> {
    let n = parent.len();
    let mut children = vec![Vec::new(); n];
    let mut roots = Vec::new();
    for (v, p) in parent.iter().enumerate() {
        match p {
            Some(p) => children[*p].push(v),
            None => roots.push(v),
        }
    }
    let mut post = Vec::with_capacity(n);
    for r in roots {
        let mut stack = vec![(r, 0usize)];
        while let Some((v, k)) = stack.pop() {
            if k < children[v].len() {
                stack.push((v, k + 1));
                stack.push((children[v][k], 0));
            } else {
                post.push(v);
            }
        }
    }
    post
}

/// Column permutation ordering columns by increasing nonzero count (stable), `colperm`.
pub fn colperm(a: &Matrix) -> Vec<usize> {
    let counts: Vec<usize> = a
        .columns()
        .into_iter()
        .map(|c| c.iter().filter(|&&x| x != 0.0).count())
        .collect();
    let mut p: Vec<usize> = (0..a.ncols()).collect();
    p.sort_by_key(|&j| counts[j]);
    p
}

fn bfs_levels(g: &[BTreeSet<usize>], start: usize, allowed: &[bool]) -> Vec<Vec<usize>> {
    let mut seen = vec![false; g.len()];
    seen[start] = true;
    let mut levels = vec![vec![start]];
    loop {
        let mut next = Vec::new();
        for &v in levels.last().unwrap() {
            for &w in &g[v] {
                if allowed[w] && !seen[w] {
                    seen[w] = true;
                    next.push(w);
                }
            }
        }
        if next.is_empty() {
            return levels;
        }
        levels.push(next);
    }
}

/// Reverse Cuthill-McKee ordering of the graph of `A + A'` (`symrcm`). Each connected component
/// is traversed breadth-first from a pseudo-peripheral node, visiting neighbours by increasing
/// degree; reversing the visit order tends to concentrate nonzeros near the diagonal (small
/// bandwidth/profile).
pub fn symrcm(a: &Matrix) -> Result<Vec<usize>> {
    let n = square("symrcm", a)?;
    let g = sym_graph(a);
    let deg: Vec<usize> = g.iter().map(BTreeSet::len).collect();
    let mut visited = vec![false; n];
    let mut order = Vec::with_capacity(n);
    while order.len() < n {
        let allowed: Vec<bool> = visited.iter().map(|v| !v).collect();
        let mut start = (0..n)
            .filter(|&v| !visited[v])
            .min_by_key(|&v| (deg[v], v))
            .unwrap();
        let mut ecc = bfs_levels(&g, start, &allowed).len();
        loop {
            let levels = bfs_levels(&g, start, &allowed);
            let cand = *levels
                .last()
                .unwrap()
                .iter()
                .min_by_key(|&&v| (deg[v], v))
                .unwrap();
            let e = bfs_levels(&g, cand, &allowed).len();
            if e > ecc {
                ecc = e;
                start = cand;
            } else {
                break;
            }
        }
        visited[start] = true;
        let mut queue = VecDeque::from([start]);
        while let Some(v) = queue.pop_front() {
            order.push(v);
            let mut nb: Vec<usize> = g[v].iter().copied().filter(|&w| !visited[w]).collect();
            nb.sort_by_key(|&w| (deg[w], w));
            for w in nb {
                visited[w] = true;
                queue.push_back(w);
            }
        }
    }
    order.reverse();
    Ok(order)
}

/// Greedy minimum-degree elimination on an explicit elimination graph: repeatedly eliminates the
/// node of least current degree (ties by constraint set, then index), turning its neighbourhood
/// into a clique to model fill-in.
fn min_degree(mut g: Vec<BTreeSet<usize>>, cmember: Option<&[f64]>) -> Vec<usize> {
    let n = g.len();
    let mut done = vec![false; n];
    let mut order = Vec::with_capacity(n);
    for _ in 0..n {
        let key = |v: usize, g: &[BTreeSet<usize>]| {
            let c = cmember.and_then(|c| c.get(v)).copied().unwrap_or(0.0);
            (c, g[v].len(), v)
        };
        let v = (0..n)
            .filter(|&v| !done[v])
            .min_by(|&a, &b| {
                key(a, &g)
                    .partial_cmp(&key(b, &g))
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap();
        done[v] = true;
        order.push(v);
        let nb: Vec<usize> = std::mem::take(&mut g[v]).into_iter().collect();
        for &p in &nb {
            g[p].remove(&v);
            for &q in &nb {
                if p != q {
                    g[p].insert(q);
                }
            }
        }
    }
    order
}

/// Fill-reducing symmetric ordering of `A + A'` (`amd`, `symamd`, `csymamd`). This is a
/// heuristic exact minimum-degree permutation, not SuiteSparse's approximate-degree algorithm,
/// so permutations may differ from Octave's while serving the same purpose. With `cmember`
/// (`csymamd`), nodes in lower-numbered constraint sets are ordered first.
pub fn symamd(a: &Matrix, cmember: Option<&[f64]>) -> Result<Vec<usize>> {
    square("amd", a)?;
    Ok(min_degree(sym_graph(a), cmember))
}

/// Fill-reducing column ordering via minimum degree on the pattern of `A' * A` (`colamd`,
/// `ccolamd`); a heuristic permutation, see [`symamd`].
pub fn colamd(a: &Matrix, cmember: Option<&[f64]>) -> Result<Vec<usize>> {
    Ok(min_degree(ata_graph(a), cmember))
}

/// Maximum bipartite matching between rows and columns of the nonzero pattern (Kuhn's
/// augmenting paths). Entry `j` is the 0-based row matched to column `j`, if any.
pub fn max_matching(a: &Matrix) -> Vec<Option<usize>> {
    let (m, n) = a.dim();
    let cols: Vec<Vec<usize>> = (0..n)
        .map(|j| (0..m).filter(|&i| a[[i, j]] != 0.0).collect())
        .collect();
    let mut row_of_col: Vec<Option<usize>> = vec![None; n];
    let mut col_of_row: Vec<Option<usize>> = vec![None; m];
    fn augment(
        j: usize,
        cols: &[Vec<usize>],
        seen: &mut [bool],
        row_of_col: &mut [Option<usize>],
        col_of_row: &mut [Option<usize>],
    ) -> bool {
        for &i in &cols[j] {
            if seen[i] {
                continue;
            }
            seen[i] = true;
            if col_of_row[i].is_none_or(|k| augment(k, cols, seen, row_of_col, col_of_row)) {
                col_of_row[i] = Some(j);
                row_of_col[j] = Some(i);
                return true;
            }
        }
        false
    }
    for j in 0..n {
        let mut seen = vec![false; m];
        augment(j, &cols, &mut seen, &mut row_of_col, &mut col_of_row);
    }
    row_of_col
}

/// Structural rank: the size of a maximum matching of the nonzero pattern (`sprank`). It is an
/// upper bound on the numerical rank.
pub fn sprank(a: &Matrix) -> usize {
    max_matching(a).iter().filter(|r| r.is_some()).count()
}

/// Symbolic Cholesky analysis returned by [`symbfact`].
#[derive(Debug, Clone)]
pub struct SymbolicFactor {
    /// Nonzeros per row of `R` (per column of `L = R'`).
    pub count: Vec<usize>,
    /// Height of the elimination tree (nodes on the longest root path).
    pub height: usize,
    /// Elimination tree parents (0-based, `None` for roots).
    pub parent: Vec<Option<usize>>,
    /// Postorder of the elimination tree.
    pub post: Vec<usize>,
    /// 0/1 upper-triangular pattern of the Cholesky factor `R`.
    pub r: Matrix,
}

/// Symbolic Cholesky factorization (`symbfact(S, typ)`): simulates elimination on the pattern of
/// `triu(S)` ("sym"), `tril(S)'` ("lo"), `S'*S` ("col") or `S*S'` ("row"), filling in a clique on
/// the remaining neighbours of every eliminated node, without any numerical work.
pub fn symbfact(s: &Matrix, typ: &str) -> Result<SymbolicFactor> {
    let g = match typ {
        "sym" | "lo" => {
            let n = square("symbfact", s)?;
            let mut g = vec![BTreeSet::new(); n];
            for i in 0..n {
                for j in i + 1..n {
                    let v = if typ == "sym" { s[[i, j]] } else { s[[j, i]] };
                    if v != 0.0 {
                        g[i].insert(j);
                        g[j].insert(i);
                    }
                }
            }
            g
        }
        "col" => ata_graph(s),
        "row" => ata_graph(&s.t().to_owned()),
        _ => return Err(Error::new("symbfact: unrecognized TYP")),
    };
    let n = g.len();
    let mut fill = g;
    let mut r = Matrix::zeros((n, n));
    for k in 0..n {
        r[[k, k]] = 1.0;
        let higher: Vec<usize> = fill[k].range(k + 1..).copied().collect();
        for &i in &higher {
            r[[k, i]] = 1.0;
            for &j in &higher {
                if i != j {
                    fill[i].insert(j);
                }
            }
        }
    }
    let parent = etree_from(n, |j| (0..j).filter(|&i| r[[i, j]] != 0.0).collect());
    let mut depth = vec![0usize; n];
    for v in (0..n).rev() {
        depth[v] = parent[v].map_or(1, |p| depth[p] + 1);
    }
    Ok(SymbolicFactor {
        count: (0..n)
            .map(|k| r.row(k).iter().filter(|&&x| x != 0.0).count())
            .collect(),
        height: depth.iter().copied().max().unwrap_or(0),
        post: postorder(&parent),
        parent,
        r,
    })
}

/// Augmented system matrix `[c*I, A; A', 0]` (`spaugment`), whose solution with right-hand side
/// `[b; 0]` gives the least-squares solution of `A x = b` and the scaled residual `r/c`.
/// `c` defaults to `max(abs(A(:))) / 1000`.
pub fn spaugment(a: &Matrix, c: Option<f64>) -> Matrix {
    let (m, n) = a.dim();
    let c = c.unwrap_or_else(|| a.iter().fold(0.0f64, |acc, x| acc.max(x.abs())) / 1000.0);
    Matrix::from_shape_fn((m + n, m + n), |(i, j)| match (i < m, j < m) {
        (true, true) => {
            if i == j {
                c
            } else {
                0.0
            }
        }
        (true, false) => a[[i, j - m]],
        (false, true) => a[[j, i - m]],
        (false, false) => 0.0,
    })
}

// ---------------------------------------------------------------------------------------------
// Linear algebra
// ---------------------------------------------------------------------------------------------

fn dot(a: &Matrix, b: &Matrix) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn nrm(a: &Matrix) -> f64 {
    dot(a, a).sqrt()
}

fn norm1(a: &Matrix) -> (f64, usize) {
    (0..a.ncols())
        .map(|j| (a.column(j).iter().map(|x| x.abs()).sum::<f64>(), j))
        .fold((0.0, 0), |best, c| if c.0 > best.0 { c } else { best })
}

/// Estimates the 2-norm (largest singular value) of `a` by power iteration on `A'A`
/// (`[n, c] = normest(A, tol)`): `x <- A'(A x) / |A'(A x)|`, with estimate `|A'Ax| / |Ax|`,
/// until successive estimates agree to relative tolerance `tol`. Returns the estimate and the
/// number of iterations.
pub fn normest(a: &Matrix, tol: f64) -> (f64, usize) {
    let mut x = col((0..a.ncols())
        .map(|j| a.column(j).iter().map(|v| v.abs()).sum())
        .collect());
    let mut e = nrm(&x);
    if e == 0.0 {
        return (0.0, 0);
    }
    x /= e;
    let (mut e0, mut c) = (0.0, 0);
    while (e - e0).abs() > tol * e && c < 1000 {
        e0 = e;
        let mut ax = a.dot(&x);
        if nrm(&ax) == 0.0 {
            ax = Matrix::from_shape_fn(ax.dim(), |_| rand_f64());
        }
        x = a.t().dot(&ax);
        let nx = nrm(&x);
        e = nx / nrm(&ax);
        if nx == 0.0 {
            break;
        }
        x /= nx;
        c += 1;
    }
    (e, c)
}

/// 1-norm of `a`, the maximum absolute column sum (`normest1`). Dense storage makes the exact
/// value cheap, so it is returned instead of Higham's block estimate, together with the unit
/// vector `v` selecting the maximizing column and `w = A*v` (so `norm(w, 1) = norm(A, 1)`).
pub fn normest1(a: &Matrix) -> (f64, Matrix, Matrix) {
    let (est, j) = norm1(a);
    let mut v = Matrix::zeros((a.ncols(), 1));
    if a.ncols() > 0 {
        v[[j, 0]] = 1.0;
    }
    let w = a.dot(&v);
    (est, v, w)
}

/// 1-norm condition number `norm(A, 1) * norm(inv(A), 1)` (`condest`), computed exactly from the
/// dense inverse; `Inf` for singular matrices. Also returns `v` with `norm(v, 1) = 1` and
/// `norm(A*v, 1) = norm(A, 1) / c`, an approximate null vector when `c` is large.
pub fn condest(a: &Matrix) -> Result<(f64, Matrix)> {
    let n = square("condest", a)?;
    let fact = match LuFactor::new(a) {
        Some(f) => f,
        None => {
            let mut v = Matrix::zeros((n, 1));
            if n > 0 {
                v[[0, 0]] = 1.0;
            }
            return Ok((f64::INFINITY, v));
        }
    };
    let inv = fact.solve(&Matrix::eye(n), false);
    let (ninv, j) = norm1(&inv);
    let v = inv.column(j).to_owned().insert_axis(ndarray::Axis(1)) / ninv;
    Ok((norm1(a).0 * ninv, v))
}

#[derive(Clone, Copy)]
enum Target {
    LargestMag,
    SmallestMag,
    LargestAlg,
    SmallestAlg,
    BothEnds,
    Shift(f64),
}

/// Returns the `k` eigenpairs of square `a` selected by `sigma` (`[V, D] = eigs(A, k, sigma)`):
/// "lm" largest magnitude (default), "sm" smallest magnitude, "la"/"lr" largest algebraic,
/// "sa"/"sr" smallest algebraic, "be" both ends. Computed from the full dense eigen
/// decomposition (instead of ARPACK's implicitly restarted Lanczos/Arnoldi); eigenvalues are
/// ordered best match first, eigenvectors normalized to unit 2-norm. Complex selected eigenvalues
/// are not supported.
pub fn eigs(a: &Matrix, k: usize, sigma: &str) -> Result<(Matrix, Matrix)> {
    let t = match sigma.to_ascii_lowercase().as_str() {
        "lm" => Target::LargestMag,
        "sm" => Target::SmallestMag,
        "la" | "lr" => Target::LargestAlg,
        "sa" | "sr" => Target::SmallestAlg,
        "be" => Target::BothEnds,
        _ => {
            return Err(Error::new(format!(
                "eigs: unrecognized SIGMA value \"{sigma}\""
            )));
        }
    };
    eigs_impl(a, k, t)
}

/// Returns the `k` eigenpairs of `a` whose eigenvalues are closest to the shift `sigma`
/// (`eigs(A, k, sigma)` with numeric sigma, i.e. shift-and-invert targeting), ordered by
/// increasing distance `|lambda - sigma|`.
pub fn eigs_sigma(a: &Matrix, k: usize, sigma: f64) -> Result<(Matrix, Matrix)> {
    eigs_impl(a, k, Target::Shift(sigma))
}

fn eigs_impl(a: &Matrix, k: usize, t: Target) -> Result<(Matrix, Matrix)> {
    let n = square("eigs", a)?;
    let k = k.min(n);
    let (vecs, d) = decomp::eig(&CMatrix::from_real(a.clone()))?;
    let scale = a.iter().fold(1.0f64, |m, x| m.max(x.abs()));
    let vals: Vec<(f64, f64)> = (0..n).map(|i| (d.re[[i, i]], d.im[[i, i]])).collect();
    let mut idx: Vec<usize> = (0..n).collect();
    let key = |i: usize| -> f64 {
        let (re, im) = vals[i];
        match t {
            Target::LargestMag => -re.hypot(im),
            Target::SmallestMag => re.hypot(im),
            Target::LargestAlg => -re,
            Target::SmallestAlg | Target::BothEnds => re,
            Target::Shift(s) => (re - s).hypot(im),
        }
    };
    idx.sort_by(|&p, &q| key(p).total_cmp(&key(q)).then(p.cmp(&q)));
    let chosen: Vec<usize> = match t {
        Target::BothEnds => {
            let lo = k / 2;
            let mut c: Vec<usize> = idx[n - (k - lo)..].iter().rev().copied().collect();
            c.extend(idx[..lo].iter().rev());
            c
        }
        _ => idx[..k].to_vec(),
    };
    let symmetric = (0..n).all(|i| (0..n).all(|j| (a[[i, j]] - a[[j, i]]).abs() <= 1e-12 * scale));
    let mut v = Matrix::zeros((n, k));
    let mut dd = Matrix::zeros((k, k));
    for (c, &i) in chosen.iter().enumerate() {
        if vals[i].1.abs() > 1e-10 * scale {
            return Err(Error::new("eigs: complex eigenvalues are not supported"));
        }
        dd[[c, c]] = vals[i].0;
        // Rotate the eigenvector so its dominant component is real, then drop the imaginary part.
        let p = (0..n).max_by(|&p, &q| {
            vecs.re[[p, i]]
                .hypot(vecs.im[[p, i]])
                .total_cmp(&vecs.re[[q, i]].hypot(vecs.im[[q, i]]))
        });
        let (pr, pi) = p.map_or((1.0, 0.0), |p| (vecs.re[[p, i]], vecs.im[[p, i]]));
        let ph = pr.hypot(pi).max(f64::MIN_POSITIVE);
        let mut x = col((0..n)
            .map(|r| (vecs.re[[r, i]] * pr + vecs.im[[r, i]] * pi) / ph)
            .collect());
        if symmetric {
            for prev in 0..c {
                if (dd[[prev, prev]] - vals[i].0).abs() <= 1e-10 * scale {
                    let q = v.column(prev).to_owned().insert_axis(ndarray::Axis(1));
                    let h = dot(&x, &q);
                    x.scaled_add(-h, &q);
                }
            }
        }
        let nx = nrm(&x);
        if nx > 0.0 {
            x /= nx;
        }
        v.column_mut(c).assign(&x.column(0));
    }
    Ok((v, dd))
}

/// Returns `k` singular triplets `A = U S V'` (`[U, S, V] = svds(A, k, sigma)`) from the full
/// dense SVD: the largest singular values in descending order when `sigma` is `None`, otherwise
/// those closest to `sigma` (`Some(0.0)` gives the smallest), by increasing distance.
pub fn svds(a: &Matrix, k: usize, sigma: Option<f64>) -> Result<(Matrix, Matrix, Matrix)> {
    let (m, n) = a.dim();
    let r = m.min(n);
    let k = k.min(r);
    if r == 0 {
        return Ok((
            Matrix::zeros((m, 0)),
            Matrix::zeros((0, 0)),
            Matrix::zeros((n, 0)),
        ));
    }
    let (u, s, v) = decomp::svd(&CMatrix::from_real(a.clone()), true)?;
    let mut idx: Vec<usize> = (0..r).collect();
    if let Some(sg) = sigma {
        idx.sort_by(|&p, &q| {
            (s.re[[p, p]] - sg)
                .abs()
                .total_cmp(&(s.re[[q, q]] - sg).abs())
                .then(q.cmp(&p))
        });
    }
    idx.truncate(k);
    let pick = |x: &Matrix| Matrix::from_shape_fn((x.nrows(), k), |(i, c)| x[[i, idx[c]]]);
    let sd = Matrix::from_shape_fn(
        (k, k),
        |(i, j)| if i == j { s.re[[idx[i], idx[i]]] } else { 0.0 },
    );
    Ok((pick(&u.re), sd, pick(&v.re)))
}

// ---------------------------------------------------------------------------------------------
// Incomplete factorizations
// ---------------------------------------------------------------------------------------------

/// Incomplete Cholesky factorization with zero fill, IC(0) (`L = ichol(A)`): a lower-triangular
/// `L` restricted to the nonzero pattern of `tril(A)` such that `L*L'` matches `A` on that
/// pattern. For matrices whose exact factor has no fill (e.g. tridiagonal) this is the exact
/// Cholesky factor. Only `tril(A)` is referenced.
pub fn ichol(a: &Matrix) -> Result<Matrix> {
    let n = square("ichol", a)?;
    let mut l = Matrix::from_shape_fn((n, n), |(i, j)| if i >= j { a[[i, j]] } else { 0.0 });
    let pattern = l.mapv(|x| x != 0.0);
    for k in 0..n {
        if l[[k, k]] <= 0.0 {
            return Err(Error::new("ichol: negative pivot encountered"));
        }
        let d = l[[k, k]].sqrt();
        l[[k, k]] = d;
        for i in k + 1..n {
            if pattern[[i, k]] {
                l[[i, k]] /= d;
            }
        }
        for j in k + 1..n {
            if l[[j, k]] == 0.0 {
                continue;
            }
            for i in j..n {
                if pattern[[i, j]] {
                    l[[i, j]] -= l[[i, k]] * l[[j, k]];
                }
            }
        }
    }
    Ok(l)
}

/// Incomplete LU factorization with zero fill, ILU(0) (`[L, U] = ilu(A)`): unit lower `L` and
/// upper `U` restricted to the nonzero pattern of `A` such that `L*U` agrees with `A` on that
/// pattern (Gaussian elimination discarding fill). Exact for matrices without fill such as
/// tridiagonal ones.
pub fn ilu(a: &Matrix) -> Result<(Matrix, Matrix)> {
    let n = square("ilu", a)?;
    let mut w = a.clone();
    let pattern = a.mapv(|x| x != 0.0);
    for i in 1..n {
        for k in 0..i {
            if !pattern[[i, k]] {
                continue;
            }
            if w[[k, k]] == 0.0 {
                return Err(Error::new("ilu: encountered a pivot equal to 0"));
            }
            w[[i, k]] /= w[[k, k]];
            for j in k + 1..n {
                if pattern[[i, j]] {
                    w[[i, j]] -= w[[i, k]] * w[[k, j]];
                }
            }
        }
    }
    if (0..n).any(|i| w[[i, i]] == 0.0) {
        return Err(Error::new("ilu: encountered a pivot equal to 0"));
    }
    let l = Matrix::from_shape_fn((n, n), |(i, j)| {
        if i == j {
            1.0
        } else if i > j {
            w[[i, j]]
        } else {
            0.0
        }
    });
    let u = Matrix::from_shape_fn((n, n), |(i, j)| if i <= j { w[[i, j]] } else { 0.0 });
    Ok((l, u))
}

// ---------------------------------------------------------------------------------------------
// Iterative solvers
// ---------------------------------------------------------------------------------------------

/// Outcome of an iterative solver, mirroring Octave's `[x, flag, relres, iter, resvec]`.
#[derive(Debug, Clone)]
pub struct IterSolution {
    /// Computed approximation to the solution (last iterate).
    pub x: Matrix,
    /// 0 converged, 1 maximum iterations reached, 2 preconditioner singular/not positive
    /// definite, 3 stagnation, 4 breakdown (or `A` not positive definite for `pcg`).
    pub flag: u8,
    /// Relative residual `norm(b - A*x) / norm(b)` (preconditioned for `gmres`).
    pub relres: f64,
    /// Iteration count; half steps (`.5`) for `bicgstab`/`tfqmr`, `[outer, inner]` for `gmres`.
    pub iter: Vec<f64>,
    /// Residual norms, starting with the initial residual.
    pub resvec: Vec<f64>,
}

impl IterSolution {
    fn zero(n: usize) -> Self {
        IterSolution {
            x: Matrix::zeros((n, 1)),
            flag: 0,
            relres: 0.0,
            iter: vec![0.0],
            resvec: vec![0.0],
        }
    }
}

fn start(x0: Option<&Matrix>, n: usize) -> Matrix {
    x0.map_or_else(
        || Matrix::zeros((n, 1)),
        |x| col(x.iter().copied().collect()),
    )
}

fn finish<A: FnMut(&Matrix) -> Result<Matrix>>(
    a: &mut A,
    b: &Matrix,
    x: Matrix,
    flag: u8,
    iter: f64,
    resvec: Vec<f64>,
) -> Result<IterSolution> {
    let relres = nrm(&(b - &a(&x)?)) / nrm(b);
    Ok(IterSolution {
        x,
        flag,
        relres,
        iter: vec![iter],
        resvec,
    })
}

/// Preconditioned conjugate gradient method (`pcg`) for symmetric positive definite `A` and
/// preconditioner `M`. Each step minimizes the `A`-norm of the error over the growing Krylov
/// subspace `x0 + span{z0, (M^-1 A) z0, ...}`, using `M`-conjugate search directions
/// `p_k = z_k + beta_k p_{k-1}` with `z = M\r`. `a` computes `A*x`, `m` computes `M\x`.
/// Stops when `norm(r)/norm(b) <= tol` or after `maxit` iterations.
pub fn pcg_op<A, M>(
    mut a: A,
    mut m: M,
    b: &Matrix,
    x0: Option<&Matrix>,
    tol: f64,
    maxit: usize,
) -> Result<IterSolution>
where
    A: FnMut(&Matrix) -> Result<Matrix>,
    M: FnMut(&Matrix) -> Result<Matrix>,
{
    let n = b.nrows();
    let nb = nrm(b);
    if nb == 0.0 {
        return Ok(IterSolution::zero(n));
    }
    let mut x = start(x0, n);
    let mut r = b - &a(&x)?;
    let mut resvec = vec![nrm(&r)];
    let (mut flag, mut iter) = (1, 0);
    if resvec[0] / nb <= tol {
        flag = 0;
    } else {
        let mut p = Matrix::zeros((n, 1));
        let mut rho_old = 1.0;
        for it in 1..=maxit {
            let Ok(z) = m(&r) else {
                flag = 2;
                break;
            };
            let rho = dot(&r, &z);
            if rho.is_nan() || rho <= 0.0 {
                flag = 2;
                break;
            }
            p = if it == 1 {
                z
            } else {
                &z + &(&p * (rho / rho_old))
            };
            let q = a(&p)?;
            let pq = dot(&p, &q);
            if pq.is_nan() || pq <= 0.0 {
                flag = 4;
                break;
            }
            let alpha = rho / pq;
            x.scaled_add(alpha, &p);
            r.scaled_add(-alpha, &q);
            iter = it;
            let rn = nrm(&r);
            resvec.push(rn);
            if rn / nb <= tol {
                flag = 0;
                break;
            }
            if alpha.abs() * nrm(&p) <= EPS * nrm(&x) {
                flag = 3;
                break;
            }
            rho_old = rho;
        }
    }
    finish(&mut a, b, x, flag, iter as f64, resvec)
}

/// Preconditioned conjugate residual method (`pcr`) for symmetric (possibly indefinite) `A`:
/// minimizes the residual 2-norm `norm(b - A x)` over the preconditioned Krylov subspace using
/// `A`-orthogonal residual directions (`alpha = (z, A z) / (A p, M\A p)`). `a` computes `A*x`,
/// `m` computes `M\x`.
pub fn pcr_op<A, M>(
    mut a: A,
    mut m: M,
    b: &Matrix,
    x0: Option<&Matrix>,
    tol: f64,
    maxit: usize,
) -> Result<IterSolution>
where
    A: FnMut(&Matrix) -> Result<Matrix>,
    M: FnMut(&Matrix) -> Result<Matrix>,
{
    let n = b.nrows();
    let nb = nrm(b);
    if nb == 0.0 {
        return Ok(IterSolution::zero(n));
    }
    let mut x = start(x0, n);
    let mut r = b - &a(&x)?;
    let mut resvec = vec![nrm(&r)];
    let (mut flag, mut iter) = (1, 0);
    'solve: {
        if resvec[0] / nb <= tol {
            flag = 0;
            break 'solve;
        }
        let Ok(mut z) = m(&r) else {
            flag = 2;
            break 'solve;
        };
        let mut p = z.clone();
        let mut ap = a(&z)?;
        let mut zaz = dot(&z, &ap);
        for it in 1..=maxit {
            let Ok(q) = m(&ap) else {
                flag = 2;
                break;
            };
            let denom = dot(&ap, &q);
            if denom == 0.0 || !denom.is_finite() {
                flag = 4;
                break;
            }
            let alpha = zaz / denom;
            x.scaled_add(alpha, &p);
            r.scaled_add(-alpha, &ap);
            z.scaled_add(-alpha, &q);
            iter = it;
            let rn = nrm(&r);
            resvec.push(rn);
            if rn / nb <= tol {
                flag = 0;
                break;
            }
            if alpha.abs() * nrm(&p) <= EPS * nrm(&x) {
                flag = 3;
                break;
            }
            let az = a(&z)?;
            let zaz_new = dot(&z, &az);
            if zaz == 0.0 {
                flag = 4;
                break;
            }
            let beta = zaz_new / zaz;
            p = &z + &(&p * beta);
            ap = &az + &(&ap * beta);
            zaz = zaz_new;
        }
    }
    finish(&mut a, b, x, flag, iter as f64, resvec)
}

/// Restarted generalized minimal residual method, GMRES(`restart`) (`gmres`), with left
/// preconditioning. Each inner cycle builds an orthonormal Arnoldi basis of the Krylov subspace
/// `K_j(M\A, M\r0)` by modified Gram-Schmidt and chooses the iterate minimizing the
/// preconditioned residual norm `norm(M\(b - A x))`, solving the small Hessenberg least-squares
/// problem with Givens rotations. At most `maxit` outer cycles are performed; `iter` reports
/// `[outer, inner]`.
pub fn gmres_op<A, M>(
    mut a: A,
    mut m: M,
    b: &Matrix,
    x0: Option<&Matrix>,
    restart: usize,
    tol: f64,
    maxit: usize,
) -> Result<IterSolution>
where
    A: FnMut(&Matrix) -> Result<Matrix>,
    M: FnMut(&Matrix) -> Result<Matrix>,
{
    let n = b.nrows();
    if nrm(b) == 0.0 {
        let mut z = IterSolution::zero(n);
        z.iter = vec![0.0, 0.0];
        return Ok(z);
    }
    let mut x = start(x0, n);
    let fail = |x: Matrix| IterSolution {
        x,
        flag: 2,
        relres: f64::NAN,
        iter: vec![0.0, 0.0],
        resvec: vec![],
    };
    let Ok(mb) = m(b) else { return Ok(fail(x)) };
    let nbp = nrm(&mb);
    let restart = restart.clamp(1, n.max(1));
    let mut resvec = Vec::new();
    let (mut flag, mut outer_done, mut inner_done) = (1, 0, 0);
    'outer: for outer in 1..=maxit {
        let Ok(r) = m(&(b - &a(&x)?)) else {
            flag = 2;
            break;
        };
        let beta = nrm(&r);
        if outer == 1 {
            resvec.push(beta);
        }
        if beta / nbp <= tol {
            flag = 0;
            break;
        }
        let mut v = vec![&r / beta];
        let mut h = vec![vec![0.0; restart]; restart + 1];
        let (mut cs, mut sn) = (vec![0.0; restart], vec![0.0; restart]);
        let mut g = vec![0.0; restart + 1];
        g[0] = beta;
        let (mut used, mut converged) = (0, false);
        for j in 0..restart {
            let Ok(mut w) = m(&a(&v[j])?) else {
                flag = 2;
                break 'outer;
            };
            for (i, vi) in v.iter().enumerate() {
                let hij = dot(&w, vi);
                h[i][j] = hij;
                w.scaled_add(-hij, vi);
            }
            let hn = nrm(&w);
            h[j + 1][j] = hn;
            for i in 0..j {
                let t = cs[i] * h[i][j] + sn[i] * h[i + 1][j];
                h[i + 1][j] = -sn[i] * h[i][j] + cs[i] * h[i + 1][j];
                h[i][j] = t;
            }
            let d = h[j][j].hypot(h[j + 1][j]);
            (cs[j], sn[j]) = if d == 0.0 {
                (1.0, 0.0)
            } else {
                (h[j][j] / d, h[j + 1][j] / d)
            };
            h[j][j] = d;
            h[j + 1][j] = 0.0;
            g[j + 1] = -sn[j] * g[j];
            g[j] *= cs[j];
            used = j + 1;
            (outer_done, inner_done) = (outer, j + 1);
            let res = g[j + 1].abs();
            resvec.push(res);
            if res / nbp <= tol {
                converged = true;
                break;
            }
            if hn <= EPS * beta {
                break;
            }
            v.push(w / hn);
        }
        let mut y = vec![0.0; used];
        for i in (0..used).rev() {
            let s: f64 = (i + 1..used).map(|k| h[i][k] * y[k]).sum();
            y[i] = if h[i][i] == 0.0 {
                0.0
            } else {
                (g[i] - s) / h[i][i]
            };
        }
        let mut dx = Matrix::zeros((n, 1));
        for (yi, vi) in y.iter().zip(&v) {
            dx.scaled_add(*yi, vi);
        }
        x += &dx;
        if converged {
            flag = 0;
            break;
        }
        if nrm(&dx) <= EPS * nrm(&x) {
            flag = 3;
            break;
        }
    }
    let relres = match m(&(b - &a(&x)?)) {
        Ok(r) => nrm(&r) / nbp,
        Err(_) => f64::NAN,
    };
    Ok(IterSolution {
        x,
        flag,
        relres,
        iter: vec![outer_done as f64, inner_done as f64],
        resvec,
    })
}

/// Biconjugate gradient method (`bicg`) for general square `A`. Builds bi-orthogonal residual
/// sequences for `A` and `A'` (two coupled Lanczos recurrences), so it needs transposed products:
/// `a(x, false) = A*x`, `a(x, true) = A'*x`, `m(x, false) = M\x`, `m(x, true) = M'\x`.
pub fn bicg_op<A, M>(
    mut a: A,
    mut m: M,
    b: &Matrix,
    x0: Option<&Matrix>,
    tol: f64,
    maxit: usize,
) -> Result<IterSolution>
where
    A: FnMut(&Matrix, bool) -> Result<Matrix>,
    M: FnMut(&Matrix, bool) -> Result<Matrix>,
{
    let n = b.nrows();
    let nb = nrm(b);
    if nb == 0.0 {
        return Ok(IterSolution::zero(n));
    }
    let mut x = start(x0, n);
    let mut r = b - &a(&x, false)?;
    let mut rt = r.clone();
    let mut resvec = vec![nrm(&r)];
    let (mut flag, mut iter) = (1, 0);
    if resvec[0] / nb <= tol {
        flag = 0;
    } else {
        let (mut p, mut pt) = (Matrix::zeros((n, 1)), Matrix::zeros((n, 1)));
        let mut rho_old = 1.0;
        for it in 1..=maxit {
            let (Ok(z), Ok(zt)) = (m(&r, false), m(&rt, true)) else {
                flag = 2;
                break;
            };
            let rho = dot(&z, &rt);
            if rho == 0.0 || !rho.is_finite() {
                flag = 4;
                break;
            }
            if it == 1 {
                (p, pt) = (z, zt);
            } else {
                let beta = rho / rho_old;
                p = &z + &(&p * beta);
                pt = &zt + &(&pt * beta);
            }
            let q = a(&p, false)?;
            let qt = a(&pt, true)?;
            let pq = dot(&pt, &q);
            if pq == 0.0 || !pq.is_finite() {
                flag = 4;
                break;
            }
            let alpha = rho / pq;
            x.scaled_add(alpha, &p);
            r.scaled_add(-alpha, &q);
            rt.scaled_add(-alpha, &qt);
            iter = it;
            let rn = nrm(&r);
            resvec.push(rn);
            if rn / nb <= tol {
                flag = 0;
                break;
            }
            if alpha.abs() * nrm(&p) <= EPS * nrm(&x) {
                flag = 3;
                break;
            }
            rho_old = rho;
        }
    }
    let mut ax = |v: &Matrix| a(v, false);
    finish(&mut ax, b, x, flag, iter as f64, resvec)
}

/// Stabilized biconjugate gradient method, BiCGSTAB (`bicgstab`), with right preconditioning.
/// Each iteration takes a BiCG step (half step, `iter` ends in `.5` when it converges there)
/// followed by a one-dimensional residual minimization `omega = (t, s)/(t, t)` that smooths
/// BiCG's erratic convergence without needing `A'`. `a` computes `A*x`, `m` computes `M\x`.
pub fn bicgstab_op<A, M>(
    mut a: A,
    mut m: M,
    b: &Matrix,
    x0: Option<&Matrix>,
    tol: f64,
    maxit: usize,
) -> Result<IterSolution>
where
    A: FnMut(&Matrix) -> Result<Matrix>,
    M: FnMut(&Matrix) -> Result<Matrix>,
{
    let n = b.nrows();
    let nb = nrm(b);
    if nb == 0.0 {
        return Ok(IterSolution::zero(n));
    }
    let mut x = start(x0, n);
    let mut r = b - &a(&x)?;
    let rt = r.clone();
    let mut resvec = vec![nrm(&r)];
    let (mut flag, mut iter) = (1, 0.0);
    if resvec[0] / nb <= tol {
        flag = 0;
    } else {
        let (mut p, mut v) = (Matrix::zeros((n, 1)), Matrix::zeros((n, 1)));
        let (mut rho_old, mut alpha, mut omega) = (1.0, 1.0, 1.0);
        for it in 1..=maxit {
            let rho = dot(&rt, &r);
            if rho == 0.0 || !rho.is_finite() {
                flag = 4;
                break;
            }
            p = if it == 1 {
                r.clone()
            } else {
                &r + &((&p - &(&v * omega)) * ((rho / rho_old) * (alpha / omega)))
            };
            let Ok(ph) = m(&p) else {
                flag = 2;
                break;
            };
            v = a(&ph)?;
            let rv = dot(&rt, &v);
            if rv == 0.0 || !rv.is_finite() {
                flag = 4;
                break;
            }
            alpha = rho / rv;
            let s = &r - &(&v * alpha);
            x.scaled_add(alpha, &ph);
            let sn = nrm(&s);
            resvec.push(sn);
            iter = it as f64 - 0.5;
            if sn / nb <= tol {
                flag = 0;
                break;
            }
            let Ok(sh) = m(&s) else {
                flag = 2;
                break;
            };
            let t = a(&sh)?;
            let tt = dot(&t, &t);
            if tt == 0.0 || !tt.is_finite() {
                flag = 4;
                break;
            }
            omega = dot(&t, &s) / tt;
            x.scaled_add(omega, &sh);
            r = &s - &(&t * omega);
            let rn = nrm(&r);
            resvec.push(rn);
            iter = it as f64;
            if rn / nb <= tol {
                flag = 0;
                break;
            }
            if omega == 0.0 {
                flag = 4;
                break;
            }
            if (alpha.abs() * nrm(&ph) + omega.abs() * nrm(&sh)) <= EPS * nrm(&x) {
                flag = 3;
                break;
            }
            rho_old = rho;
        }
    }
    finish(&mut a, b, x, flag, iter, resvec)
}

/// Conjugate gradient squared method (`cgs`) with right preconditioning: applies the square of
/// the BiCG residual polynomial, `r_k = phi_k(A)^2 r_0`, avoiding products with `A'` at the cost
/// of potentially amplified oscillations. `a` computes `A*x`, `m` computes `M\x`.
pub fn cgs_op<A, M>(
    mut a: A,
    mut m: M,
    b: &Matrix,
    x0: Option<&Matrix>,
    tol: f64,
    maxit: usize,
) -> Result<IterSolution>
where
    A: FnMut(&Matrix) -> Result<Matrix>,
    M: FnMut(&Matrix) -> Result<Matrix>,
{
    let n = b.nrows();
    let nb = nrm(b);
    if nb == 0.0 {
        return Ok(IterSolution::zero(n));
    }
    let mut x = start(x0, n);
    let mut r = b - &a(&x)?;
    let rt = r.clone();
    let mut resvec = vec![nrm(&r)];
    let (mut flag, mut iter) = (1, 0);
    if resvec[0] / nb <= tol {
        flag = 0;
    } else {
        let (mut p, mut q) = (Matrix::zeros((n, 1)), Matrix::zeros((n, 1)));
        let mut rho_old = 1.0;
        for it in 1..=maxit {
            let rho = dot(&rt, &r);
            if rho == 0.0 || !rho.is_finite() {
                flag = 4;
                break;
            }
            let u;
            if it == 1 {
                u = r.clone();
                p = u.clone();
            } else {
                let beta = rho / rho_old;
                u = &r + &(&q * beta);
                p = &u + &((&q + &(&p * beta)) * beta);
            }
            let Ok(ph) = m(&p) else {
                flag = 2;
                break;
            };
            let vh = a(&ph)?;
            let sigma = dot(&rt, &vh);
            if sigma == 0.0 || !sigma.is_finite() {
                flag = 4;
                break;
            }
            let alpha = rho / sigma;
            q = &u - &(&vh * alpha);
            let Ok(uh) = m(&(&u + &q)) else {
                flag = 2;
                break;
            };
            x.scaled_add(alpha, &uh);
            r.scaled_add(-alpha, &a(&uh)?);
            iter = it;
            let rn = nrm(&r);
            resvec.push(rn);
            if rn / nb <= tol {
                flag = 0;
                break;
            }
            if alpha.abs() * nrm(&uh) <= EPS * nrm(&x) {
                flag = 3;
                break;
            }
            rho_old = rho;
        }
    }
    finish(&mut a, b, x, flag, iter as f64, resvec)
}

/// Quasi-minimal residual method (`qmr`, Freund-Nachtigal, look-ahead free variant from the
/// "Templates" book). Uses the two-sided Lanczos process like BiCG but chooses iterates that
/// quasi-minimize the residual, giving smoother convergence. Needs transposed products:
/// `a(x, t)` is `A*x` / `A'*x`, `m1(x, t)` is `M1\x` / `M1'\x` and `m2(x, t)` is `M2\x` / `M2'\x`
/// for the split preconditioner `M = M1*M2`.
#[allow(clippy::too_many_arguments)]
pub fn qmr_op<A, M1, M2>(
    mut a: A,
    mut m1: M1,
    mut m2: M2,
    b: &Matrix,
    x0: Option<&Matrix>,
    tol: f64,
    maxit: usize,
) -> Result<IterSolution>
where
    A: FnMut(&Matrix, bool) -> Result<Matrix>,
    M1: FnMut(&Matrix, bool) -> Result<Matrix>,
    M2: FnMut(&Matrix, bool) -> Result<Matrix>,
{
    let n = b.nrows();
    let nb = nrm(b);
    if nb == 0.0 {
        return Ok(IterSolution::zero(n));
    }
    let mut x = start(x0, n);
    let mut r = b - &a(&x, false)?;
    let mut resvec = vec![nrm(&r)];
    let (mut flag, mut iter) = (1, 0);
    'solve: {
        if resvec[0] / nb <= tol {
            flag = 0;
            break 'solve;
        }
        let mut vt = r.clone();
        let mut wt = r.clone();
        let (Ok(mut y), Ok(mut z)) = (m1(&vt, false), m2(&wt, true)) else {
            flag = 2;
            break 'solve;
        };
        let (mut rho, mut xi) = (nrm(&y), nrm(&z));
        let (mut gamma, mut eta, mut theta, mut ep) = (1.0, -1.0, 0.0, 1.0);
        let (mut p, mut q) = (Matrix::zeros((n, 1)), Matrix::zeros((n, 1)));
        let (mut d, mut s) = (Matrix::zeros((n, 1)), Matrix::zeros((n, 1)));
        for it in 1..=maxit {
            if rho == 0.0 || xi == 0.0 {
                flag = 4;
                break;
            }
            let v = &vt / rho;
            y /= rho;
            let w = &wt / xi;
            z /= xi;
            let delta = dot(&z, &y);
            if delta == 0.0 || !delta.is_finite() {
                flag = 4;
                break;
            }
            let (Ok(yt), Ok(zt)) = (m2(&y, false), m1(&z, true)) else {
                flag = 2;
                break;
            };
            if it == 1 {
                (p, q) = (yt, zt);
            } else {
                p = &yt - &(&p * (xi * delta / ep));
                q = &zt - &(&q * (rho * delta / ep));
            }
            let pt = a(&p, false)?;
            ep = dot(&q, &pt);
            if ep == 0.0 || !ep.is_finite() {
                flag = 4;
                break;
            }
            let beta = ep / delta;
            if beta == 0.0 {
                flag = 4;
                break;
            }
            vt = &pt - &(&v * beta);
            let Ok(ny) = m1(&vt, false) else {
                flag = 2;
                break;
            };
            y = ny;
            let rho1 = rho;
            rho = nrm(&y);
            wt = &a(&q, true)? - &(&w * beta);
            let Ok(nz) = m2(&wt, true) else {
                flag = 2;
                break;
            };
            z = nz;
            xi = nrm(&z);
            let theta1 = theta;
            theta = rho / (gamma * beta.abs());
            let gamma1 = gamma;
            gamma = 1.0 / (1.0 + theta * theta).sqrt();
            if gamma == 0.0 {
                flag = 4;
                break;
            }
            eta = -eta * rho1 * gamma * gamma / (beta * gamma1 * gamma1);
            let f = (theta1 * gamma).powi(2);
            if it == 1 {
                d = &p * eta;
                s = &pt * eta;
            } else {
                d = &(&p * eta) + &(&d * f);
                s = &(&pt * eta) + &(&s * f);
            }
            x += &d;
            r -= &s;
            iter = it;
            let rn = nrm(&r);
            resvec.push(rn);
            if rn / nb <= tol {
                flag = 0;
                break;
            }
            if nrm(&d) <= EPS * nrm(&x) {
                flag = 3;
                break;
            }
        }
    }
    let mut ax = |v: &Matrix| a(v, false);
    finish(&mut ax, b, x, flag, iter as f64, resvec)
}

/// Transpose-free quasi-minimal residual method (`tfqmr`, Freund 1993) with right
/// preconditioning. Runs the CGS recurrences but advances the iterate in half steps chosen to
/// quasi-minimize the residual, combining CGS's transpose-free cost with QMR-like smoothness;
/// `iter` may end in `.5`. `a` computes `A*x`, `m` computes `M\x`.
pub fn tfqmr_op<A, M>(
    mut a: A,
    mut m: M,
    b: &Matrix,
    x0: Option<&Matrix>,
    tol: f64,
    maxit: usize,
) -> Result<IterSolution>
where
    A: FnMut(&Matrix) -> Result<Matrix>,
    M: FnMut(&Matrix) -> Result<Matrix>,
{
    let n = b.nrows();
    let nb = nrm(b);
    if nb == 0.0 {
        return Ok(IterSolution::zero(n));
    }
    let mut x = start(x0, n);
    let r0 = b - &a(&x)?;
    let mut resvec = vec![nrm(&r0)];
    let (mut flag, mut iter) = (1, 0.0);
    'solve: {
        if resvec[0] / nb <= tol {
            flag = 0;
            break 'solve;
        }
        let rt = r0.clone();
        let mut w = r0.clone();
        let mut y1 = r0.clone();
        let Ok(mut my1) = m(&y1) else {
            flag = 2;
            break 'solve;
        };
        let mut ay1 = a(&my1)?;
        let mut v = ay1.clone();
        let mut d = Matrix::zeros((n, 1));
        let (mut tau, mut theta, mut eta) = (nrm(&r0), 0.0, 0.0);
        let mut rho = dot(&rt, &r0);
        for k in 1..=maxit {
            let sigma = dot(&rt, &v);
            if sigma == 0.0 || !sigma.is_finite() {
                flag = 4;
                break;
            }
            let alpha = rho / sigma;
            let y2 = &y1 - &(&v * alpha);
            let Ok(my2) = m(&y2) else {
                flag = 2;
                break;
            };
            let ay2 = a(&my2)?;
            for half in 0..2 {
                let (my, ay) = if half == 0 {
                    (&my1, &ay1)
                } else {
                    (&my2, &ay2)
                };
                w.scaled_add(-alpha, ay);
                d = my + &(&d * (theta * theta * eta / alpha));
                theta = nrm(&w) / tau;
                let c = 1.0 / (1.0 + theta * theta).sqrt();
                tau *= theta * c;
                eta = c * c * alpha;
                x.scaled_add(eta, &d);
                let rn = nrm(&(b - &a(&x)?));
                resvec.push(rn);
                iter = k as f64 - if half == 0 { 0.5 } else { 0.0 };
                if rn / nb <= tol {
                    flag = 0;
                    break 'solve;
                }
            }
            if rho == 0.0 {
                flag = 4;
                break;
            }
            let rho_new = dot(&rt, &w);
            let beta = rho_new / rho;
            rho = rho_new;
            y1 = &w + &(&y2 * beta);
            let Ok(n1) = m(&y1) else {
                flag = 2;
                break;
            };
            my1 = n1;
            ay1 = a(&my1)?;
            v = &ay1 + &((&ay2 + &(&v * beta)) * beta);
        }
    }
    finish(&mut a, b, x, flag, iter, resvec)
}

/// Dense LU factorization with partial pivoting used for matrix preconditioners.
struct LuFactor {
    lu: Matrix,
    perm: Vec<usize>,
}

impl LuFactor {
    fn new(a: &Matrix) -> Option<Self> {
        let n = a.nrows();
        if a.ncols() != n {
            return None;
        }
        let mut lu = a.clone();
        let mut perm: Vec<usize> = (0..n).collect();
        for k in 0..n {
            let p = (k..n).max_by(|&i, &j| {
                lu[[i, k]]
                    .abs()
                    .total_cmp(&lu[[j, k]].abs())
                    .then_with(|| j.cmp(&i))
            })?;
            if lu[[p, k]] == 0.0 || !lu[[p, k]].is_finite() {
                return None;
            }
            if p != k {
                for j in 0..n {
                    lu.swap((p, j), (k, j));
                }
                perm.swap(p, k);
            }
            for i in k + 1..n {
                let f = lu[[i, k]] / lu[[k, k]];
                lu[[i, k]] = f;
                if f != 0.0 {
                    for j in k + 1..n {
                        let v = lu[[k, j]];
                        lu[[i, j]] -= f * v;
                    }
                }
            }
        }
        Some(LuFactor { lu, perm })
    }

    /// Solves `A x = b` (or `A' x = b` when `transpose`) for every column of `b`.
    fn solve(&self, b: &Matrix, transpose: bool) -> Matrix {
        let n = self.perm.len();
        let lu = &self.lu;
        let mut out = Matrix::zeros(b.dim());
        for c in 0..b.ncols() {
            let mut y = vec![0.0; n];
            if !transpose {
                for i in 0..n {
                    y[i] = b[[self.perm[i], c]] - (0..i).map(|j| lu[[i, j]] * y[j]).sum::<f64>();
                }
                for i in (0..n).rev() {
                    y[i] = (y[i] - (i + 1..n).map(|j| lu[[i, j]] * y[j]).sum::<f64>()) / lu[[i, i]];
                }
                for i in 0..n {
                    out[[i, c]] = y[i];
                }
            } else {
                for i in 0..n {
                    y[i] =
                        (b[[i, c]] - (0..i).map(|j| lu[[j, i]] * y[j]).sum::<f64>()) / lu[[i, i]];
                }
                for i in (0..n).rev() {
                    y[i] -= (i + 1..n).map(|j| lu[[j, i]] * y[j]).sum::<f64>();
                }
                for i in 0..n {
                    out[[self.perm[i], c]] = y[i];
                }
            }
        }
        out
    }
}

/// Matrix preconditioner factor: identity when omitted, `None` factor when singular.
enum Factor {
    Identity,
    Lu(LuFactor),
    Singular,
}

impl Factor {
    fn from(m: Option<&Matrix>, n: usize, name: &str) -> Result<Self> {
        let Some(m) = m else {
            return Ok(Factor::Identity);
        };
        if m.dim() != (n, n) {
            return Err(Error::new(format!(
                "{name}: preconditioner M must be an {n}x{n} matrix"
            )));
        }
        Ok(LuFactor::new(m).map_or(Factor::Singular, Factor::Lu))
    }

    fn solve(&self, x: &Matrix, transpose: bool) -> Result<Matrix> {
        match self {
            Factor::Identity => Ok(x.clone()),
            Factor::Lu(f) => Ok(f.solve(x, transpose)),
            Factor::Singular => Err(Error::new("preconditioner is singular")),
        }
    }
}

fn run_solver(name: &str, args: &[Matrix], nargout: usize) -> Result<IterSolution> {
    let (max_args, off) = match name {
        "gmres" => (8, 1),
        "pcr" => (6, 0),
        _ => (7, 0),
    };
    check(name, args, 2, max_args, nargout, 5)?;
    let a = &args[0];
    let n = a.nrows();
    let b = &args[1];
    if a.ncols() != n {
        return Err(Error::new(format!("{name}: A must be a square matrix")));
    }
    if b.ncols() != 1 || b.nrows() != n {
        return Err(Error::new(format!(
            "{name}: B must be a column vector of length {n}"
        )));
    }
    let tol = opt(args, 2 + off)
        .map(|t| num(name, t))
        .transpose()?
        .unwrap_or(1e-6);
    let restart = if name == "gmres" {
        opt(args, 2)
            .map(|r| uint(name, r))
            .transpose()?
            .unwrap_or(n)
    } else {
        n
    };
    let restart = restart.clamp(1, n.max(1));
    let default_maxit = if name == "gmres" {
        (n / restart).clamp(1, 10)
    } else {
        n.min(20)
    };
    let maxit = opt(args, 3 + off)
        .map(|m| uint(name, m))
        .transpose()?
        .unwrap_or(default_maxit);
    let (m1, m2, x0) = if name == "pcr" {
        (opt(args, 4), None, opt(args, 5))
    } else {
        (opt(args, 4 + off), opt(args, 5 + off), opt(args, 6 + off))
    };
    if let Some(x0) = x0 {
        if x0.len() != n {
            return Err(Error::new(format!(
                "{name}: X0 must be a vector of length {n}"
            )));
        }
    }
    let f1 = Factor::from(m1, n, name)?;
    let f2 = Factor::from(m2, n, name)?;
    let av = |x: &Matrix| Ok(a.dot(x));
    let at = |x: &Matrix, t: bool| Ok(if t { a.t().dot(x) } else { a.dot(x) });
    let mv = |x: &Matrix| f2.solve(&f1.solve(x, false)?, false);
    let mt = |x: &Matrix, t: bool| {
        if t {
            f1.solve(&f2.solve(x, true)?, true)
        } else {
            f2.solve(&f1.solve(x, false)?, false)
        }
    };
    match name {
        "pcg" => pcg_op(av, mv, b, x0, tol, maxit),
        "pcr" => pcr_op(av, mv, b, x0, tol, maxit),
        "gmres" => gmres_op(av, mv, b, x0, restart, tol, maxit),
        "bicg" => bicg_op(at, mt, b, x0, tol, maxit),
        "bicgstab" => bicgstab_op(av, mv, b, x0, tol, maxit),
        "cgs" => cgs_op(av, mv, b, x0, tol, maxit),
        "qmr" => qmr_op(
            at,
            |x: &Matrix, t| f1.solve(x, t),
            |x: &Matrix, t| f2.solve(x, t),
            b,
            x0,
            tol,
            maxit,
        ),
        _ => tfqmr_op(av, mv, b, x0, tol, maxit),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array;

    fn call(name: &str, args: &[Matrix], nargout: usize) -> Vec<Matrix> {
        dispatch(name, args, nargout).unwrap().unwrap()
    }

    fn close(a: &Matrix, b: &Matrix, tol: f64) -> bool {
        a.dim() == b.dim() && a.iter().zip(b.iter()).all(|(x, y)| (x - y).abs() <= tol)
    }

    fn tridiag(n: usize, lo: f64, d: f64, up: f64) -> Matrix {
        Matrix::from_shape_fn((n, n), |(i, j)| {
            if i == j {
                d
            } else if i == j + 1 {
                lo
            } else if j == i + 1 {
                up
            } else {
                0.0
            }
        })
    }

    #[test]
    fn sparse_triplets_sum_duplicates() {
        let i = row(vec![1.0, 2.0, 1.0]);
        let j = row(vec![1.0, 2.0, 1.0]);
        let v = row(vec![3.0, 4.0, 5.0]);
        assert_eq!(
            call("sparse", &[i.clone(), j.clone(), v.clone()], 1)[0],
            array![[8.0, 0.0], [0.0, 4.0]]
        );
        let s = call(
            "sparse",
            &[i.clone(), j.clone(), v.clone(), scalar(3.0), scalar(3.0)],
            1,
        )[0]
        .clone();
        assert_eq!(s.dim(), (3, 3));
        assert_eq!(s[[0, 0]], 8.0);
        let u = sparse(&i, &j, &v, Some((2, 2)), true).unwrap();
        assert_eq!(u[[0, 0]], 5.0);
        assert!(dispatch("sparse", &[i, j, v, scalar(1.0), scalar(1.0)], 1).is_err());
        assert_eq!(call("issparse", &[s.clone()], 1)[0], scalar(0.0));
        assert_eq!(call("nzmax", &[s], 1)[0], scalar(2.0));
        let c = spconvert(&array![[1.0, 1.0, 2.0], [1.0, 1.0, 1.0], [3.0, 2.0, 0.0]]).unwrap();
        assert_eq!(c, array![[3.0, 0.0], [0.0, 0.0], [0.0, 0.0]]);
    }

    #[test]
    fn spdiags_forms() {
        let b = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]];
        let d = row(vec![-1.0, 0.0, 1.0]);
        let a = call("spdiags", &[b, d, scalar(3.0), scalar(3.0)], 1)[0].clone();
        assert_eq!(a, array![[2.0, 6.0, 0.0], [1.0, 5.0, 9.0], [0.0, 4.0, 8.0]]);
        let out = call("spdiags", &[a.clone()], 2);
        assert_eq!(
            out[0],
            array![[1.0, 2.0, 0.0], [4.0, 5.0, 6.0], [0.0, 8.0, 9.0]]
        );
        assert_eq!(out[1], col(vec![-1.0, 0.0, 1.0]));
        assert_eq!(
            call("spdiags", &[a.clone(), scalar(1.0)], 1)[0],
            col(vec![0.0, 6.0, 9.0])
        );
        let r = call("spdiags", &[col(vec![7.0, 7.0, 7.0]), scalar(0.0), a], 1)[0].clone();
        assert_eq!(r, array![[7.0, 6.0, 0.0], [1.0, 7.0, 9.0], [0.0, 4.0, 7.0]]);
        // Wide matrices are row aligned.
        let w = spdiags_build(&array![[1.0, 2.0], [3.0, 4.0]], &[0, 1], 2, 3).unwrap();
        assert_eq!(w, array![[1.0, 2.0, 0.0], [0.0, 3.0, 4.0]]);
        assert_eq!(spdiags_extract(&w, None).0, array![[1.0, 2.0], [3.0, 4.0]]);
    }

    #[test]
    fn pcg_and_pcr_on_spd() {
        let a = tridiag(10, -1.0, 2.0, -1.0);
        let b = Matrix::ones((10, 1));
        let out = call(
            "pcg",
            &[a.clone(), b.clone(), scalar(1e-10), scalar(20.0)],
            5,
        );
        assert_eq!(out[1], scalar(0.0));
        assert!(close(&a.dot(&out[0]), &b, 1e-8));
        assert_eq!(out[4][[0, 0]], nrm(&b));
        // With the exact IC(0) factor as preconditioner, pcg converges in one step.
        let l = ichol(&a).unwrap();
        let out = call(
            "pcg",
            &[
                a.clone(),
                b.clone(),
                scalar(1e-10),
                scalar(20.0),
                l.clone(),
                l.t().to_owned(),
            ],
            4,
        );
        assert_eq!(out[1], scalar(0.0));
        assert_eq!(out[3], row(vec![1.0]));
        let out = call(
            "pcr",
            &[a.clone(), b.clone(), scalar(1e-10), scalar(20.0)],
            2,
        );
        assert_eq!(out[1], scalar(0.0));
        assert!(close(&a.dot(&out[0]), &b, 1e-8));
        // Not converged within too few iterations.
        let out = call("pcg", &[a, b, scalar(1e-12), scalar(2.0)], 4);
        assert_eq!(out[1], scalar(1.0));
        assert_eq!(out[3], row(vec![2.0]));
    }

    #[test]
    fn nonsymmetric_solvers_converge() {
        let n = 12;
        let a = tridiag(n, -1.0, 4.0, -2.0)
            + Matrix::from_shape_fn((n, n), |(i, j)| if j == i + 2 { 0.5 } else { 0.0 });
        let b = col((0..n).map(|i| (i as f64 + 1.0).sin()).collect());
        let tol = scalar(1e-10);
        let maxit = scalar(100.0);
        let e = Matrix::zeros((0, 0));
        for name in ["bicg", "bicgstab", "cgs", "qmr", "tfqmr"] {
            let out = call(name, &[a.clone(), b.clone(), tol.clone(), maxit.clone()], 3);
            assert_eq!(out[1], scalar(0.0), "{name}");
            assert!(close(&a.dot(&out[0]), &b, 1e-8), "{name}");
            let (l, u) = ilu(&a).unwrap();
            let out = call(
                name,
                &[a.clone(), b.clone(), tol.clone(), maxit.clone(), l, u],
                4,
            );
            assert_eq!(out[1], scalar(0.0), "{name} preconditioned");
            assert!(close(&a.dot(&out[0]), &b, 1e-8), "{name} preconditioned");
        }
        let out = call("gmres", &[a.clone(), b.clone(), e.clone(), tol.clone()], 5);
        assert_eq!(out[1], scalar(0.0));
        assert!(close(&a.dot(&out[0]), &b, 1e-8));
        assert_eq!(out[3].dim(), (1, 2));
        let out = call(
            "gmres",
            &[a.clone(), b.clone(), scalar(3.0), tol, scalar(50.0)],
            4,
        );
        assert_eq!(out[1], scalar(0.0));
        assert!(close(&a.dot(&out[0]), &b, 1e-8));
        assert!(out[3][[0, 0]] > 1.0 && out[3][[0, 1]] <= 3.0);
    }

    #[test]
    fn incomplete_factors_are_exact_for_tridiagonal() {
        let a = tridiag(6, -1.0, 4.0, -1.0);
        let l = ichol(&a).unwrap();
        assert!(close(&l.dot(&l.t()), &a, 1e-12));
        assert!((0..6).all(|i| (i + 2..6).all(|j| l[[j, i]] == 0.0)));
        let a = tridiag(6, -1.0, 4.0, -2.0);
        let out = call("ilu", &[a.clone()], 2);
        assert!(close(&out[0].dot(&out[1]), &a, 1e-12));
        let packed = call("ilu", &[a], 1)[0].clone();
        assert!(close(&packed, &(&out[0] + &out[1] - Matrix::eye(6)), 0.0));
        assert!(ichol(&array![[-1.0]]).is_err());
    }

    #[test]
    fn orderings_and_structure() {
        let a = array![
            [4.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 4.0, 1.0, 0.0, 1.0],
            [0.0, 1.0, 4.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 4.0, 1.0],
            [0.0, 1.0, 0.0, 1.0, 4.0]
        ];
        for name in ["symrcm", "amd", "symamd", "colamd", "colperm"] {
            let p = call(name, &[a.clone()], 1)[0].clone();
            let mut v: Vec<f64> = p.iter().copied().collect();
            v.sort_by(f64::total_cmp);
            assert_eq!(v, vec![1.0, 2.0, 3.0, 4.0, 5.0], "{name}");
        }
        assert_eq!(
            call("sprank", &[array![[1.0, 0.0], [1.0, 0.0]]], 1)[0],
            scalar(1.0)
        );
        assert_eq!(call("sprank", &[Matrix::eye(4)], 1)[0], scalar(4.0));
        assert_eq!(
            call("dmperm", &[array![[0.0, 1.0], [1.0, 1.0]]], 1)[0],
            row(vec![2.0, 1.0])
        );
        let t = tridiag(4, 1.0, 2.0, 1.0);
        assert_eq!(
            call("etree", &[t.clone()], 1)[0],
            row(vec![2.0, 3.0, 4.0, 0.0])
        );
        assert_eq!(call("symbfact", &[t], 1)[0], col(vec![2.0, 2.0, 2.0, 1.0]));
        // An arrow matrix with the hub first fills completely; minimum degree delays the hub
        // until only one leaf remains, avoiding all fill.
        let arrow =
            Matrix::from_shape_fn(
                (5, 5),
                |(i, j)| if i == j || i == 0 || j == 0 { 1.0 } else { 0.0 },
            );
        let p = symamd(&arrow, None).unwrap();
        assert!(p.iter().position(|&v| v == 0).unwrap() >= 3);
    }

    #[test]
    fn spectral_estimates() {
        let a = Matrix::from_diag(&ndarray::arr1(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]));
        assert_eq!(
            call("eigs", &[a.clone(), scalar(2.0)], 1)[0],
            col(vec![7.0, 6.0])
        );
        let sm = row("sm".chars().map(|c| c as u32 as f64).collect());
        assert_eq!(
            call("eigs", &[a.clone(), scalar(2.0), sm], 1)[0],
            col(vec![1.0, 2.0])
        );
        let out = call("eigs", &[a.clone(), scalar(1.0), scalar(3.2)], 2);
        assert_eq!(out[1], array![[3.0]]);
        assert!(close(&a.dot(&out[0]), &(&out[0] * 3.0), 1e-10));
        let s = call(
            "svds",
            &[array![[3.0, 0.0], [0.0, -5.0], [0.0, 0.0]], scalar(1.0)],
            1,
        )[0]
        .clone();
        assert!(close(&s, &array![[5.0]], 1e-10));
        let (e, _) = normest(&array![[1.0, 2.0], [3.0, 4.0]], 1e-10);
        assert!((e - 5.464985704219043).abs() < 1e-8);
        let (c, _) = condest(&array![[1.0, 2.0], [3.0, 4.0]]).unwrap();
        assert!((c - 21.0).abs() < 1e-10);
        assert!(
            condest(&array![[1.0, 2.0], [2.0, 4.0]])
                .unwrap()
                .0
                .is_infinite()
        );
    }

    #[test]
    fn creation_helpers_and_errors() {
        assert_eq!(
            call("speye", &[scalar(2.0), scalar(3.0)], 1)[0],
            array![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
        );
        assert_eq!(
            call("spones", &[array![[0.0, 5.0]]], 1)[0],
            array![[0.0, 1.0]]
        );
        let r = sprand(10, 10, 0.3, false).unwrap();
        assert_eq!(nnz(&r), 30);
        let s = sprandsym(6, 0.5).unwrap();
        assert_eq!(s, s.t());
        let out = call("spstats", &[array![[1.0, 0.0], [3.0, 0.0]]], 3);
        assert_eq!(out[0], row(vec![2.0, 0.0]));
        assert_eq!(out[1][[0, 0]], 2.0);
        assert_eq!(out[2][[0, 0]], 2.0);
        assert_eq!(
            spaugment(&array![[2.0]], Some(1.0)),
            array![[1.0, 2.0], [2.0, 0.0]]
        );
        assert_eq!(
            dispatch("speye", &[], 1).unwrap_err().0,
            "Invalid call to speye"
        );
        assert_eq!(
            dispatch("full", &[scalar(1.0)], 2).unwrap_err().0,
            "full: function called with too many outputs"
        );
        assert!(dispatch("unknown_fn", &[], 1).unwrap().is_none());
    }
}
