//! Set operations following Octave 9: `unique`, `union`, `intersect`, `setdiff`, `setxor`,
//! `ismember` (with index outputs and the `"rows"`, `"first"`, `"last"`, `"sorted"`,
//! `"stable"` and `"legacy"` options), `powerset` helpers and `uniquetol`.
//!
//! The algorithms are generic over [`SetItems`], so the same code handles real elements,
//! matrix rows and strings (the interpreter uses the string form for cell arrays of strings).
//! Element-wise operations read matrices in column-major order. Output orientation follows
//! Octave: `unique` keeps a row vector a row and returns a column otherwise; `union`,
//! `intersect` and `setxor` return a row only when both inputs are rows (with `"legacy"`,
//! unless both are columns); `setdiff` follows its first input; index outputs are column
//! vectors (rows for row-vector inputs under `"legacy"`). NaNs sort last and never compare
//! equal, even to another NaN; positive and negative zero compare equal.

use crate::{Error, Matrix, Result, col, row};
use std::cmp::Ordering;

/// A list of comparable items addressed by zero-based index.
pub trait SetItems {
    /// Number of items.
    fn count(&self) -> usize;
    /// Sort order of items `i` and `j` (NaN sorts last).
    fn order(&self, i: usize, j: usize) -> Ordering;
    /// Set equality of items `i` and `j` (NaN is never equal).
    fn same(&self, i: usize, j: usize) -> bool;
}

fn compare_values(a: f64, b: f64) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => a.partial_cmp(&b).expect("non-NaN values are comparable"),
    }
}

impl SetItems for [f64] {
    fn count(&self) -> usize {
        self.len()
    }
    fn order(&self, i: usize, j: usize) -> Ordering {
        compare_values(self[i], self[j])
    }
    fn same(&self, i: usize, j: usize) -> bool {
        self[i] == self[j]
    }
}

impl SetItems for [Vec<f64>] {
    fn count(&self) -> usize {
        self.len()
    }
    fn order(&self, i: usize, j: usize) -> Ordering {
        let (a, b) = (&self[i], &self[j]);
        a.iter()
            .zip(b)
            .map(|(&x, &y)| compare_values(x, y))
            .find(|o| *o != Ordering::Equal)
            .unwrap_or_else(|| a.len().cmp(&b.len()))
    }
    fn same(&self, i: usize, j: usize) -> bool {
        self[i].len() == self[j].len() && self[i].iter().zip(&self[j]).all(|(x, y)| x == y)
    }
}

impl SetItems for [String] {
    fn count(&self) -> usize {
        self.len()
    }
    fn order(&self, i: usize, j: usize) -> Ordering {
        self[i].cmp(&self[j])
    }
    fn same(&self, i: usize, j: usize) -> bool {
        self[i] == self[j]
    }
}

/// Parsed set-operation flags.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SetOptions {
    /// `"rows"`: operate on matrix rows instead of elements.
    pub rows: bool,
    /// `"stable"`: keep the input order instead of sorting.
    pub stable: bool,
    /// Pick the last occurrence for index outputs (`"last"`, implied by `"legacy"`).
    pub last: bool,
    /// `"legacy"`: pre-R2012b index selection and orientation.
    pub legacy: bool,
}

impl SetOptions {
    /// Validates option strings for `caller` with Octave's messages. `unique` accepts
    /// `rows/first/last/sorted/stable/legacy`; `ismember` accepts `rows/legacy` (any case);
    /// the binary set operations accept `rows/sorted/stable/legacy`.
    pub fn parse(caller: &str, opts: &[&str]) -> Result<SetOptions> {
        let has = |name: &str| opts.contains(&name);
        let mut o = SetOptions::default();
        match caller {
            "unique" => {
                let (rows, first, last) = (has("rows"), has("first"), has("last"));
                let (sorted, stable, legacy) = (has("sorted"), has("stable"), has("legacy"));
                if first && last {
                    return Err(Error::new("unique: cannot specify both \"first\" and \"last\""));
                } else if sorted && stable {
                    return Err(Error::new("unique: cannot specify both \"sorted\" and \"stable\""));
                } else if (first || last) && (sorted || stable) {
                    return Err(Error::new("unique: cannot specify \"first\"/\"last\" with \"sorted\"/\"stable\""));
                } else if legacy && (sorted || stable) {
                    return Err(Error::new("unique: cannot specify \"sorted\" or \"stable\" with \"legacy\""));
                }
                let known = ["rows", "first", "last", "sorted", "stable", "legacy"];
                if opts.iter().any(|s| !known.contains(s)) {
                    return Err(Error::new("unique: invalid option"));
                }
                o.rows = rows;
                o.stable = stable;
                o.legacy = legacy;
                o.last = last || legacy;
            }
            "ismember" => {
                for s in opts {
                    if s.eq_ignore_ascii_case("rows") {
                        o.rows = true;
                    } else if s.eq_ignore_ascii_case("legacy") {
                        o.legacy = true;
                        o.last = true;
                    } else {
                        return Err(Error::new("ismember: only \"rows\" and \"legacy\" are valid options"));
                    }
                }
            }
            _ => {
                let mut sorted = false;
                for s in opts {
                    match *s {
                        "legacy" => o.legacy = true,
                        "rows" => o.rows = true,
                        "sorted" => sorted = true,
                        "stable" => o.stable = true,
                        other => return Err(Error::new(format!("{caller}: invalid option: {other}"))),
                    }
                }
                if sorted as u8 + o.stable as u8 + o.legacy as u8 > 1 {
                    return Err(Error::new(format!(
                        "{caller}: only one of \"sorted\", \"stable\", or \"legacy\" may be specified"
                    )));
                }
                o.last = o.legacy;
            }
        }
        Ok(o)
    }
}

/// Result of a set operation on a combined item list `[a; b]`.
#[derive(Clone, Debug, PartialEq)]
pub struct SetResult {
    /// Zero-based indices (into the combined items) of the result elements, in output order.
    pub picks: Vec<usize>,
    /// Shape of the value output. In `"rows"` mode the column count is the input's.
    pub dims: (usize, usize),
    /// Second output: `i` for `unique`, `ia` otherwise (one-based).
    pub first: Matrix,
    /// Third output: `j` for `unique`, `ib` otherwise (one-based; empty for `setdiff`).
    pub second: Matrix,
}

fn empty() -> Matrix {
    Matrix::zeros((0, 0))
}

fn index_vector(values: Vec<f64>, as_row: bool) -> Matrix {
    if as_row { row(values) } else { col(values) }
}

fn is_column(d: (usize, usize)) -> bool {
    d.1 == 1
}

fn count_of(d: (usize, usize), rows: bool) -> usize {
    if rows { d.0 } else { d.0 * d.1 }
}

fn result_dims(k: usize, as_row: bool, opts: &SetOptions, cols: usize) -> (usize, usize) {
    if opts.rows {
        (k, cols)
    } else if as_row {
        (1, k)
    } else {
        (k, 1)
    }
}

fn row_vector_output(a: (usize, usize), b: (usize, usize), legacy: bool) -> bool {
    if legacy { !is_column(a) || !is_column(b) } else { a.0 == 1 && b.0 == 1 }
}

fn rows_cols(a: (usize, usize), b: (usize, usize)) -> usize {
    if a.0 * a.1 > 0 || b.0 * b.1 == 0 { a.1 } else { b.1 }
}

struct Uniq {
    /// Absolute item indices of the unique representatives, in output order.
    picks: Vec<usize>,
    /// For each item of the range, the zero-based output position of its group.
    groups: Vec<usize>,
}

fn uniq<T: SetItems + ?Sized>(items: &T, start: usize, end: usize, stable: bool, last: bool) -> Uniq {
    let mut perm: Vec<usize> = (start..end).collect();
    perm.sort_by(|&i, &j| items.order(i, j));
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for k in 0..perm.len() {
        match runs.last_mut() {
            Some(run) if items.same(perm[k - 1], perm[k]) => run.1 = k,
            _ => runs.push((k, k)),
        }
    }
    let mut out: Vec<(usize, usize)> = runs
        .iter()
        .enumerate()
        .map(|(r, &(f, l))| (if last && !stable { perm[l] } else { perm[f] }, r))
        .collect();
    if stable {
        out.sort_by_key(|&(pick, _)| pick);
    }
    let mut position = vec![0; runs.len()];
    for (o, &(_, r)) in out.iter().enumerate() {
        position[r] = o;
    }
    let mut groups = vec![0; end - start];
    for (r, &(f, l)) in runs.iter().enumerate() {
        for &item in &perm[f..=l] {
            groups[item - start] = position[r];
        }
    }
    Uniq { picks: out.into_iter().map(|(pick, _)| pick).collect(), groups }
}

/// `unique` of the items `start..start + count(dims)`; index outputs are relative to `start`.
fn unique_range<T: SetItems + ?Sized>(items: &T, start: usize, dims: (usize, usize), opts: &SetOptions) -> SetResult {
    let n = count_of(dims, opts.rows);
    if n == 0 {
        let dims = if !opts.rows && (dims.0 > 0 || dims.1 > 0) { (0, 1) } else { dims };
        return SetResult { picks: vec![], dims, first: empty(), second: empty() };
    }
    if n == 1 {
        let one = crate::scalar(1.0);
        return SetResult { picks: vec![start], dims, first: one.clone(), second: one };
    }
    let u = uniq(items, start, start + n, opts.stable, opts.last);
    let is_row = !opts.rows && dims.0 == 1;
    let index_rows = opts.legacy && is_row;
    SetResult {
        dims: result_dims(u.picks.len(), is_row, opts, dims.1),
        first: index_vector(u.picks.iter().map(|&p| (p - start + 1) as f64).collect(), index_rows),
        second: index_vector(u.groups.iter().map(|&g| (g + 1) as f64).collect(), index_rows),
        picks: u.picks,
    }
}

/// Octave `[y, i, j] = unique(x, ...)` over `items` (all of them; `dims` is the shape of `x`).
pub fn unique_items<T: SetItems + ?Sized>(items: &T, dims: (usize, usize), opts: &SetOptions) -> SetResult {
    unique_range(items, 0, dims, opts)
}

/// Selects the elements of the index vector `m` mapped by `keep`, keeping its orientation.
fn filter_index(m: &Matrix, keep: impl Fn(f64) -> Option<f64>) -> Matrix {
    let values: Vec<f64> = m.iter().filter_map(|&v| keep(v)).collect();
    if m.dim() == (1, 1) || m.is_empty() {
        return if values.is_empty() { empty() } else { col(values) };
    }
    index_vector(values, m.nrows() == 1)
}

/// Octave `[c, ia, ib] = union(a, b, ...)`; `items` holds the items of `a` followed by `b`.
pub fn union_items<T: SetItems + ?Sized>(items: &T, a: (usize, usize), b: (usize, usize), opts: &SetOptions) -> SetResult {
    let (na, nb) = (count_of(a, opts.rows), count_of(b, opts.rows));
    let as_row = row_vector_output(a, b, opts.legacy);
    let ydims = result_dims(na + nb, as_row, opts, rows_cols(a, b));
    let u = unique_range(items, 0, ydims, opts);
    let na_f = na as f64;
    SetResult {
        first: filter_index(&u.first, |v| (v <= na_f).then_some(v)),
        second: filter_index(&u.first, |v| (v > na_f).then_some(v - na_f)),
        picks: u.picks,
        dims: u.dims,
    }
}

/// Finds, for item `p`, the first (or last) item among `sorted` (sorted by `order`) equal to it.
fn find_match<T: SetItems + ?Sized>(items: &T, sorted: &[usize], p: usize, last: bool) -> Option<usize> {
    let lo = sorted.partition_point(|&q| items.order(q, p) == Ordering::Less);
    let hi = sorted.partition_point(|&q| items.order(q, p) != Ordering::Greater);
    let run = &sorted[lo..hi];
    if last {
        run.iter().rev().copied().find(|&q| items.same(q, p))
    } else {
        run.iter().copied().find(|&q| items.same(q, p))
    }
}

fn sorted_range<T: SetItems + ?Sized>(items: &T, mut idx: Vec<usize>) -> Vec<usize> {
    idx.sort_by(|&i, &j| items.order(i, j));
    idx
}

fn values_of(m: &Matrix) -> Vec<usize> {
    m.iter().map(|&v| v as usize).collect()
}

/// Octave `[c, ia, ib] = intersect(a, b, ...)`; `items` holds the items of `a` followed by `b`.
pub fn intersect_items<T: SetItems + ?Sized>(items: &T, a: (usize, usize), b: (usize, usize), opts: &SetOptions) -> SetResult {
    let na = count_of(a, opts.rows);
    if a.0 * a.1 == 0 || b.0 * b.1 == 0 {
        return SetResult { picks: vec![], dims: (0, 0), first: empty(), second: empty() };
    }
    let as_row = row_vector_output(a, b, opts.legacy);
    let ua = unique_range(items, 0, a, opts);
    let ub = unique_range(items, na, b, opts);
    let b_sorted = sorted_range(items, ub.picks.clone());
    let (ia_all, ib_all) = (values_of(&ua.first), values_of(&ub.first));
    let mut picks = Vec::new();
    let (mut ia, mut ib) = (Vec::new(), Vec::new());
    for (pos, &p) in ua.picks.iter().enumerate() {
        if let Some(q) = find_match(items, &b_sorted, p, false) {
            picks.push(p);
            ia.push(ia_all[pos] as f64);
            let qpos = ub.picks.iter().position(|&x| x == q).expect("match is a representative of b");
            ib.push(ib_all[qpos] as f64);
        }
    }
    let index_rows = opts.legacy && as_row && !opts.rows;
    SetResult {
        dims: result_dims(picks.len(), as_row, opts, a.1),
        picks,
        first: index_vector(ia, index_rows),
        second: index_vector(ib, index_rows),
    }
}

/// Octave `[c, ia] = setdiff(a, b, ...)`; `items` holds the items of `a` followed by `b`.
pub fn setdiff_items<T: SetItems + ?Sized>(items: &T, a: (usize, usize), b: (usize, usize), opts: &SetOptions) -> SetResult {
    let (na, nb) = (count_of(a, opts.rows), count_of(b, opts.rows));
    let as_row = if opts.legacy { !is_column(a) || !is_column(b) } else { a.0 == 1 };
    let mut u = unique_range(items, 0, a, opts);
    if u.picks.is_empty() || b.0 * b.1 == 0 {
        u.second = empty();
        return u;
    }
    let ub = uniq(items, na, na + nb, false, false);
    let ia_all = values_of(&u.first);
    let mut picks = Vec::new();
    let mut ia = Vec::new();
    for (pos, &p) in u.picks.iter().enumerate() {
        if find_match(items, &ub.picks, p, false).is_none() {
            picks.push(p);
            ia.push(ia_all[pos] as f64);
        }
    }
    let index_rows = !opts.rows && opts.legacy && (as_row || u.first.nrows() == 1);
    SetResult {
        dims: result_dims(picks.len(), as_row, opts, a.1),
        picks,
        first: index_vector(ia, index_rows),
        second: empty(),
    }
}

/// Octave `[c, ia, ib] = setxor(a, b, ...)`; `items` holds the items of `a` followed by `b`.
pub fn setxor_items<T: SetItems + ?Sized>(items: &T, a: (usize, usize), b: (usize, usize), opts: &SetOptions) -> SetResult {
    let na = count_of(a, opts.rows);
    let as_row = row_vector_output(a, b, opts.legacy);
    let ua = unique_range(items, 0, a, opts);
    let ub = unique_range(items, na, b, opts);
    if ua.picks.is_empty() {
        return SetResult { picks: ub.picks, dims: ub.dims, first: ua.first, second: ub.first };
    }
    if ub.picks.is_empty() {
        return SetResult { picks: ua.picks, dims: ua.dims, first: ua.first, second: empty() };
    }
    let a_sorted = sorted_range(items, ua.picks.clone());
    let b_sorted = sorted_range(items, ub.picks.clone());
    let (ia_all, ib_all) = (values_of(&ua.first), values_of(&ub.first));
    // (pick, from_b, one-based source index)
    let mut rest: Vec<(usize, bool, usize)> = Vec::new();
    for (pos, &p) in ua.picks.iter().enumerate() {
        if find_match(items, &b_sorted, p, false).is_none() {
            rest.push((p, false, ia_all[pos]));
        }
    }
    for (pos, &q) in ub.picks.iter().enumerate() {
        if find_match(items, &a_sorted, q, false).is_none() {
            rest.push((q, true, ib_all[pos]));
        }
    }
    if !opts.stable {
        rest.sort_by(|x, y| items.order(x.0, y.0));
    }
    let index_rows = opts.legacy && as_row && !opts.rows;
    let ia = rest.iter().filter(|r| !r.1).map(|r| r.2 as f64).collect();
    let ib = rest.iter().filter(|r| r.1).map(|r| r.2 as f64).collect();
    SetResult {
        dims: result_dims(rest.len(), as_row, opts, rows_cols(a, b)),
        picks: rest.iter().map(|r| r.0).collect(),
        first: index_vector(ia, index_rows),
        second: index_vector(ib, index_rows),
    }
}

/// Octave `[tf, s_idx] = ismember(a, s, ...)`; `items` holds the items of `a` followed by `s`.
/// Element mode returns matrices shaped like `a`; `"rows"` mode returns `rows(a)`x1 columns.
/// The index is the first match in `s` (the last with `"legacy"`), or zero.
pub fn ismember_items<T: SetItems + ?Sized>(items: &T, a: (usize, usize), s: (usize, usize), opts: &SetOptions) -> (Matrix, Matrix) {
    let (na, ns) = (count_of(a, opts.rows), count_of(s, opts.rows));
    let shape = if opts.rows { (a.0, 1) } else { a };
    let mut tf = Matrix::zeros(shape);
    let mut loc = Matrix::zeros(shape);
    if opts.rows && (a.0 * a.1 == 0 || s.0 * s.1 == 0) {
        return (tf, loc);
    }
    let sorted = sorted_range(items, (na..na + ns).collect());
    for i in 0..na {
        if let Some(q) = find_match(items, &sorted, i, opts.last) {
            let (r, c) = if opts.rows { (i, 0) } else { (i % shape.0, i / shape.0) };
            tf[[r, c]] = 1.0;
            loc[[r, c]] = (q - na + 1) as f64;
        }
    }
    (tf, loc)
}

// ---------------------------------------------------------------------------
// Real-matrix front ends
// ---------------------------------------------------------------------------

enum NumItems {
    Elems(Vec<f64>),
    Rows(Vec<Vec<f64>>),
}

fn num_items(parts: &[&Matrix], rows: bool) -> NumItems {
    if rows {
        NumItems::Rows(parts.iter().flat_map(|m| m.rows().into_iter().map(|r| r.to_vec()).collect::<Vec<_>>()).collect())
    } else {
        NumItems::Elems(parts.iter().flat_map(|m| m.t().iter().copied().collect::<Vec<_>>()).collect())
    }
}

/// Builds a value matrix of shape `res.dims` from the picked items.
fn build(items: &NumItems, res: &SetResult) -> Matrix {
    match items {
        NumItems::Elems(v) => {
            let (r, c) = res.dims;
            let data: Vec<f64> = res.picks.iter().map(|&p| v[p]).collect();
            Matrix::from_shape_vec((c, r), data).map(|m| m.reversed_axes()).unwrap_or_else(|_| empty())
        }
        NumItems::Rows(rows) => {
            let mut m = Matrix::zeros(res.dims);
            for (i, &p) in res.picks.iter().enumerate() {
                for (j, &x) in rows[p].iter().enumerate() {
                    m[[i, j]] = x;
                }
            }
            m
        }
    }
}

fn check_rows(name: &str, a: &Matrix, b: &Matrix, opts: &SetOptions) -> Result<()> {
    if opts.rows && a.ncols() != b.ncols() && !a.is_empty() && !b.is_empty() {
        return Err(Error::new(format!("{name}: number of columns in A and B must match")));
    }
    Ok(())
}

/// Runs the set operation `name` on real matrices with options and returns all outputs:
/// `[y, i, j]` for `unique`, `[c, ia, ib]` for `union`/`intersect`/`setxor`, `[c, ia]` for
/// `setdiff` and `[tf, s_idx]` for `ismember`. `b` is required except for `unique`.
pub fn set_op(name: &str, a: &Matrix, b: Option<&Matrix>, opts: &SetOptions) -> Result<Vec<Matrix>> {
    let empty_b = empty();
    let b = b.unwrap_or(&empty_b);
    check_rows(name, a, b, opts)?;
    let items = num_items(&[a, b], opts.rows);
    let (ad, bd) = (a.dim(), b.dim());
    macro_rules! with_items {
        ($it:ident => $e:expr) => {
            match &items {
                NumItems::Elems(v) => {
                    let $it = &v[..];
                    $e
                }
                NumItems::Rows(r) => {
                    let $it = &r[..];
                    $e
                }
            }
        };
    }
    if name == "ismember" {
        let (tf, loc) = with_items!(it => ismember_items(it, ad, bd, opts));
        return Ok(vec![tf, loc]);
    }
    let res = match name {
        "unique" => with_items!(it => unique_items(it, ad, opts)),
        "union" => with_items!(it => union_items(it, ad, bd, opts)),
        "intersect" => with_items!(it => intersect_items(it, ad, bd, opts)),
        "setdiff" => with_items!(it => setdiff_items(it, ad, bd, opts)),
        "setxor" => with_items!(it => setxor_items(it, ad, bd, opts)),
        _ => return Err(Error::new(format!("'{name}' is not a set operation"))),
    };
    let mut out = vec![build(&items, &res), res.first];
    if name != "setdiff" {
        out.push(res.second);
    }
    Ok(out)
}

fn default_op(name: &str, a: &Matrix, b: Option<&Matrix>) -> Vec<Matrix> {
    set_op(name, a, b, &SetOptions::default()).expect("default element-wise set operations cannot fail")
}

/// Return the sorted unique elements of `a`: a row vector for a row-vector input,
/// otherwise a column vector. NaNs remain distinct; signed zeros compare equal.
pub fn unique(a: &Matrix) -> Matrix {
    default_op("unique", a, None).remove(0)
}

/// Return sorted unique elements and the column vector of their first one-based
/// column-major source indices.
pub fn unique_with_indices(a: &Matrix) -> (Matrix, Matrix) {
    let mut r = default_op("unique", a, None);
    let i = r.remove(1);
    (r.remove(0), i)
}

/// Return the sorted union of the elements in `a` and `b` (a row only when both are rows).
pub fn union(a: &Matrix, b: &Matrix) -> Matrix {
    default_op("union", a, Some(b)).remove(0)
}

/// Return the sorted elements common to `a` and `b` (a row only when both are rows).
pub fn intersect(a: &Matrix, b: &Matrix) -> Matrix {
    default_op("intersect", a, Some(b)).remove(0)
}

/// Return the sorted unique elements of `a` that are not in `b` (oriented like `a`).
pub fn setdiff(a: &Matrix, b: &Matrix) -> Matrix {
    default_op("setdiff", a, Some(b)).remove(0)
}

/// Return the sorted elements present in exactly one of `a` and `b`.
pub fn setxor(a: &Matrix, b: &Matrix) -> Matrix {
    default_op("setxor", a, Some(b)).remove(0)
}

/// Test whether each element of `a` occurs in `s`: `(tf, s_idx)` shaped like `a`, with the
/// first matching one-based column-major index into `s` (zero when absent).
pub fn ismember(a: &Matrix, s: &Matrix) -> (Matrix, Matrix) {
    let mut r = default_op("ismember", a, Some(s));
    let loc = r.remove(1);
    (r.remove(0), loc)
}

/// Subset membership masks for `powerset`: for `n` elements, the `2^n` subsets in Octave
/// order (subset `m` holds element `i` when bit `i` of `m` is set), as zero-based indices.
pub fn powerset_indices(n: usize) -> Result<Vec<Vec<usize>>> {
    if n > 32 {
        return Err(Error::new("powerset: not implemented for more than 32 elements"));
    }
    if n > 24 {
        return Err(Error::new("powerset: out of memory or dimension too large for Octave's index type"));
    }
    Ok((0..1u64 << n).map(|m| (0..n).filter(|i| m >> i & 1 == 1).collect()).collect())
}

/// Options for [`uniquetol`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct UniqueTolOptions {
    /// Relative tolerance (default `1e-12`).
    pub tol: Option<f64>,
    /// `"ByRows"`: compare rows with a per-column tolerance.
    pub by_rows: bool,
    /// `"DataScale"`: replaces `max(abs(A(:)))` (scalar, or one value per column with rows).
    pub data_scale: Option<Vec<f64>>,
}

/// Result of [`uniquetol`].
#[derive(Clone, Debug, PartialEq)]
pub struct UniqueTolResult {
    /// The unique values (or rows).
    pub c: Matrix,
    /// Column of one-based source indices with `c = A(ia)` (or `A(ia, :)`).
    pub ia: Matrix,
    /// All one-based source indices of each group (`"OutputAllIndices"`).
    pub ia_all: Vec<Vec<usize>>,
    /// Column of group numbers with `A(:) = c(ic)` (or `A = c(ic, :)`).
    pub ic: Matrix,
}

/// Octave `uniquetol(A, tol, ...)`: unique values within `tol * max(abs(A(:)))`.
///
/// Values are sorted and grouped greedily from the smallest: a value joins the current group
/// when it is within the absolute tolerance of the group's first (smallest) value. NaNs stay
/// distinct and are appended last; infinities only match equal infinities. With `by_rows`
/// the rows are sorted and each unassigned row collects every row whose components all lie
/// within the tolerance (Octave's algorithm).
pub fn uniquetol(a: &Matrix, opts: &UniqueTolOptions) -> Result<UniqueTolResult> {
    let tol = opts.tol.unwrap_or(1e-12);
    if let Some(ds) = &opts.data_scale {
        if ds.iter().any(|&x| x < 0.0 || x.is_nan()) {
            return Err(Error::new("uniquetol: DataScale must be a positive floating point scalar or vector, without NaNs"));
        }
        if ds.len() != 1 && (!opts.by_rows || ds.len() != a.ncols()) {
            return Err(Error::new("uniquetol: invalid DataScale size"));
        }
    }
    let (nr, nc) = a.dim();
    if a.is_empty() {
        if opts.by_rows {
            let ones = Matrix::from_elem((nr, 1), 1.0);
            return Ok(UniqueTolResult { c: a.clone(), ia: ones.clone(), ia_all: vec![], ic: ones });
        }
        let c = if nr == 1 { Matrix::zeros((1, 0)) } else { Matrix::zeros((0, 1)) };
        return Ok(UniqueTolResult { c, ia: Matrix::zeros((0, 1)), ia_all: vec![], ic: Matrix::zeros((0, 1)) });
    }
    let default_scale = a.iter().filter(|x| !x.is_infinite() && !x.is_nan()).fold(0.0f64, |m, x| m.max(x.abs()));
    let scale = |j: usize| match &opts.data_scale {
        Some(ds) if ds.len() > 1 => ds[j],
        Some(ds) => ds[0],
        None => default_scale,
    };
    if opts.by_rows {
        let rows: Vec<Vec<f64>> = a.rows().into_iter().map(|r| r.to_vec()).collect();
        let srt = sorted_range(&rows[..], (0..nr).collect());
        let tolv: Vec<f64> = (0..nc).map(|j| tol * scale(j)).collect();
        let sorted: Vec<&Vec<f64>> = srt.iter().map(|&i| &rows[i]).collect();
        let mut group = vec![0usize; nr];
        let (mut reps, mut all) = (Vec::new(), Vec::new());
        for i in 0..nr {
            if group[i] != 0 {
                continue;
            }
            let ri = sorted[i];
            let mut eq: Vec<bool> = sorted
                .iter()
                .map(|r| r.iter().zip(ri).zip(&tolv).all(|((x, y), t)| (x - y).abs() <= *t))
                .collect();
            eq[i] = eq[i] || ri.iter().any(|x| !x.is_finite());
            let members: Vec<usize> = (0..nr).filter(|&k| eq[k]).collect();
            let mut src: Vec<usize> = members.iter().map(|&k| srt[k] + 1).collect();
            src.sort_unstable();
            all.push(src);
            reps.push(members[0]);
            for &k in &members {
                group[k] = reps.len();
            }
        }
        let mut c = Matrix::zeros((reps.len(), nc));
        for (i, &k) in reps.iter().enumerate() {
            for j in 0..nc {
                c[[i, j]] = sorted[k][j];
            }
        }
        let mut ic = vec![0.0; nr];
        for (pos, &orig) in srt.iter().enumerate() {
            ic[orig] = group[pos] as f64;
        }
        let ia = col(reps.iter().map(|&k| (srt[k] + 1) as f64).collect());
        return Ok(UniqueTolResult { c, ia, ia_all: all, ic: col(ic) });
    }
    let t = tol * scale(0);
    let values: Vec<f64> = a.t().iter().copied().collect();
    let n = values.len();
    let order = sorted_range(&values[..], (0..n).filter(|&i| !values[i].is_nan()).collect());
    let mut reps: Vec<usize> = Vec::new();
    let mut all: Vec<Vec<usize>> = Vec::new();
    let mut ic = vec![0.0; n];
    for &i in &order {
        let v = values[i];
        let joins = reps.last().is_some_and(|&r| {
            let rv = values[r];
            v == rv || (v.is_finite() && rv.is_finite() && v - rv <= t)
        });
        if !joins {
            reps.push(i);
            all.push(Vec::new());
        }
        all.last_mut().expect("group exists").push(i + 1);
        ic[i] = reps.len() as f64;
    }
    for (i, v) in values.iter().enumerate() {
        if v.is_nan() {
            reps.push(i);
            all.push(vec![i + 1]);
            ic[i] = reps.len() as f64;
        }
    }
    for g in &mut all {
        g.sort_unstable();
    }
    let cv: Vec<f64> = reps.iter().map(|&i| values[i]).collect();
    Ok(UniqueTolResult {
        c: index_vector(cv, nr == 1),
        ia: col(reps.iter().map(|&i| (i + 1) as f64).collect()),
        ia_all: all,
        ic: col(ic),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{array, from_rows};

    fn opts(caller: &str, o: &[&str]) -> SetOptions {
        SetOptions::parse(caller, o).unwrap()
    }

    fn run(name: &str, a: &Matrix, b: Option<&Matrix>, o: &[&str]) -> Vec<Matrix> {
        set_op(name, a, b, &opts(name, o)).unwrap()
    }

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
    fn unique_options_match_octave() {
        let r = run("unique", &row(vec![1.0, 1.0, 2.0, 3.0, 3.0, 3.0, 4.0]), None, &[]);
        assert_eq!(r[0], row(vec![1.0, 2.0, 3.0, 4.0]));
        assert_eq!(r[1], col(vec![1.0, 3.0, 4.0, 7.0]));
        assert_eq!(r[2], col(vec![1.0, 1.0, 2.0, 3.0, 3.0, 3.0, 4.0]));
        let r = run("unique", &row(vec![4.0, 4.0, 2.0, 2.0, 2.0, 3.0, 1.0]), None, &["stable"]);
        assert_eq!(r[0], row(vec![4.0, 2.0, 3.0, 1.0]));
        assert_eq!(r[1], col(vec![1.0, 3.0, 6.0, 7.0]));
        assert_eq!(r[2], col(vec![1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 4.0]));
        let r = run("unique", &col(vec![1.0, 1.0, 2.0, 3.0, 3.0, 3.0, 4.0]), None, &["last"]);
        assert_eq!(r[1], col(vec![2.0, 3.0, 6.0, 7.0]));
        let r = run("unique", &row(vec![1.0, 1.0, 2.0, 3.0, 3.0, 3.0, 4.0]), None, &["legacy"]);
        assert_eq!(r[1], row(vec![2.0, 3.0, 6.0, 7.0]));
        assert_eq!(r[2], row(vec![1.0, 1.0, 2.0, 3.0, 3.0, 3.0, 4.0]));
        let a = array![[3.0, 2.0, 1.0, 2.0], [1.0, 2.0, 2.0, 1.0]];
        let r = run("unique", &a, None, &["stable"]);
        assert_eq!(r[0], col(vec![3.0, 1.0, 2.0]));
        assert_eq!(r[2], col(vec![1.0, 2.0, 3.0, 3.0, 2.0, 3.0, 3.0, 2.0]));
    }

    #[test]
    fn unique_rows() {
        let a = array![[7.0, 9.0, 7.0], [0.0, 0.0, 0.0], [7.0, 9.0, 7.0], [5.0, 5.0, 5.0], [1.0, 4.0, 5.0]];
        let r = run("unique", &a, None, &["rows", "legacy"]);
        assert_eq!(r[0], array![[0.0, 0.0, 0.0], [1.0, 4.0, 5.0], [5.0, 5.0, 5.0], [7.0, 9.0, 7.0]]);
        assert_eq!(r[1], col(vec![2.0, 5.0, 4.0, 3.0]));
        assert_eq!(r[2], col(vec![4.0, 1.0, 4.0, 3.0, 2.0]));
        let r = run("unique", &array![[4.0, 5.0, 6.0], [1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], None, &["rows", "stable"]);
        assert_eq!(r[0], array![[4.0, 5.0, 6.0], [1.0, 2.0, 3.0]]);
        assert_eq!(r[2], col(vec![1.0, 2.0, 1.0]));
        assert_eq!(run("unique", &Matrix::zeros((1, 0)), None, &["rows"])[0].dim(), (1, 0));
    }

    #[test]
    fn option_validation_messages() {
        let e = SetOptions::parse("unique", &["first", "last"]).unwrap_err();
        assert!(e.0.contains("cannot specify both \"first\" and \"last\""));
        assert!(SetOptions::parse("unique", &["middle"]).unwrap_err().0.contains("invalid option"));
        assert!(SetOptions::parse("union", &["columns"]).unwrap_err().0.contains("invalid option: columns"));
        assert!(SetOptions::parse("union", &["sorted", "stable"]).unwrap_err().0.contains("only one of"));
        assert!(SetOptions::parse("ismember", &["ROWS"]).unwrap().rows);
        let e = set_op("union", &array![[1.0, 2.0]], Some(&crate::scalar(1.0)), &opts("union", &["rows"])).unwrap_err();
        assert!(e.0.contains("number of columns in A and B must match"));
    }

    #[test]
    fn union_index_outputs_and_legacy() {
        let r = run("union", &row(vec![1.0, 4.0, 2.0]), Some(&row(vec![2.0, 3.0, 5.0])), &[]);
        assert_eq!(r[1], col(vec![1.0, 3.0, 2.0]));
        assert_eq!(r[2], col(vec![2.0, 3.0]));
        let (a, b) = (row(vec![5.0, 7.0, 1.0]), row(vec![3.0, 1.0, 1.0]));
        let r = run("union", &a, Some(&b), &[]);
        assert_eq!(r[0], row(vec![1.0, 3.0, 5.0, 7.0]));
        assert_eq!(r[1], col(vec![3.0, 1.0, 2.0]));
        assert_eq!(r[2], col(vec![1.0]));
        let r = run("union", &a, Some(&b), &["legacy"]);
        assert_eq!(r[1], row(vec![1.0, 2.0]));
        assert_eq!(r[2], row(vec![3.0, 1.0]));
        let r = run("union", &row(vec![3.0, 1.0, 4.0, 1.0, 5.0]), Some(&col(vec![1.0, 2.0, 3.0, 4.0])), &["stable"]);
        assert_eq!(r[0], col(vec![3.0, 1.0, 4.0, 5.0, 2.0]));
        assert_eq!(r[1], col(vec![1.0, 2.0, 3.0, 5.0]));
        assert_eq!(r[2], col(vec![2.0]));
        let (a, b) = (array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [3.0, 4.0], [7.0, 8.0]], array![[3.0, 4.0], [7.0, 8.0], [9.0, 10.0]]);
        let r = run("union", &a, Some(&b), &["rows", "legacy"]);
        assert_eq!(r[0], array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0], [9.0, 10.0]]);
        assert_eq!(r[1], col(vec![1.0, 3.0]));
        assert_eq!(r[2], col(vec![1.0, 2.0, 3.0]));
    }

    #[test]
    fn intersect_index_outputs() {
        let r = run("intersect", &row(vec![1.0, 2.0, 3.0]), Some(&row(vec![3.0, 1.0])), &[]);
        assert_eq!(r[0], row(vec![1.0, 3.0]));
        assert_eq!(r[1], col(vec![1.0, 3.0]));
        assert_eq!(r[2], col(vec![2.0, 1.0]));
        let a = row(vec![3.0, 2.0, 4.0, 5.0, 7.0, 6.0, 5.0, 1.0, 0.0, 13.0, 13.0]);
        let b = row(vec![3.0, 5.0, 12.0, 1.0, 1.0, 7.0]);
        let r = run("intersect", &a, Some(&b), &["stable"]);
        assert_eq!(r[0], row(vec![3.0, 5.0, 7.0, 1.0]));
        assert_eq!(r[1], col(vec![1.0, 4.0, 5.0, 8.0]));
        assert_eq!(r[2], col(vec![1.0, 2.0, 6.0, 4.0]));
        let r = run("intersect", &row(vec![7.0, 1.0, 7.0, 7.0, 4.0]), Some(&row(vec![7.0, 0.0, 4.0, 4.0, 0.0])), &["legacy"]);
        assert_eq!(r[1], row(vec![5.0, 4.0]));
        assert_eq!(r[2], row(vec![4.0, 1.0]));
        let a = array![[1.0, 1.0, 2.0], [1.0, 4.0, 5.0], [2.0, 1.0, 7.0]];
        let b = array![[1.0, 4.0, 5.0], [2.0, 3.0, 4.0], [1.0, 1.0, 2.0], [9.0, 8.0, 7.0]];
        let r = run("intersect", &a, Some(&b), &["rows"]);
        assert_eq!(r[0], array![[1.0, 1.0, 2.0], [1.0, 4.0, 5.0]]);
        assert_eq!(r[1], col(vec![1.0, 2.0]));
        assert_eq!(r[2], col(vec![3.0, 1.0]));
    }

    #[test]
    fn setdiff_and_setxor_index_outputs() {
        let (a, b) = (row(vec![3.0, 6.0, 2.0, 1.0, 5.0, 1.0, 1.0]), row(vec![2.0, 4.0, 6.0]));
        let r = run("setdiff", &a, Some(&b), &[]);
        assert_eq!(r[0], row(vec![1.0, 3.0, 5.0]));
        assert_eq!(r[1], col(vec![4.0, 1.0, 5.0]));
        assert_eq!(r.len(), 2);
        assert_eq!(run("setdiff", &a, Some(&b), &["legacy"])[1], row(vec![7.0, 1.0, 5.0]));
        let r = run("setdiff", &row(vec![5.0, 1.0, 4.0, 1.0, 3.0]), Some(&col(vec![1.0, 2.0, 4.0])), &["stable"]);
        assert_eq!(r[0], row(vec![5.0, 3.0]));
        assert_eq!(r[1], col(vec![1.0, 5.0]));
        let r = run("setxor", &row(vec![3.0, 1.0, 4.0, 1.0, 5.0]), Some(&col(vec![1.0, 2.0, 3.0, 4.0])), &[]);
        assert_eq!(r[0], col(vec![2.0, 5.0]));
        assert_eq!(r[1], col(vec![5.0]));
        assert_eq!(r[2], col(vec![2.0]));
        let r = run("setxor", &row(vec![3.0, 1.0, 4.0, 1.0, 5.0]), Some(&col(vec![1.0, 2.0, 3.0, 4.0])), &["stable"]);
        assert_eq!(r[0], col(vec![5.0, 2.0]));
        let r = run("setxor", &row(vec![5.0, 1.0, 3.0, 3.0, 3.0]), Some(&row(vec![4.0, 1.0, 2.0, 2.0])), &["legacy"]);
        assert_eq!(r[0], row(vec![2.0, 3.0, 4.0, 5.0]));
        assert_eq!(r[1], row(vec![5.0, 1.0]));
        assert_eq!(r[2], row(vec![4.0, 1.0]));
        let r = run("setxor", &row(vec![3.0, 1.0]), Some(&empty()), &[]);
        assert_eq!(r[0], row(vec![1.0, 3.0]));
        assert_eq!(r[1], col(vec![2.0, 1.0]));
        assert!(r[2].is_empty());
    }

    #[test]
    fn ismember_forms() {
        let a = array![[3.0, 8.0], [1.0, 3.0]];
        let s = array![[1.0, 3.0], [3.0, 7.0]];
        let (tf, indices) = ismember(&a, &s);
        assert_eq!(tf, array![[1.0, 0.0], [1.0, 1.0]]);
        assert_eq!(indices, array![[2.0, 0.0], [1.0, 2.0]]);
        let r = run("ismember", &row(vec![5.0, 3.0, 4.0, 2.0]), Some(&row(vec![2.0, 4.0, 4.0, 4.0, 6.0, 8.0])), &["legacy"]);
        assert_eq!(r[1], row(vec![0.0, 0.0, 4.0, 1.0]));
        let a = from_rows(vec![vec![1.0, 2.0, 3.0], vec![5.0, 6.0, 7.0], vec![4.0, 5.0, 6.0]]).unwrap();
        let s = from_rows((0..5).map(|k| vec![k as f64, k as f64 + 1.0, k as f64 + 2.0]).collect()).unwrap();
        let r = run("ismember", &a, Some(&s), &["rows"]);
        assert_eq!(r[0], col(vec![1.0, 0.0, 1.0]));
        assert_eq!(r[1], col(vec![2.0, 0.0, 5.0]));
    }

    #[test]
    fn nan_and_signed_zero_follow_octave_set_equality() {
        let nan = f64::NAN;
        let a = row(vec![0.0, -0.0, nan, nan, f64::INFINITY]);
        let unique_values = unique(&a);
        assert_eq!(unique_values.len(), 4);
        assert!(!unique_values[[0, 0]].is_sign_negative());
        assert!(unique_values[[0, 1]].is_infinite());
        assert!(unique_values[[0, 2]].is_nan() && unique_values[[0, 3]].is_nan());
        let stable = run("unique", &row(vec![1.0, nan, f64::INFINITY, nan, f64::INFINITY]), None, &["stable"]);
        assert_eq!(stable[0].len(), 4);
        assert!(stable[0][[0, 1]].is_nan() && stable[0][[0, 3]].is_nan());
        assert_eq!(intersect(&row(vec![1.0, nan]), &row(vec![nan, nan, 5.0])).dim(), (1, 0));
        let diff = setdiff(&row(vec![nan, -0.0]), &row(vec![nan]));
        assert_eq!(diff[[0, 0]], -0.0);
        assert!(diff[[0, 1]].is_nan());
        let xor = setxor(&row(vec![5.0, nan, nan]), &row(vec![nan, nan, 5.0]));
        assert_eq!(xor.dim(), (1, 4));
        assert!(xor.iter().all(|x| x.is_nan()));
        let (tf, idx) = ismember(&row(vec![nan, -0.0]), &row(vec![0.0, nan, nan]));
        assert_eq!(tf, row(vec![0.0, 1.0]));
        assert_eq!(idx, row(vec![0.0, 1.0]));
    }

    #[test]
    fn empty_inputs_keep_operation_orientation_and_ismember_shape() {
        let empty_row = Matrix::zeros((1, 0));
        let empty_column = Matrix::zeros((0, 1));
        assert_eq!(unique(&empty_row).dim(), (0, 1));
        assert_eq!(unique(&empty()).dim(), (0, 0));
        assert_eq!(union(&empty_row, &row(vec![1.0])).dim(), (1, 1));
        assert_eq!(union(&empty_row, &empty_column).dim(), (0, 1));
        assert_eq!(intersect(&empty(), &row(vec![1.0])).dim(), (0, 0));
        assert_eq!(setdiff(&empty_row, &row(vec![1.0])).dim(), (0, 1));
        let (tf, idx) = ismember(&empty_column, &row(vec![1.0]));
        assert_eq!(tf.dim(), (0, 1));
        assert_eq!(idx.dim(), (0, 1));
    }

    #[test]
    fn string_items_share_the_engine() {
        let items: Vec<String> = ["Foo", "Bar", "Foo"].iter().map(|s| s.to_string()).collect();
        let r = unique_items(&items[..], (1, 3), &SetOptions::default());
        assert_eq!(r.picks, vec![1, 0]);
        assert_eq!(r.dims, (1, 2));
        let r = unique_items(&items[..], (1, 3), &opts("unique", &["stable"]));
        assert_eq!(r.picks, vec![0, 1]);
    }

    #[test]
    fn powerset_order() {
        assert_eq!(powerset_indices(2).unwrap(), vec![vec![], vec![0], vec![1], vec![0, 1]]);
        assert!(powerset_indices(33).unwrap_err().0.contains("more than 32"));
    }

    #[test]
    fn uniquetol_values_rows_and_nan() {
        let x = row(vec![1.0, 1.0 + 1e-14, 2.0, 3.0, 3.0 + 1e-13]);
        let r = uniquetol(&x, &UniqueTolOptions::default()).unwrap();
        assert_eq!(r.c, row(vec![1.0, 2.0, 3.0]));
        assert_eq!(r.ia, col(vec![1.0, 3.0, 4.0]));
        assert_eq!(r.ic, col(vec![1.0, 1.0, 2.0, 3.0, 3.0]));
        let x: Vec<f64> = (0..=44).map(|k| 1.0 + 0.045 * k as f64).collect();
        let o = UniqueTolOptions { tol: Some(0.1), data_scale: Some(vec![1.0]), ..Default::default() };
        let r = uniquetol(&row(x), &o).unwrap();
        let first: Vec<f64> = r.c.iter().take(4).copied().collect();
        assert!(first.iter().zip([1.0, 1.135, 1.27, 1.405]).all(|(a, b)| (a - b).abs() < 1e-12));
        let r = uniquetol(&row(vec![f64::NEG_INFINITY, 1.0, f64::NAN, f64::INFINITY, f64::NAN, f64::INFINITY]), &UniqueTolOptions::default()).unwrap();
        assert_eq!(r.c.len(), 5);
        assert_eq!(r.c[[0, 2]], f64::INFINITY);
        assert!(r.c[[0, 3]].is_nan());
        let a = array![[1.0, 1.0, 2.0], [1.0, 0.0, 1.0], [1.0, 1.0, 2.0 + 10.0 * f64::EPSILON]];
        let o = UniqueTolOptions { by_rows: true, ..Default::default() };
        let r = uniquetol(&a, &o).unwrap();
        assert_eq!(r.c, array![[1.0, 0.0, 1.0], [1.0, 1.0, 2.0]]);
        assert_eq!(r.ia, col(vec![2.0, 1.0]));
        assert_eq!(r.ic, col(vec![2.0, 1.0, 2.0]));
        assert_eq!(r.ia_all, vec![vec![2], vec![1, 3]]);
        assert_eq!(uniquetol(&Matrix::zeros((1, 0)), &UniqueTolOptions::default()).unwrap().c.dim(), (1, 0));
    }
}
