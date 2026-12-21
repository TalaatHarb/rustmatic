//! Set operations with options and index outputs (`rows`, `stable`, cell arrays of strings, char sets) and `powerset`, plus root-finding forms that need interpreter values (complex `polyeig`, solver output structs).

use super::*;
use rustmatic::set_extra::{self as sets, SetOptions, SetResult};

/// Builtins handled (at least partly) by this module; used by `exist` and `which`-style queries.
pub(super) const SETS_BUILTINS: &[&str] =
    &["unique", "union", "intersect", "setdiff", "setxor", "ismember", "powerset", "uniquetol", "polyeig", "poly"];

fn err<T>(msg: impl Into<String>) -> RResult<T> {
    Err(ScriptError::runtime(msg.into()))
}

/// A set-operation operand: real data (possibly char codes) or a cell array of strings.
#[derive(Clone)]
enum Operand {
    Num { m: Matrix, is_char: bool },
    Strs { items: Vec<String>, dims: (usize, usize) },
}

fn char_codes(s: &str) -> Matrix {
    if s.is_empty() {
        Matrix::zeros((0, 0))
    } else {
        rustmatic::row(s.chars().map(|c| c as u32 as f64).collect())
    }
}

fn codes_text(m: &Matrix) -> String {
    m.iter().map(|&c| char::from_u32(c as u32).unwrap_or('?')).collect()
}

/// Classifies a value; `Ok(None)` means the value is of a kind this module leaves to the
/// generic dispatch (complex, function handles, structs).
fn operand(v: &Value, cell_err: &str) -> RResult<Option<Operand>> {
    Ok(Some(match v {
        Value::Num(m) => Operand::Num { m: m.clone(), is_char: false },
        Value::Str(s) => Operand::Num { m: char_codes(s), is_char: true },
        Value::Cell(c) => {
            let mut items = Vec::with_capacity(c.data.len());
            for e in &c.data {
                match e {
                    Value::Str(s) => items.push(s.clone()),
                    _ => return err(cell_err),
                }
            }
            Operand::Strs { items, dims: (c.rows, c.cols) }
        }
        _ => return Ok(None),
    }))
}

fn options(name: &str, args: &[Value]) -> RResult<Vec<String>> {
    args.iter()
        .map(|v| match v {
            Value::Str(s) => Ok(s.clone()),
            _ => err(format!("{name}: options must be strings")),
        })
        .collect()
}

/// Octave `validsetargs`: a char operand next to a cellstr becomes a 1x1 cellstr and an
/// empty numeric operand becomes an empty cell; other mixes with cells are errors.
fn harmonize(name: &str, a: Operand, b: Operand) -> RResult<(Operand, Operand)> {
    let to_cell = |o: Operand| -> RResult<Operand> {
        match o {
            Operand::Num { m, is_char: true } => Ok(Operand::Strs { items: vec![codes_text(&m)], dims: (1, 1) }),
            Operand::Num { m, is_char: false } if m.is_empty() => Ok(Operand::Strs { items: vec![], dims: (0, 0) }),
            Operand::Num { .. } => err(format!("{name}: cell array of strings cannot be combined with a nonstring value")),
            s => Ok(s),
        }
    };
    match (&a, &b) {
        (Operand::Strs { .. }, Operand::Num { .. }) => Ok((a, to_cell(b)?)),
        (Operand::Num { .. }, Operand::Strs { .. }) => Ok((to_cell(a)?, b)),
        _ => Ok((a, b)),
    }
}

fn cell_from(items: &[String], res: &SetResult) -> Value {
    let data = res.picks.iter().map(|&p| Value::Str(items[p].clone())).collect();
    Value::Cell(CellArray { rows: res.dims.0, cols: res.dims.1, data })
}

/// Turns a char-typed numeric result back into a string when it is a row (or empty).
fn maybe_text(m: Matrix, is_char: bool) -> Value {
    if is_char && (m.nrows() <= 1 || m.is_empty()) {
        Value::Str(codes_text(&m))
    } else {
        Value::Num(m)
    }
}

fn max_outputs(name: &str) -> usize {
    if matches!(name, "setdiff" | "ismember") { 2 } else { 3 }
}

impl Interpreter {
    /// Returns `Ok(None)` when `name` (or this argument form) is not handled here, so the
    /// remaining dispatch chain runs.
    pub(super) fn call_sets(&mut self, name: &str, args: &[Value], nargout: usize) -> RResult<Option<Vec<Value>>> {
        if !SETS_BUILTINS.contains(&name) {
            return Ok(None);
        }
        match name {
            "powerset" => self.powerset(args).map(Some),
            "uniquetol" => uniquetol(args, nargout).map(Some),
            "polyeig" => polyeig(args, nargout).map(Some),
            "poly" => match args {
                [Value::Cx(c)] if nargout <= 1 => Ok(Some(vec![Value::from_complex(rustmatic::roots_extra::poly_cx(c)?)])),
                _ => Ok(None),
            },
            _ => set_operation(name, args, nargout),
        }
    }

    fn powerset(&mut self, args: &[Value]) -> RResult<Vec<Value>> {
        if args.is_empty() || args.len() > 2 {
            return err("Invalid call to powerset");
        }
        let by_rows = match args.get(1) {
            None => false,
            Some(Value::Str(s)) if s.eq_ignore_ascii_case("rows") => true,
            Some(_) => return err("powerset: optional second argument must be \"rows\""),
        };
        let x = match operand(&args[0], "powerset: cell arrays can only be used for character strings")? {
            Some(x) => x,
            None => return err("powerset: A must be a numeric array, char array or cell array of strings"),
        };
        let opts = SetOptions { rows: by_rows, ..SetOptions::default() };
        let mut elems: Vec<Value> = Vec::new();
        let as_row;
        match x {
            Operand::Strs { items, dims } => {
                if by_rows {
                    return err("powerset: \"rows\" not valid for cell arrays");
                }
                let u = sets::unique_items(&items[..], dims, &opts);
                let n = u.picks.len();
                if n == 0 {
                    return Ok(vec![Value::Cell(CellArray::new(0, 0))]);
                }
                as_row = u.dims.0 == 1;
                for subset in sets::powerset_indices(n)? {
                    let data: Vec<Value> = subset.iter().map(|&i| Value::Str(items[u.picks[i]].clone())).collect();
                    elems.push(Value::Cell(if as_row { CellArray::row(data) } else { CellArray::column(data) }));
                }
            }
            Operand::Num { m, is_char } => {
                let u = sets::set_op("unique", &m, None, &opts)?.remove(0);
                if u.is_empty() {
                    return Ok(vec![Value::Cell(CellArray::new(0, 0))]);
                }
                if by_rows {
                    as_row = false;
                    for subset in sets::powerset_indices(u.nrows())? {
                        let mut m = Matrix::zeros((subset.len(), u.ncols()));
                        for (i, &r) in subset.iter().enumerate() {
                            m.row_mut(i).assign(&u.row(r));
                        }
                        elems.push(Value::Num(m));
                    }
                } else {
                    as_row = u.nrows() == 1;
                    let values: Vec<f64> = u.iter().copied().collect();
                    for subset in sets::powerset_indices(values.len())? {
                        let v: Vec<f64> = subset.iter().map(|&i| values[i]).collect();
                        let m = if as_row { rustmatic::row(v) } else { rustmatic::col(v) };
                        elems.push(if is_char { Value::Str(codes_text(&m)) } else { Value::Num(m) });
                    }
                }
            }
        }
        Ok(vec![Value::Cell(if as_row { CellArray::row(elems) } else { CellArray::column(elems) })])
    }
}

fn set_operation(name: &str, args: &[Value], nargout: usize) -> RResult<Option<Vec<Value>>> {
    let binary = name != "unique";
    let required = if binary { 2 } else { 1 };
    if args.len() < required {
        return err(format!("Invalid call to {name}"));
    }
    if nargout > max_outputs(name) {
        return err(format!("{name}: function called with too many outputs"));
    }
    let cell_err = if binary {
        format!("{name}: A and B must be arrays or cell arrays of strings")
    } else {
        "unique: X must be an array or cell array of strings".to_string()
    };
    let Some(mut a) = operand(&args[0], &cell_err)? else { return Ok(None) };
    let mut b = if binary {
        match operand(&args[1], &cell_err)? {
            Some(b) => Some(b),
            None => return Ok(None),
        }
    } else {
        None
    };
    let opt_strings = options(name, &args[required..])?;
    let opt_refs: Vec<&str> = opt_strings.iter().map(String::as_str).collect();
    let mut opts = SetOptions::parse(name, &opt_refs)?;
    let want = nargout.max(1);

    if name == "ismember" {
        let (x, s) = (a, b.take().expect("binary"));
        // A char needle searched in a cellstr is treated as a single string.
        let x = match (&x, &s) {
            (Operand::Num { m, is_char: true }, Operand::Strs { .. }) => Operand::Strs { items: vec![codes_text(m)], dims: (1, 1) },
            _ => x,
        };
        let (x, s) = harmonize(name, x, s)?;
        let (tf, loc) = match (&x, &s) {
            (Operand::Num { m: xm, .. }, Operand::Num { m: sm, .. }) => {
                let mut out = sets::set_op(name, xm, Some(sm), &opts)?;
                let loc = out.pop().expect("loc");
                (out.pop().expect("tf"), loc)
            }
            (Operand::Strs { items: xi, dims: xd }, Operand::Strs { items: si, dims: sd }) => {
                if opts.rows {
                    return err("ismember: cells not supported with \"rows\" flag");
                }
                let all: Vec<String> = xi.iter().chain(si).cloned().collect();
                sets::ismember_items(&all[..], *xd, *sd, &opts)
            }
            _ => unreachable!("operands are harmonized"),
        };
        let mut out = vec![Value::Num(tf), Value::Num(loc)];
        out.truncate(want);
        return Ok(Some(out));
    }

    if let Some(bv) = b.take() {
        let (x, y) = harmonize(name, a, bv)?;
        a = x;
        b = Some(y);
    }
    let mut out = match (&a, &b) {
        (Operand::Num { m, is_char }, None) => {
            let mut r = sets::set_op(name, m, None, &opts)?;
            let first = maybe_text(r.remove(0), *is_char);
            let mut out = vec![first];
            out.extend(r.into_iter().map(Value::Num));
            out
        }
        (Operand::Num { m: am, is_char: ac }, Some(Operand::Num { m: bm, is_char: bc })) => {
            let is_char = if name == "setdiff" { *ac } else { *ac || *bc };
            let mut r = sets::set_op(name, am, Some(bm), &opts)?;
            let first = maybe_text(r.remove(0), is_char);
            let mut out = vec![first];
            out.extend(r.into_iter().map(Value::Num));
            out
        }
        (Operand::Strs { items, dims }, None) => {
            // Octave ignores "rows" for cell arrays of strings in unique.
            opts.rows = false;
            let res = sets::unique_items(&items[..], *dims, &opts);
            vec![cell_from(items, &res), Value::Num(res.first), Value::Num(res.second)]
        }
        (Operand::Strs { items: ai, dims: ad }, Some(Operand::Strs { items: bi, dims: bd })) => {
            if opts.rows {
                return err(format!("{name}: cells not supported with \"rows\" flag"));
            }
            let all: Vec<String> = ai.iter().chain(bi).cloned().collect();
            let res = match name {
                "union" => sets::union_items(&all[..], *ad, *bd, &opts),
                "intersect" => sets::intersect_items(&all[..], *ad, *bd, &opts),
                "setdiff" => sets::setdiff_items(&all[..], *ad, *bd, &opts),
                _ => sets::setxor_items(&all[..], *ad, *bd, &opts),
            };
            let mut out = vec![cell_from(&all, &res), Value::Num(res.first)];
            if name != "setdiff" {
                out.push(Value::Num(res.second));
            }
            out
        }
        _ => unreachable!("operands are harmonized"),
    };
    out.truncate(want);
    Ok(Some(out))
}

fn uniquetol(args: &[Value], nargout: usize) -> RResult<Vec<Value>> {
    if args.is_empty() {
        return err("Invalid call to uniquetol");
    }
    if nargout > 3 {
        return err("uniquetol: function called with too many outputs");
    }
    let a = match &args[0] {
        Value::Num(m) => m.clone(),
        _ => return err("uniquetol: A must be a real floating point array"),
    };
    let mut opts = sets::UniqueTolOptions::default();
    let mut rest = &args[1..];
    if let Some(Value::Num(t)) = rest.first() {
        if t.len() != 1 || !(t[[0, 0]] >= 0.0) {
            return err("uniquetol: TOL must be a positive floating point scalar");
        }
        opts.tol = Some(t[[0, 0]]);
        rest = &rest[1..];
    }
    if rest.len() % 2 != 0 {
        return err("uniquetol: PROPERTY/VALUE arguments must occur in pairs");
    }
    let mut all_indices = false;
    for pair in rest.chunks(2) {
        let Value::Str(prop) = &pair[0] else {
            return err("uniquetol: PROPERTY must be a string");
        };
        let flag = |v: &Value| -> RResult<bool> {
            match v {
                Value::Num(m) if m.len() == 1 => Ok(m[[0, 0]] != 0.0),
                _ => err(format!("uniquetol: {prop} must be a logical scalar")),
            }
        };
        match prop.to_ascii_lowercase().as_str() {
            "byrows" => opts.by_rows = flag(&pair[1])?,
            "outputallindices" => all_indices = flag(&pair[1])?,
            "datascale" => match &pair[1] {
                Value::Num(m) => opts.data_scale = Some(m.iter().copied().collect()),
                _ => return err("uniquetol: DataScale must be a positive floating point scalar or vector, without NaNs"),
            },
            _ => return err(format!("uniquetol: unknown property '{prop}'")),
        }
    }
    let r = sets::uniquetol(&a, &opts)?;
    let ia = if all_indices {
        let data = r.ia_all.iter().map(|g| Value::Num(rustmatic::col(g.iter().map(|&i| i as f64).collect()))).collect();
        Value::Cell(CellArray::column(data))
    } else {
        Value::Num(r.ia)
    };
    let mut out = vec![Value::Num(r.c), ia, Value::Num(r.ic)];
    out.truncate(nargout.max(1));
    Ok(out)
}

fn polyeig(args: &[Value], nargout: usize) -> RResult<Vec<Value>> {
    if args.len() < 2 {
        return err("Invalid call to polyeig");
    }
    if nargout > 2 {
        return err("polyeig: function called with too many outputs");
    }
    let mut coeffs = Vec::with_capacity(args.len());
    for a in args {
        match a {
            Value::Num(m) => coeffs.push(CMatrix::from_real(m.clone())),
            Value::Cx(c) => coeffs.push(c.clone()),
            _ => return err("polyeig: coefficients must be numeric matrices"),
        }
    }
    let (z, v) = rustmatic::roots_extra::polyeig(&coeffs, nargout >= 2)?;
    Ok(match v {
        Some(v) => vec![Value::from_complex(v), Value::from_complex(z)],
        None => vec![Value::from_complex(z)],
    })
}