//! String builtins that need cell arrays or structs (`strsplit`, `regexp`, `strjoin`, ...),
//! plus cell-array forms of the classic string functions (`strcmp`, `upper`, `strtrim`, ...).
//! The text algorithms live in `rustmatic::string_funcs`; this module only converts values.

use super::cells::{CellArray, StructArray};
use super::*;
use rustmatic::string_funcs as sf;

/// Builtins implemented by this module.
pub(super) const STRING_BUILTINS: &[&str] = &[
    "strsplit", "ostrsplit", "strjoin", "regexp", "regexpi", "regexprep", "regexptranslate", "strtok", "substr", "index",
    "rindex", "dec2bin", "dec2hex", "dec2base", "bin2dec", "hex2dec", "base2dec", "deblank", "strjust", "validatestring",
    "do_string_escapes", "undo_string_escapes", "strvcat", "cellstr",
];

/// Classic string functions that also map over cell arrays of strings.
const CELL_MAPPED: &[&str] = &[
    "strcmp", "strcmpi", "strncmp", "strncmpi", "upper", "toupper", "lower", "tolower", "strtrim", "strrep", "char",
];

fn err<T>(msg: impl Into<String>) -> RResult<T> {
    Err(ScriptError::runtime(msg.into()))
}

fn str_arg(args: &[Value], i: usize, fname: &str) -> RResult<String> {
    match args.get(i) {
        Some(Value::Str(s)) => Ok(s.clone()),
        Some(Value::Num(m)) if m.is_empty() => Ok(String::new()),
        Some(_) => err(format!("{fname}: argument {} must be a string", i + 1)),
        None => err(format!("Invalid call to {fname}")),
    }
}

/// A string or a cell array of strings, as a list.
fn str_list(v: &Value, fname: &str) -> RResult<Vec<String>> {
    match v {
        Value::Str(s) => Ok(vec![s.clone()]),
        Value::Cell(c) => c
            .data
            .iter()
            .map(|x| match x {
                Value::Str(s) => Ok(s.clone()),
                Value::Num(m) if m.is_empty() => Ok(String::new()),
                _ => err(format!("{fname}: all elements of the cell array must be strings")),
            })
            .collect(),
        _ => err(format!("{fname}: argument must be a string or cell array of strings")),
    }
}

fn str_cell(parts: Vec<String>) -> Value {
    Value::Cell(CellArray::row(parts.into_iter().map(Value::Str).collect()))
}

/// Character-matrix results: one row is a string; several rows become a column cell array
/// (there is no multi-row character type).
fn rows_value(rows: Vec<String>) -> Value {
    match rows.len() {
        0 => Value::Str(String::new()),
        1 => Value::Str(rows.into_iter().next().unwrap()),
        _ => Value::Cell(CellArray::column(rows.into_iter().map(Value::Str).collect())),
    }
}

fn row_vec(v: &[usize]) -> Value {
    Value::Num(Matrix::from_shape_vec((1, v.len()), v.iter().map(|&x| x as f64).collect()).unwrap())
}

fn opt_len(args: &[Value], i: usize, fname: &str) -> RResult<Option<usize>> {
    match args.get(i) {
        None => Ok(None),
        Some(Value::Num(m)) if m.len() == 1 && m[[0, 0]] >= 0.0 => Ok(Some(m[[0, 0]] as usize)),
        Some(_) => err(format!("{fname}: LEN must be a non-negative integer")),
    }
}

fn base_arg(v: &Value, fname: &str) -> RResult<sf::BaseSpec> {
    match v {
        Value::Str(s) => Ok(sf::BaseSpec::Symbols(s.clone())),
        Value::Num(m) if m.len() == 1 => Ok(sf::BaseSpec::Radix(m[[0, 0]] as u32)),
        _ => err(format!("{fname}: BASE must be a scalar or a string of symbols")),
    }
}

fn is_cellish(args: &[Value]) -> bool {
    args.iter().any(|a| matches!(a, Value::Cell(_)))
}

impl Interpreter {
    /// String builtins backed by `rustmatic::string_funcs`, and cell forms of classic string
    /// functions. Returns `None` for other names (and for non-cell calls of `CELL_MAPPED`).
    pub(super) fn call_strings(&mut self, name: &str, args: &[Value], nargout: usize) -> RResult<Option<Vec<Value>>> {
        if CELL_MAPPED.contains(&name) {
            return if is_cellish(args) { self.cell_mapped(name, args).map(|v| Some(vec![v])) } else { Ok(None) };
        }
        if !STRING_BUILTINS.contains(&name) {
            return Ok(None);
        }
        let one = |v: Value| Ok(Some(vec![v]));
        let bad = || ScriptError::runtime(format!("Invalid call to {name}"));
        match name {
            "strsplit" => {
                if args.is_empty() || nargout > 2 { return Err(bad()); }
                let s = str_arg(args, 0, name)?;
                let mut rest = &args[1..];
                let mut dels = vec![];
                if rest.len() % 2 == 1 {
                    dels = str_list(&rest[0], name)?;
                    rest = &rest[1..];
                }
                let (mut collapse, mut regex) = (true, false);
                for pair in rest.chunks(2) {
                    let key = str_arg(pair, 0, name)?.to_ascii_lowercase();
                    match key.as_str() {
                        "collapsedelimiters" => collapse = self.truthy(&pair[1]),
                        "delimitertype" => match str_arg(pair, 1, name)?.to_ascii_lowercase().as_str() {
                            "regularexpression" => regex = true,
                            "simple" => regex = false,
                            other => return err(format!("strsplit: Invalid DELIMITERTYPE '{other}'")),
                        },
                        _ => return err(format!("strsplit: invalid parameter name, '{key}'")),
                    }
                }
                let r = if regex { sf::strsplit_regex(&s, &dels, collapse)? } else { sf::strsplit_full(&s, &dels, collapse)? };
                Ok(Some(vec![str_cell(r.parts), str_cell(r.matches)]))
            }
            "ostrsplit" => {
                if !(2..=3).contains(&args.len()) { return Err(bad()); }
                let strip = args.get(2).is_some_and(|v| self.truthy(v));
                one(str_cell(sf::ostrsplit(&str_arg(args, 0, name)?, &str_arg(args, 1, name)?, strip)))
            }
            "strjoin" => {
                if !(1..=2).contains(&args.len()) { return Err(bad()); }
                let Value::Cell(_) = &args[0] else { return err("strjoin: CSTR must be a cell array of strings") };
                let parts = str_list(&args[0], name)?;
                let delim = if args.len() == 2 { sf::do_string_escapes(&str_arg(args, 1, name)?) } else { " ".into() };
                one(Value::Str(sf::strjoin(&parts, &delim)))
            }
            "regexp" | "regexpi" => self.regexp(name, args, nargout).map(Some),
            "regexprep" => {
                if args.len() < 3 { return Err(bad()); }
                let pat = str_arg(args, 1, name)?;
                let rep = str_arg(args, 2, name)?;
                let opts: Vec<String> = (3..args.len()).map(|i| str_arg(args, i, name)).collect::<RResult<_>>()?;
                let (o, _) = sf::RegexpOptions::parse(name, &opts, false)?;
                match &args[0] {
                    Value::Cell(c) => {
                        let data = c.data.iter().map(|v| match v {
                            Value::Str(s) => Ok(Value::Str(sf::regexprep(s, &pat, &rep, &o)?)),
                            _ => err("regexprep: all cell elements must be strings"),
                        }).collect::<RResult<_>>()?;
                        one(Value::Cell(CellArray { rows: c.rows, cols: c.cols, data }))
                    }
                    _ => one(Value::Str(sf::regexprep(&str_arg(args, 0, name)?, &pat, &rep, &o)?)),
                }
            }
            "regexptranslate" => {
                if args.len() != 2 { return Err(bad()); }
                one(Value::Str(sf::regexptranslate(&str_arg(args, 0, name)?, &str_arg(args, 1, name)?)?))
            }
            "strtok" => {
                if args.is_empty() || args.len() > 2 { return Err(bad()); }
                let delims = if args.len() == 2 { Some(str_arg(args, 1, name)?) } else { None };
                let (tok, rem) = sf::strtok(&str_arg(args, 0, name)?, delims.as_deref());
                Ok(Some(vec![Value::Str(tok), Value::Str(rem)]))
            }
            "substr" => {
                if !(2..=3).contains(&args.len()) { return Err(bad()); }
                let num = |i: usize| -> RResult<i64> {
                    match &args[i] { Value::Num(m) if m.len() == 1 => Ok(m[[0, 0]] as i64), _ => err("substr: OFFSET and LEN must be scalar integers") }
                };
                let len = if args.len() == 3 { Some(num(2)?) } else { None };
                one(Value::Str(sf::substr(&str_arg(args, 0, name)?, num(1)?, len)?))
            }
            "index" | "rindex" => {
                if !(2..=3).contains(&args.len()) || (name == "rindex" && args.len() == 3) { return Err(bad()); }
                let last = name == "rindex" || match args.get(2) {
                    None => false,
                    Some(_) => match str_arg(args, 2, name)?.to_ascii_lowercase().as_str() {
                        "first" => false,
                        "last" => true,
                        _ => return err("index: DIRECTION must be either \"first\" or \"last\""),
                    },
                };
                let t = str_arg(args, 1, name)?;
                let r = |s: &str| sf::index(s, &t, last) as f64;
                match &args[0] {
                    Value::Cell(c) => {
                        let v = str_list(&args[0], name)?.iter().map(|s| r(s)).collect();
                        one(Value::Num(Matrix::from_shape_vec((c.cols, c.rows), v).unwrap().reversed_axes()))
                    }
                    _ => one(Value::num(r(&str_arg(args, 0, name)?))),
                }
            }
            "dec2bin" | "dec2hex" => {
                if args.is_empty() || args.len() > 2 { return Err(bad()); }
                let d = super::functional::real_arg(&args[0], name)?;
                let len = opt_len(args, 1, name)?;
                one(rows_value(if name == "dec2bin" { sf::dec2bin(&d, len)? } else { sf::dec2hex(&d, len)? }))
            }
            "dec2base" => {
                if !(2..=3).contains(&args.len()) { return Err(bad()); }
                let d = super::functional::real_arg(&args[0], name)?;
                one(rows_value(sf::dec2base(&d, &base_arg(&args[1], name)?, opt_len(args, 2, name)?)?))
            }
            "bin2dec" | "hex2dec" | "base2dec" => {
                let want = if name == "base2dec" { 2 } else { 1 };
                if args.len() != want { return Err(bad()); }
                let rows = str_list(&args[0], name)?;
                let m = match name {
                    "bin2dec" => sf::bin2dec(&rows),
                    "hex2dec" => sf::hex2dec(&rows),
                    _ => sf::base2dec(&rows, &base_arg(&args[1], name)?)?,
                };
                one(Value::Num(m))
            }
            "deblank" => {
                if args.len() != 1 { return Err(bad()); }
                match &args[0] {
                    Value::Cell(c) => {
                        let data = c.data.iter().map(|v| match v {
                            Value::Str(s) => Ok(Value::Str(sf::deblank(s))),
                            Value::Num(m) if m.is_empty() => Ok(v.clone()),
                            _ => err("deblank: S argument must be a string or cellstring"),
                        }).collect::<RResult<_>>()?;
                        one(Value::Cell(CellArray { rows: c.rows, cols: c.cols, data }))
                    }
                    Value::Num(m) if m.is_empty() => one(args[0].clone()),
                    _ => one(Value::Str(sf::deblank(&str_arg(args, 0, name)?))),
                }
            }
            "strjust" => {
                if args.is_empty() || args.len() > 2 { return Err(bad()); }
                let mode = if args.len() == 2 { str_arg(args, 1, name)? } else { "right".into() };
                one(rows_value(sf::strjust(&str_list(&args[0], name)?, &mode)?))
            }
            "validatestring" => {
                if !(2..=5).contains(&args.len()) { return Err(bad()); }
                let s = str_arg(args, 0, name)?;
                let Value::Cell(_) = &args[1] else { return err("validatestring: STRARRAY must be a cellstr") };
                let options = str_list(&args[1], name)?;
                let mut rest: Vec<&Value> = args[2..].iter().collect();
                let position = match rest.last() {
                    Some(Value::Num(m)) if m.len() == 1 => { let p = m[[0, 0]] as usize; rest.pop(); Some(p) }
                    _ => None,
                };
                let text = |v: Option<&&Value>| -> RResult<Option<String>> {
                    match v { None => Ok(None), Some(Value::Str(s)) => Ok(Some(s.clone())), _ => err("validatestring: FUNCNAME and VARNAME must be strings") }
                };
                let (f, v) = (text(rest.first())?, text(rest.get(1))?);
                one(Value::Str(sf::validatestring(&s, &options, f.as_deref(), v.as_deref(), position)?))
            }
            "do_string_escapes" | "undo_string_escapes" => {
                if args.len() != 1 { return Err(bad()); }
                let s = str_arg(args, 0, name)?;
                one(Value::Str(if name == "do_string_escapes" { sf::do_string_escapes(&s) } else { sf::undo_string_escapes(&s) }))
            }
            "strvcat" => {
                let mut rows = vec![];
                for a in args {
                    match a {
                        Value::Num(m) if !m.is_empty() => rows.push(a.text()?),
                        Value::Num(_) => {}
                        _ => rows.extend(str_list(a, name)?),
                    }
                }
                one(rows_value(sf::strvcat(&rows)))
            }
            "cellstr" => {
                if args.len() != 1 { return Err(bad()); }
                match &args[0] {
                    Value::Cell(_) => { str_list(&args[0], name)?; one(args[0].clone()) }
                    Value::Str(s) => one(Value::Cell(CellArray::row(vec![Value::Str(sf::deblank(s))]))),
                    Value::Num(m) if m.is_empty() => one(Value::Cell(CellArray::row(vec![Value::Str(String::new())]))),
                    _ => err("cellstr: argument STRING must be a 2-D character array"),
                }
            }
            _ => Ok(None),
        }
    }

    /// `strcmp`-family, case conversion, `strtrim`, `strrep` and `char` with cell arguments.
    fn cell_mapped(&mut self, name: &str, args: &[Value]) -> RResult<Value> {
        let shape_of = |v: &Value| match v { Value::Cell(c) => (c.rows, c.cols), _ => (1, 1) };
        match name {
            "strcmp" | "strcmpi" | "strncmp" | "strncmpi" => {
                let want = if name.starts_with("strn") { 3 } else { 2 };
                if args.len() != want { return err(format!("Invalid call to {name}")); }
                let n = if want == 3 {
                    match &args[2] { Value::Num(m) if m.len() == 1 && m[[0, 0]] > 0.0 => Some(m[[0, 0]] as usize), _ => return err(format!("{name}: N must be greater than 0")) }
                } else { None };
                let ci = name.ends_with('i');
                let eq = |a: &Value, b: &Value| -> bool {
                    let (Value::Str(x), Value::Str(y)) = (a, b) else { return false };
                    let (x, y) = if ci { (x.to_lowercase(), y.to_lowercase()) } else { (x.clone(), y.clone()) };
                    match n {
                        Some(n) => x.chars().count() >= n && y.chars().count() >= n && x.chars().take(n).eq(y.chars().take(n)),
                        None => x == y,
                    }
                };
                let (a, b) = (&args[0], &args[1]);
                let (rows, cols, vals): (usize, usize, Vec<f64>) = match (a, b) {
                    (Value::Cell(x), Value::Cell(y)) if x.data.len() == 1 || y.data.len() == 1 || (x.rows, x.cols) == (y.rows, y.cols) => {
                        let (big, small) = if x.data.len() >= y.data.len() { (x, y) } else { (y, x) };
                        let v = big.data.iter().enumerate().map(|(k, e)| eq(e, &small.data[if small.data.len() == 1 { 0 } else { k }]) as u8 as f64).collect();
                        (big.rows, big.cols, v)
                    }
                    (Value::Cell(_), Value::Cell(_)) => return err(format!("{name}: nonconformant cell arrays")),
                    (Value::Cell(c), other) | (other, Value::Cell(c)) => (c.rows, c.cols, c.data.iter().map(|e| eq(e, other) as u8 as f64).collect()),
                    _ => unreachable!(),
                };
                Ok(Value::Num(Matrix::from_shape_vec((cols, rows), vals).unwrap().reversed_axes()))
            }
            "char" => {
                let mut rows = vec![];
                for a in args {
                    match a {
                        Value::Cell(_) => rows.extend(str_list(a, name)?),
                        _ => rows.push(a.text()?),
                    }
                }
                Ok(rows_value(sf::char_rows(&rows)))
            }
            _ => {
                let Some(Value::Cell(c)) = args.first() else { return err(format!("{name}: S must be a string or cell array of strings")) };
                let (rows, cols) = shape_of(&args[0]);
                let mut data = Vec::with_capacity(c.data.len());
                for v in &c.data {
                    let mut call_args = args.to_vec();
                    call_args[0] = v.clone();
                    if is_cellish(&call_args) { return err(format!("{name}: only the first argument may be a cell array")); }
                    let r = self.call(name, call_args, 1)?;
                    data.push(r.into_iter().next().unwrap_or_else(|| Value::Str(String::new())));
                }
                Ok(Value::Cell(CellArray { rows, cols, data }))
            }
        }
    }

    /// `regexp`/`regexpi`: outputs in Octave's default order unless selectors are given.
    fn regexp(&mut self, name: &str, args: &[Value], nargout: usize) -> RResult<Vec<Value>> {
        if args.len() < 2 { return err(format!("Invalid call to {name}")); }
        let pat = str_arg(args, 1, name)?;
        let opts: Vec<String> = (2..args.len()).map(|i| str_arg(args, i, name)).collect::<RResult<_>>()?;
        let (o, mut order) = sf::RegexpOptions::parse(name, &opts, name == "regexpi")?;
        if order.is_empty() { order = sf::RegexpOutput::DEFAULT_ORDER.to_vec(); }
        let count = nargout.max(1);
        if count > order.len() { return err(format!("{name}: function called with too many outputs")); }
        if let Value::Cell(c) = &args[0] {
            // Cell input: each output becomes a cell of per-string results.
            let mut outs: Vec<Vec<Value>> = vec![vec![]; count];
            for s in str_list(&args[0], name)? {
                let m = if name == "regexpi" { sf::regexpi(&s, &pat, &o)? } else { sf::regexp(&s, &pat, &o)? };
                for (k, sel) in order.iter().take(count).enumerate() { outs[k].push(regexp_output(&m, *sel, o.once)); }
            }
            return Ok(outs.into_iter().map(|data| Value::Cell(CellArray { rows: c.rows, cols: c.cols, data })).collect());
        }
        let s = str_arg(args, 0, name)?;
        let m = if name == "regexpi" { sf::regexpi(&s, &pat, &o)? } else { sf::regexp(&s, &pat, &o)? };
        Ok(order.iter().take(count).map(|sel| regexp_output(&m, *sel, o.once)).collect())
    }
}

fn regexp_output(m: &sf::RegexpMatch, sel: sf::RegexpOutput, once: bool) -> Value {
    use sf::RegexpOutput as O;
    let extents = |te: &[(usize, usize)]| {
        let mut out = Matrix::zeros((te.len(), 2));
        for (k, &(a, b)) in te.iter().enumerate() { out[[k, 0]] = a as f64; out[[k, 1]] = b as f64; }
        Value::Num(out)
    };
    let empty = || Value::Num(Matrix::zeros((1, 0)));
    match sel {
        O::Start if once => m.start.first().map_or_else(empty, |&x| Value::num(x as f64)),
        O::End if once => m.end.first().map_or_else(empty, |&x| Value::num(x as f64)),
        O::Start => row_vec(&m.start),
        O::End => row_vec(&m.end),
        O::Match if once => Value::Str(m.matches.first().cloned().unwrap_or_default()),
        O::Match => str_cell(m.matches.clone()),
        O::Tokens if once => m.tokens.first().map_or_else(|| Value::Cell(CellArray::new(1, 0)), |t| str_cell(t.clone())),
        O::Tokens => Value::Cell(CellArray::row(m.tokens.iter().map(|t| str_cell(t.clone())).collect())),
        O::TokenExtents if once => m.te.first().map_or_else(empty, |t| extents(t)),
        O::TokenExtents => Value::Cell(CellArray::row(m.te.iter().map(|t| extents(t)).collect())),
        O::Split => str_cell(m.split.clone()),
        O::Names => {
            if m.names_per_match.len() > 1 && !once {
                let fields: Vec<String> = m.names.iter().map(|(n, _)| n.clone()).collect();
                let mut s = StructArray::scalar();
                for (i, f) in fields.iter().enumerate() {
                    let vals = m.names_per_match.iter().map(|nm| Value::Str(nm[i].1.clone())).collect();
                    s.set(0, f, Value::Cell(CellArray::row(vals)));
                }
                Value::Struct(s)
            } else {
                Value::Struct(StructArray::from_fields(m.names.iter().map(|(n, v)| (n.clone(), Value::Str(v.clone()))).collect()))
            }
        }
    }
}
