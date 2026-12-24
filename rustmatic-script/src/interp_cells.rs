//! Cell arrays and structs: value types, Octave-style display, `()`/`{}`/`.field` indexing,
//! nested assignment, and the builtins that create and inspect them (`cell`, `cellfun`,
//! `struct`, `fieldnames`, `optimset`, ...).

use super::*;

/// A 2-D cell array whose elements are arbitrary values, stored in column-major order.
#[derive(Debug, Clone, PartialEq)]
pub struct CellArray {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<Value>,
}

/// A 2-D struct array: every element has the same ordered field names. `elems[k][f]` is the
/// value of field `fields[f]` in element `k` (column-major).
#[derive(Debug, Clone, PartialEq)]
pub struct StructArray {
    pub rows: usize,
    pub cols: usize,
    pub fields: Vec<String>,
    pub elems: Vec<Vec<Value>>,
}

/// The empty `[]` value used to fill new cell elements and struct fields.
pub(super) fn empty() -> Value {
    Value::Num(Matrix::zeros((0, 0)))
}

fn is_empty_num(v: &Value) -> bool {
    matches!(v, Value::Num(m) if m.is_empty())
}

impl CellArray {
    /// A `rows`x`cols` cell array of empty matrices, as created by `cell(rows, cols)`.
    pub fn new(rows: usize, cols: usize) -> CellArray {
        CellArray { rows, cols, data: vec![empty(); rows * cols] }
    }

    /// A 1xN cell array holding `data`.
    pub fn row(data: Vec<Value>) -> CellArray {
        CellArray { rows: 1, cols: data.len(), data }
    }

    /// An Nx1 cell array holding `data`.
    pub fn column(data: Vec<Value>) -> CellArray {
        CellArray { rows: data.len(), cols: 1, data }
    }
}

impl StructArray {
    /// A 1x1 struct with no fields, as created by `struct()`.
    pub fn scalar() -> StructArray {
        StructArray { rows: 1, cols: 1, fields: vec![], elems: vec![vec![]] }
    }

    /// A 1x1 struct holding the given fields in order.
    pub fn from_fields(pairs: Vec<(String, Value)>) -> StructArray {
        let mut s = StructArray::scalar();
        for (k, v) in pairs { s.set(0, &k, v); }
        s
    }

    pub(super) fn index_of(&self, name: &str) -> Option<usize> {
        self.fields.iter().position(|f| f == name)
    }

    /// The value of field `name` in element `k`.
    pub fn get(&self, k: usize, name: &str) -> Option<&Value> {
        self.index_of(name).map(|f| &self.elems[k][f])
    }

    fn add_field(&mut self, name: &str) -> usize {
        if let Some(f) = self.index_of(name) { return f; }
        self.fields.push(name.to_string());
        for e in &mut self.elems { e.push(empty()); }
        self.fields.len() - 1
    }

    /// Sets field `name` of element `k`, adding the field to every element if needed.
    pub fn set(&mut self, k: usize, name: &str, v: Value) {
        let f = self.add_field(name);
        self.elems[k][f] = v;
    }

    fn blank_elem(&self) -> Vec<Value> {
        vec![empty(); self.fields.len()]
    }

    /// Element `k` as a 1x1 struct.
    fn element(&self, k: usize) -> StructArray {
        StructArray { rows: 1, cols: 1, fields: self.fields.clone(), elems: vec![self.elems[k].clone()] }
    }

    /// Reorders `other`'s elements to this struct's field order, adding fields as needed.
    fn conform(&mut self, other: &StructArray) -> Vec<Vec<Value>> {
        for f in &other.fields { self.add_field(f); }
        other
            .elems
            .iter()
            .map(|e| self.fields.iter().map(|f| other.index_of(f).map_or_else(empty, |i| e[i].clone())).collect())
            .collect()
    }
}

/// Matrix of 1-based element codes (column-major), used to run Octave index semantics on
/// containers through the numeric `index` module.
fn positions(rows: usize, cols: usize) -> Matrix {
    Matrix::from_shape_fn((rows, cols), |(r, c)| (c * rows + r + 1) as f64)
}

fn column_major_codes(m: &Matrix) -> Vec<f64> {
    m.t().iter().copied().collect()
}

/// `data(args)` for a column-major container.
pub(super) fn gather<T: Clone>(rows: usize, cols: usize, data: &[T], args: &[Arg]) -> RResult<(usize, usize, Vec<T>)> {
    let p = index::get(&positions(rows, cols), args)?;
    let out = column_major_codes(&p).into_iter().map(|c| data[c as usize - 1].clone()).collect();
    Ok((p.nrows(), p.ncols(), out))
}

/// `data(args) = rhs` for a column-major container, growing with `fill` and deleting for an
/// empty `rhs` shape `(0, 0)`.
pub(super) fn scatter<T: Clone>(
    (rows, cols, data): (usize, usize, &[T]),
    args: &[Arg],
    (rr, rc, rhs): (usize, usize, &[T]),
    fill: &dyn Fn() -> T,
) -> RResult<(usize, usize, Vec<T>)> {
    let codes = Matrix::from_shape_fn((rr, rc), |(r, c)| -((c * rr + r + 1) as f64));
    let res = index::set(&positions(rows, cols), args, &codes)?;
    let out = column_major_codes(&res)
        .into_iter()
        .map(|c| if c > 0.0 { data[c as usize - 1].clone() } else if c < 0.0 { rhs[(-c) as usize - 1].clone() } else { fill() })
        .collect();
    Ok((res.nrows(), res.ncols(), out))
}

/// Concatenates column-major blocks (`rows` of horizontally joined blocks).
fn concat<T: Clone>(rows: Vec<Vec<(usize, usize, Vec<T>)>>, what: &str) -> RResult<(usize, usize, Vec<T>)> {
    let mut joined: Vec<(usize, usize, Vec<T>)> = vec![];
    for row in rows {
        let row: Vec<_> = row.into_iter().filter(|b| b.0 * b.1 > 0).collect();
        if row.is_empty() { continue; }
        let r = row[0].0;
        if row.iter().any(|b| b.0 != r) {
            return Err(ScriptError::runtime(format!("horizontal dimensions mismatch in {what} concatenation")));
        }
        let cols = row.iter().map(|b| b.1).sum();
        let data = row.into_iter().flat_map(|b| b.2).collect();
        joined.push((r, cols, data));
    }
    if joined.is_empty() { return Ok((0, 0, vec![])); }
    let c = joined[0].1;
    if joined.iter().any(|b| b.1 != c) {
        return Err(ScriptError::runtime(format!("vertical dimensions mismatch in {what} concatenation")));
    }
    let rows: usize = joined.iter().map(|b| b.0).sum();
    let mut data = Vec::with_capacity(rows * c);
    for j in 0..c {
        for b in &joined {
            data.extend(b.2[j * b.0..(j + 1) * b.0].iter().cloned());
        }
    }
    Ok((rows, c, data))
}

fn transpose_data<T: Clone>(rows: usize, cols: usize, data: &[T]) -> Vec<T> {
    let mut out = Vec::with_capacity(data.len());
    for r in 0..rows {
        for c in 0..cols { out.push(data[c * rows + r].clone()); }
    }
    out
}

/// Transposes a cell or struct array (`c'`); `None` for other values.
pub(super) fn transpose_container(v: &Value) -> Option<Value> {
    match v {
        Value::Cell(c) => Some(Value::Cell(CellArray { rows: c.cols, cols: c.rows, data: transpose_data(c.rows, c.cols, &c.data) })),
        Value::Struct(s) => Some(Value::Struct(StructArray {
            rows: s.cols,
            cols: s.rows,
            fields: s.fields.clone(),
            elems: transpose_data(s.rows, s.cols, &s.elems),
        })),
        _ => None,
    }
}

/// Octave's description of a value's type in error messages.
pub(super) fn type_desc(v: &Value) -> &'static str {
    match v {
        Value::Num(m) if m.len() == 1 => "scalar",
        Value::Num(_) => "matrix",
        Value::Cx(c) if c.re.len() == 1 => "complex scalar",
        Value::Cx(_) => "complex matrix",
        Value::Str(_) => "string",
        Value::Func(_) => "function handle",
        Value::Cell(_) => "cell array",
        Value::Struct(s) if s.elems.len() == 1 => "scalar struct",
        Value::Struct(_) => "struct",
    }
}

fn indent(text: &str, n: usize) -> String {
    let pad = " ".repeat(n);
    text.split_inclusive('\n').map(|l| if l.trim().is_empty() { l.to_string() } else { format!("{pad}{l}") }).collect()
}

/// Octave display of a variable of any type (`name = ...`).
pub(super) fn display_value(name: &str, v: &Value) -> String {
    match v {
        Value::Num(m) => format::display_matrix(name, m),
        Value::Cx(c) => format::display_cmatrix(name, c),
        Value::Str(s) => format!("{name} = {s}\n"),
        Value::Func(h) => display_handle(name, h),
        Value::Cell(c) if c.data.is_empty() => format!("{name} = {{}}({}x{})\n", c.rows, c.cols),
        Value::Cell(c) => format!("{name} =\n{}\n", cell_body(c)),
        Value::Struct(s) if s.elems.len() == 1 => {
            format!("{name} =\n\n  scalar structure containing the fields:\n\n{}\n", indent(&struct_fields(s), 4))
        }
        Value::Struct(s) => {
            let names: String = s.fields.iter().map(|f| format!("{f}\n")).collect();
            format!("{name} =\n\n  {}x{} struct array containing the fields:\n\n{}\n", s.rows, s.cols, indent(&names, 4))
        }
    }
}

/// `{ [i,j] = ... }` listing of a cell array, in column-major order.
fn cell_body(c: &CellArray) -> String {
    let mut out = String::from("{\n");
    for (k, v) in c.data.iter().enumerate() {
        let (i, j) = (k % c.rows + 1, k / c.rows + 1);
        out.push_str(&indent(&display_value(&format!("[{i},{j}]"), v), 2));
    }
    out.push_str("}\n");
    out
}

fn struct_fields(s: &StructArray) -> String {
    s.fields.iter().zip(&s.elems[0]).map(|(f, v)| display_value(f, v)).collect()
}

/// Text printed by `disp` for a cell or struct value.
pub(super) fn disp_container(v: &Value) -> Option<String> {
    match v {
        Value::Cell(c) if c.data.is_empty() => Some(format!("{{}}({}x{})\n", c.rows, c.cols)),
        Value::Cell(c) => Some(cell_body(c)),
        Value::Struct(s) if s.elems.len() == 1 => Some(indent(&struct_fields(s), 4)),
        Value::Struct(s) => {
            let names: String = s.fields.iter().map(|f| format!("{f}\n")).collect();
            Some(format!("  {}x{} struct array containing the fields:\n\n{}", s.rows, s.cols, indent(&names, 4)))
        }
        _ => None,
    }
}

/// Short workspace-pane preview of a container.
pub(super) fn preview_container(v: &Value) -> Option<String> {
    match v {
        Value::Cell(c) => Some(format!("{{{}x{} cell}}", c.rows, c.cols)),
        Value::Struct(s) => Some(format!("{}x{} struct", s.rows, s.cols)),
        _ => None,
    }
}

/// Approximate storage size (as reported by `whos`) of any value.
pub(super) fn byte_size(v: &Value) -> usize {
    match v {
        Value::Num(m) => m.len() * 8,
        Value::Cx(c) => c.re.len() * 16,
        Value::Str(s) => s.chars().count(),
        Value::Func(_) => 0,
        Value::Cell(c) => c.data.iter().map(byte_size).sum(),
        Value::Struct(s) => s.elems.iter().flatten().map(byte_size).sum(),
    }
}

/// Builtins that accept cell or struct arguments without looking at their contents.
const CONTAINER_OK: &[&str] = &[
    "numel", "length", "rows", "columns", "size", "ndims", "isempty", "isscalar", "isvector", "isrow", "iscolumn", "ismatrix",
    "issquare", "class", "isa", "disp", "display", "fdisp", "feval", "is_function_handle", "func2str", "error", "arrayfun",
    "fzero", "fminbnd", "fminsearch", "fminunc", "fsolve", "ode45", "ode23",
];

/// Builtins implemented by this module.
pub(super) const CELL_BUILTINS: &[&str] = &[
    "cell", "iscell", "iscellstr", "isstruct", "struct", "fieldnames", "numfields", "isfield", "rmfield", "setfield", "getfield",
    "orderfields", "struct2cell", "cell2struct", "num2cell", "cell2mat", "deal", "cellfun", "structfun", "optimset", "optimget",
    "odeset", "odeget", "cellslices", "isequal",
];

fn text_arg(v: &Value, fname: &str, what: &str) -> RResult<String> {
    match v {
        Value::Str(s) => Ok(s.clone()),
        _ => Err(ScriptError::runtime(format!("{fname}: {what} must be a string"))),
    }
}

/// Field names given as a string or a cell array of strings.
fn name_list(v: &Value, fname: &str) -> RResult<Vec<String>> {
    match v {
        Value::Str(s) => Ok(vec![s.clone()]),
        Value::Cell(c) => c.data.iter().map(|x| text_arg(x, fname, "field names")).collect(),
        _ => Err(ScriptError::runtime(format!("{fname}: field names must be a string or a cell array of strings"))),
    }
}

fn dims_arg(args: &[Value], fname: &str) -> RResult<(usize, usize)> {
    let n = |v: &Value| -> RResult<usize> {
        let m = v.matrix();
        if m.len() != 1 { return Err(ScriptError::runtime(format!("{fname}: dimensions must be scalars"))); }
        Ok(m[[0, 0]].max(0.0) as usize)
    };
    Ok(match args {
        [] => (1, 1),
        [v] => {
            let m = v.matrix();
            match m.len() {
                1 => (n(v)?, n(v)?),
                2 => { let d = column_major_codes(&m); (d[0].max(0.0) as usize, d[1].max(0.0) as usize) }
                _ => return Err(ScriptError::runtime(format!("{fname}: dimensions must be a scalar or a 2-element vector"))),
            }
        }
        [r, c] => (n(r)?, n(c)?),
        _ => return Err(ScriptError::runtime("only 2-D cell arrays are supported")),
    })
}

/// Splits trailing `'Name', value` option pairs (recognized names only) from positional arguments.
pub(super) fn split_options<'a>(args: &'a [Value], names: &[&str]) -> (&'a [Value], Vec<(String, Value)>) {
    let mut end = args.len();
    while end >= 2 {
        match &args[end - 2] {
            Value::Str(s) if names.iter().any(|n| n.eq_ignore_ascii_case(s)) => end -= 2,
            _ => break,
        }
    }
    let opts = args[end..].chunks(2).map(|p| (p[0].text().unwrap_or_default().to_ascii_lowercase(), p[1].clone())).collect();
    (&args[..end], opts)
}

/// Elements of a value iterated by `cellfun`/`arrayfun`-style functions: scalars of numeric
/// arrays, characters of strings, 1x1 cells of cell arrays and elements of struct arrays.
pub(super) fn elements(v: &Value) -> (usize, usize, Vec<Value>) {
    match v {
        Value::Cell(c) => (c.rows, c.cols, c.data.iter().map(|x| Value::Cell(CellArray::row(vec![x.clone()]))).collect()),
        Value::Struct(s) => (s.rows, s.cols, (0..s.elems.len()).map(|k| Value::Struct(s.element(k))).collect()),
        Value::Str(s) => (1, s.chars().count(), s.chars().map(|c| Value::Str(c.to_string())).collect()),
        Value::Func(_) => (1, 1, vec![v.clone()]),
        Value::Cx(c) => {
            let (re, im) = (column_major_codes(&c.re), column_major_codes(&c.im));
            (c.re.nrows(), c.re.ncols(), re.into_iter().zip(im).map(|(r, i)| Value::from_complex(CMatrix::scalar(r, i))).collect())
        }
        Value::Num(m) => (m.nrows(), m.ncols(), column_major_codes(m).into_iter().map(Value::num).collect()),
    }
}

/// Assembles uniform (scalar) outputs into a numeric matrix.
fn uniform(rows: usize, cols: usize, vals: Vec<Value>, fname: &str) -> RResult<Value> {
    let mut m = Matrix::zeros((rows, cols));
    for (k, v) in vals.into_iter().enumerate() {
        let x = match &v {
            Value::Num(x) if x.len() == 1 => x[[0, 0]],
            Value::Str(s) if s.chars().count() == 1 => s.chars().next().unwrap() as u32 as f64,
            _ => return Err(ScriptError::runtime(format!(
                "{fname}: all values must be scalars when UniformOutput = true; use the 'UniformOutput', false options"
            ))),
        };
        m[[k % rows.max(1), k / rows.max(1)]] = x;
    }
    Ok(Value::Num(m))
}

/// Applies optimset/odeset-style `'Name', value` pairs (and option structs) to a struct.
fn apply_settings(base: &mut StructArray, args: &[Value], fname: &str) -> RResult<()> {
    let mut k = 0;
    while k < args.len() {
        match &args[k] {
            Value::Struct(s) if s.elems.len() == 1 => {
                for (f, v) in s.fields.iter().zip(&s.elems[0]) { base.set(0, f, v.clone()); }
                k += 1;
            }
            Value::Str(name) => {
                let v = args.get(k + 1).ok_or_else(|| ScriptError::runtime(format!("{fname}: no value given for option '{name}'")))?;
                let key = base.fields.iter().find(|f| f.eq_ignore_ascii_case(name)).cloned().unwrap_or_else(|| name.clone());
                base.set(0, &key, v.clone());
                k += 2;
            }
            _ => return Err(ScriptError::runtime(format!("{fname}: expected option name/value pairs or an options struct"))),
        }
    }
    Ok(())
}

/// Case-insensitive lookup of a non-empty option in an options struct.
pub(super) fn option<'a>(s: &'a StructArray, name: &str) -> Option<&'a Value> {
    s.fields.iter().position(|f| f.eq_ignore_ascii_case(name)).map(|i| &s.elems[0][i]).filter(|v| !is_empty_num(v))
}

impl Interpreter {
    /// Evaluates an expression that may expand to a comma-separated list (`c{:}`, `s.f` of
    /// a struct array) when used as a function argument or a literal element.
    pub(super) fn eval_list(&mut self, e: &Expr) -> RResult<Vec<Value>> {
        match e {
            Expr::CellIndex(..) | Expr::Field(..) | Expr::DynField(..) => self.eval_access(e),
            _ => Ok(vec![self.eval(e)?]),
        }
    }

    /// `c{...}`, `s.name` and `s.(expr)`.
    pub(super) fn eval_access(&mut self, e: &Expr) -> RResult<Vec<Value>> {
        match e {
            Expr::CellIndex(base, args) => {
                let v = self.eval(base)?;
                let Value::Cell(c) = &v else {
                    return Err(ScriptError::runtime(format!("'{{' undefined for arguments of type '{}'", functional::class_name(&v))));
                };
                let a = self.container_args(args, c.rows, c.cols)?;
                let a: Vec<Arg> = a.iter().map(|v| v.as_ref().map_or(Arg::All, Arg::Val)).collect();
                Ok(gather(c.rows, c.cols, &c.data, &a)?.2)
            }
            Expr::Field(base, name) => {
                let v = self.eval(base)?;
                field_values(v, name)
            }
            Expr::DynField(base, name) => {
                let n = self.eval(name)?;
                let Value::Str(n) = n else { return Err(ScriptError::runtime("dynamic structure field names must be strings")) };
                let v = self.eval(base)?;
                field_values(v, &n)
            }
            _ => unreachable!("not an access expression"),
        }
    }

    /// Evaluates container index arguments, resolving `end` against a `rows`x`cols` shape.
    fn container_args(&mut self, args: &[Expr], rows: usize, cols: usize) -> RResult<Vec<Option<Matrix>>> {
        self.eval_indices(args, &Matrix::zeros((rows, cols)))
    }

    /// `v(args)` for a cell or struct array.
    pub(super) fn index_container(&mut self, v: &Value, args: &[Expr]) -> RResult<Value> {
        match v {
            Value::Cell(c) => {
                let idx = self.container_args(args, c.rows, c.cols)?;
                let a: Vec<Arg> = idx.iter().map(|v| v.as_ref().map_or(Arg::All, Arg::Val)).collect();
                let (rows, cols, data) = gather(c.rows, c.cols, &c.data, &a)?;
                Ok(Value::Cell(CellArray { rows, cols, data }))
            }
            Value::Struct(s) => {
                let idx = self.container_args(args, s.rows, s.cols)?;
                let a: Vec<Arg> = idx.iter().map(|v| v.as_ref().map_or(Arg::All, Arg::Val)).collect();
                let (rows, cols, elems) = gather(s.rows, s.cols, &s.elems, &a)?;
                Ok(Value::Struct(StructArray { rows, cols, fields: s.fields.clone(), elems }))
            }
            _ => unreachable!("not a container"),
        }
    }

    /// Evaluates a `{...}` literal; elements that are comma-separated lists are expanded.
    pub(super) fn cell_literal(&mut self, rows: &[Vec<Expr>]) -> RResult<Value> {
        let mut blocks = vec![];
        for r in rows {
            let mut row = vec![];
            for e in r {
                for v in self.eval_list(e)? {
                    row.push((1, 1, vec![v]));
                }
            }
            blocks.push(row);
        }
        let (rows, cols, data) = concat(blocks, "cell")?;
        Ok(Value::Cell(CellArray { rows, cols, data }))
    }

    /// `[...]` concatenation when any element is a cell or struct array.
    pub(super) fn concat_containers(&mut self, rows: Vec<Vec<Value>>) -> RResult<Value> {
        let all: Vec<&Value> = rows.iter().flatten().filter(|v| !is_empty_num(v)).collect();
        if all.iter().all(|v| matches!(v, Value::Cell(_))) {
            let blocks = rows
                .into_iter()
                .map(|r| r.into_iter().filter_map(|v| if let Value::Cell(c) = v { Some((c.rows, c.cols, c.data)) } else { None }).collect())
                .collect();
            let (rows, cols, data) = concat(blocks, "cell")?;
            return Ok(Value::Cell(CellArray { rows, cols, data }));
        }
        if all.iter().all(|v| matches!(v, Value::Struct(_))) {
            let mut acc = StructArray { rows: 0, cols: 0, fields: vec![], elems: vec![] };
            if let Some(Value::Struct(first)) = all.first() { acc.fields = first.fields.clone(); }
            let mut blocks = vec![];
            for r in rows {
                let mut row = vec![];
                for v in r {
                    if let Value::Struct(s) = v {
                        let mut sorted_a = acc.fields.clone();
                        let mut sorted_b = s.fields.clone();
                        sorted_a.sort();
                        sorted_b.sort();
                        if sorted_a != sorted_b {
                            return Err(ScriptError::runtime("concatenation operator not implemented for 'struct' by 'struct' operations with different field names"));
                        }
                        row.push((s.rows, s.cols, acc.conform(&s)));
                    }
                }
                blocks.push(row);
            }
            let (rows, cols, elems) = concat(blocks, "struct")?;
            acc.rows = rows;
            acc.cols = cols;
            acc.elems = elems;
            return Ok(Value::Struct(acc));
        }
        let kinds: Vec<&str> = all.iter().map(|v| functional::class_name(v)).collect();
        Err(ScriptError::runtime(format!("concatenation operator not implemented for '{}' by '{}' operations", kinds[0], kinds[kinds.len() - 1])))
    }

    /// Assigns `value` through a nested access path such as `s.a{2}(3)` and returns the new
    /// value of the root variable.
    pub(super) fn assign_path(&mut self, base: Option<Value>, chain: &[LIndex], value: Value) -> RResult<Value> {
        let Some((step, rest)) = chain.split_first() else { return Ok(value) };
        let base = base.filter(|b| !is_empty_num(b) || !matches!(step, LIndex::Field(_) | LIndex::DynField(_) | LIndex::Brace(_)));
        match step {
            LIndex::Field(name) => self.assign_field(base, name, rest, value),
            LIndex::DynField(e) => {
                let Value::Str(name) = self.eval(e)? else { return Err(ScriptError::runtime("dynamic structure field names must be strings")) };
                self.assign_field(base, &name, rest, value)
            }
            LIndex::Brace(args) => {
                let cell = match base {
                    None => CellArray::new(0, 0),
                    Some(Value::Cell(c)) => c,
                    Some(other) => return Err(ScriptError::runtime(format!("matrix cannot be indexed with {{ (value is a {})", type_desc(&other)))),
                };
                let idx = self.container_args(args, cell.rows, cell.cols)?;
                let a: Vec<Arg> = idx.iter().map(|v| v.as_ref().map_or(Arg::All, Arg::Val)).collect();
                let new = if rest.is_empty() {
                    value
                } else {
                    let cur = gather(cell.rows, cell.cols, &cell.data, &a).ok().and_then(|(_, _, mut d)| (d.len() == 1).then(|| d.remove(0)));
                    self.assign_path(cur, rest, value)?
                };
                let (rows, cols, data) = scatter((cell.rows, cell.cols, &cell.data), &a, (1, 1, &[new]), &empty)?;
                Ok(Value::Cell(CellArray { rows, cols, data }))
            }
            LIndex::Paren(args) => {
                let struct_path = matches!(rest.first(), Some(LIndex::Field(_) | LIndex::DynField(_)));
                match base {
                    Some(Value::Cell(c)) => {
                        if !rest.is_empty() {
                            return Err(ScriptError::runtime("() must be followed by . or close the index chain"));
                        }
                        let idx = self.container_args(args, c.rows, c.cols)?;
                        let a: Vec<Arg> = idx.iter().map(|v| v.as_ref().map_or(Arg::All, Arg::Val)).collect();
                        let (rows, cols, data) = match value {
                            Value::Cell(r) => scatter((c.rows, c.cols, &c.data), &a, (r.rows, r.cols, &r.data), &empty)?,
                            v if matches!(&v, Value::Num(m) if m.dim() == (0, 0)) => scatter((c.rows, c.cols, &c.data), &a, (0, 0, &[]), &empty)?,
                            v => scatter((c.rows, c.cols, &c.data), &a, (1, 1, &[v]), &empty)?,
                        };
                        Ok(Value::Cell(CellArray { rows, cols, data }))
                    }
                    Some(Value::Struct(s)) => self.assign_struct_elems(s, args, rest, value),
                    b if b.as_ref().is_none_or(is_empty_num) && (struct_path || matches!(value, Value::Struct(_))) => {
                        self.assign_struct_elems(StructArray { rows: 0, cols: 0, fields: vec![], elems: vec![] }, args, rest, value)
                    }
                    b if b.as_ref().is_none_or(is_empty_num) && matches!(value, Value::Cell(_)) => {
                        self.assign_path(Some(Value::Cell(CellArray::new(0, 0))), chain, value)
                    }
                    b => {
                        if !rest.is_empty() {
                            return Err(ScriptError::runtime(format!("invalid use of a N_-D array in indexed assignment ({})", b.as_ref().map_or("undefined", type_desc))));
                        }
                        self.assign_numeric(b, args, value)
                    }
                }
            }
        }
    }

    fn assign_field(&mut self, base: Option<Value>, name: &str, rest: &[LIndex], value: Value) -> RResult<Value> {
        let mut s = match base {
            None => StructArray::scalar(),
            Some(Value::Struct(s)) => s,
            Some(other) => return Err(ScriptError::runtime(format!("invalid use of a N_-D array in indexed assignment: {} cannot be indexed with .", type_desc(&other)))),
        };
        if s.elems.len() != 1 {
            return Err(ScriptError::runtime(format!("invalid number of elements on RHS of struct array field assignment '.{name}'")));
        }
        let cur = s.get(0, name).cloned();
        let new = self.assign_path(cur, rest, value)?;
        s.set(0, name, new);
        Ok(Value::Struct(s))
    }

    fn assign_struct_elems(&mut self, mut s: StructArray, args: &[Expr], rest: &[LIndex], value: Value) -> RResult<Value> {
        let idx = self.container_args(args, s.rows, s.cols)?;
        let a: Vec<Arg> = idx.iter().map(|v| v.as_ref().map_or(Arg::All, Arg::Val)).collect();
        let rhs = if rest.is_empty() {
            match value {
                Value::Struct(r) => r,
                Value::Num(m) if m.dim() == (0, 0) => {
                    let (rows, cols, elems) = scatter((s.rows, s.cols, &s.elems), &a, (0, 0, &[]), &|| vec![])?;
                    return Ok(Value::Struct(StructArray { rows, cols, fields: s.fields, elems }));
                }
                other => return Err(ScriptError::runtime(format!("invalid assignment of a {} to a struct array element", type_desc(&other)))),
            }
        } else {
            let cur = gather(s.rows, s.cols, &s.elems, &a).ok().and_then(|(_, _, d)| (d.len() == 1).then(|| d));
            let elem = match cur {
                Some(mut d) => StructArray { rows: 1, cols: 1, fields: s.fields.clone(), elems: vec![d.remove(0)] },
                None => StructArray { rows: 1, cols: 1, fields: s.fields.clone(), elems: vec![s.blank_elem()] },
            };
            match self.assign_path(Some(Value::Struct(elem)), rest, value)? {
                Value::Struct(r) => r,
                _ => unreachable!("field assignment yields a struct"),
            }
        };
        let rhs_elems = s.conform(&rhs);
        let blank = s.blank_elem();
        let (rows, cols, elems) = scatter((s.rows, s.cols, &s.elems), &a, (rhs.rows, rhs.cols, &rhs_elems), &|| blank.clone())?;
        Ok(Value::Struct(StructArray { rows, cols, fields: s.fields, elems }))
    }

    /// Cell and struct builtins. Returns `None` for names handled elsewhere; rejects cell or
    /// struct arguments to builtins that only understand numeric and text values.
    pub(super) fn call_cells(&mut self, name: &str, args: &[Value], nargout: usize) -> RResult<Option<Vec<Value>>> {
        let bad = || ScriptError::runtime(format!("Invalid call to {name}"));
        let one = |v: Value| Ok(Some(vec![v]));
        let boolean = |b: bool| Ok(Some(vec![Value::num(b as u8 as f64)]));
        let first_struct = |fname: &str| -> RResult<StructArray> {
            match args.first() {
                Some(Value::Struct(s)) => Ok(s.clone()),
                _ => Err(ScriptError::runtime(format!("{fname}: argument must be a struct"))),
            }
        };
        match name {
            "cell" => {
                let (r, c) = dims_arg(args, name)?;
                one(Value::Cell(CellArray::new(r, c)))
            }
            "iscell" => boolean(matches!(args, [Value::Cell(_)])),
            "isstruct" => boolean(matches!(args, [Value::Struct(_)])),
            "iscellstr" => boolean(matches!(args, [Value::Cell(c)] if c.data.iter().all(|v| matches!(v, Value::Str(_))))),
            "struct" => self.make_struct(args).map(|v| Some(vec![v])),
            "fieldnames" => {
                let s = first_struct(name)?;
                one(Value::Cell(CellArray::column(s.fields.iter().map(|f| Value::Str(f.clone())).collect())))
            }
            "numfields" => match args {
                [Value::Struct(s)] => one(Value::num(s.fields.len() as f64)),
                [_] => one(Value::num(0.0)),
                _ => Err(bad()),
            },
            "isfield" => match args {
                [Value::Struct(s), Value::Str(f)] => boolean(s.index_of(f).is_some()),
                [Value::Struct(s), Value::Cell(c)] => {
                    let m = Matrix::from_shape_fn((c.rows, c.cols), |(i, j)| match &c.data[j * c.rows + i] {
                        Value::Str(f) => s.index_of(f).is_some() as u8 as f64,
                        _ => 0.0,
                    });
                    one(Value::Num(m))
                }
                [_, Value::Cell(c)] => one(Value::Num(Matrix::zeros((c.rows, c.cols)))),
                [_, _] => boolean(false),
                _ => Err(bad()),
            },
            "rmfield" => {
                let [Value::Struct(s), f] = args else { return Err(bad()) };
                let mut s = s.clone();
                for f in name_list(f, name)? {
                    let Some(i) = s.index_of(&f) else {
                        return Err(ScriptError::runtime(format!("rmfield: structure does not contain remove field {f}")));
                    };
                    s.fields.remove(i);
                    for e in &mut s.elems { e.remove(i); }
                }
                one(Value::Struct(s))
            }
            "setfield" => {
                let [Value::Struct(s), f, v] = args else { return Err(bad()) };
                let mut s = s.clone();
                if s.elems.len() != 1 { return Err(ScriptError::runtime("setfield: S must be a scalar struct")); }
                s.set(0, &text_arg(f, name, "FIELD")?, v.clone());
                one(Value::Struct(s))
            }
            "getfield" => {
                let [Value::Struct(s), f] = args else { return Err(bad()) };
                let f = text_arg(f, name, "FIELD")?;
                match s.get(0, &f) {
                    Some(v) if !s.elems.is_empty() => one(v.clone()),
                    _ => Err(ScriptError::runtime("invalid use of undefined value")),
                }
            }
            "orderfields" => {
                let s = first_struct(name)?;
                let mut order: Vec<usize> = (0..s.fields.len()).collect();
                order.sort_by(|&a, &b| s.fields[a].cmp(&s.fields[b]));
                let fields = order.iter().map(|&i| s.fields[i].clone()).collect();
                let elems = s.elems.iter().map(|e| order.iter().map(|&i| e[i].clone()).collect()).collect();
                let perm = rustmatic::col(order.iter().map(|&i| (i + 1) as f64).collect());
                Ok(Some(vec![Value::Struct(StructArray { rows: s.rows, cols: s.cols, fields, elems }), Value::Num(perm)]))
            }
            "struct2cell" => {
                let s = first_struct(name)?;
                let nf = s.fields.len();
                let data = s.elems.iter().flatten().cloned().collect();
                one(Value::Cell(CellArray { rows: nf, cols: s.elems.len(), data }))
            }
            "cell2struct" => {
                let (c, f) = match args {
                    [Value::Cell(c), f] | [Value::Cell(c), f, _] => (c, name_list(f, name)?),
                    _ => return Err(ScriptError::runtime("cell2struct: argument CELL must be of type cell array")),
                };
                let dim = match args.get(2) { Some(d) => rustmatic::as_scalar(&d.matrix())? as usize, None => 1 };
                let (nf, count) = if dim == 1 { (c.rows, c.cols) } else { (c.cols, c.rows) };
                if nf != f.len() {
                    return Err(ScriptError::runtime("cell2struct: number of FIELDS does not match dimension"));
                }
                let elems = (0..count)
                    .map(|k| (0..nf).map(|i| if dim == 1 { c.data[k * c.rows + i].clone() } else { c.data[i * c.rows + k].clone() }).collect())
                    .collect();
                one(Value::Struct(StructArray { rows: count, cols: 1, fields: f, elems }))
            }
            "num2cell" => {
                let [v] = args else { return Err(bad()) };
                let data = match v {
                    Value::Cell(c) => c.data.iter().map(|x| Value::Cell(CellArray::row(vec![x.clone()]))).collect(),
                    Value::Str(s) => s.chars().map(|ch| Value::Str(ch.to_string())).collect(),
                    Value::Cx(c) => {
                        let (re, im) = (column_major_codes(&c.re), column_major_codes(&c.im));
                        re.into_iter().zip(im).map(|(r, i)| Value::from_complex(CMatrix::scalar(r, i))).collect()
                    }
                    other => elements(other).2,
                };
                let (r, c, _) = elements(v);
                one(Value::Cell(CellArray { rows: r, cols: c, data }))
            }
            "cell2mat" => {
                let [Value::Cell(c)] = args else { return Err(ScriptError::runtime("cell2mat: C must be a cell array")) };
                if c.data.is_empty() { return one(empty()); }
                if c.data.iter().all(|v| matches!(v, Value::Str(_))) && c.rows == 1 {
                    return one(Value::Str(c.data.iter().map(|v| v.text()).collect::<RResult<Vec<_>>>()?.concat()));
                }
                if c.data.iter().all(|v| matches!(v, Value::Cell(_))) {
                    let rows = (0..c.rows).map(|i| (0..c.cols).map(|j| c.data[j * c.rows + i].clone()).collect()).collect();
                    return self.concat_containers(rows).map(|v| Some(vec![v]));
                }
                let mut row_mats = vec![];
                for i in 0..c.rows {
                    let mut ms = vec![];
                    for j in 0..c.cols {
                        match &c.data[j * c.rows + i] {
                            Value::Num(m) => ms.push(m.clone()),
                            Value::Str(s) => ms.push(Value::Str(s.clone()).matrix()),
                            _ => return Err(ScriptError::runtime("cell2mat: wrong type elements or mixed cells, structs, and matrices")),
                        }
                    }
                    row_mats.push(rustmatic::hcat(&ms)?);
                }
                one(Value::Num(rustmatic::vcat(&row_mats)?))
            }
            "deal" => {
                let n = nargout.max(1);
                match args.len() {
                    1 => Ok(Some(vec![args[0].clone(); n])),
                    k if k == n => Ok(Some(args.to_vec())),
                    _ => Err(ScriptError::runtime("deal: nargin > 1 and nargin != nargout")),
                }
            }
            "cellfun" => self.cellfun(args, nargout).map(Some),
            "structfun" => self.structfun(args, nargout).map(Some),
            "optimset" | "odeset" => {
                let mut s = StructArray::scalar();
                apply_settings(&mut s, args, name)?;
                one(Value::Struct(s))
            }
            "optimget" | "odeget" => {
                let (s, key) = match args {
                    [Value::Struct(s), Value::Str(k)] | [Value::Struct(s), Value::Str(k), _] => (s, k),
                    _ => return Err(bad()),
                };
                one(option(s, key).cloned().or_else(|| args.get(2).cloned()).unwrap_or_else(empty))
            }
            "isequal" if args.iter().any(|a| matches!(a, Value::Cell(_) | Value::Struct(_))) => {
                if args.len() < 2 { return Err(bad()); }
                boolean(args[1..].iter().all(|b| values_equal(&args[0], b)))
            }
            "isnumeric" | "ischar" | "isreal" | "islogical" | "iscomplex" | "is_function_handle"
                if matches!(args.first(), Some(Value::Cell(_) | Value::Struct(_))) =>
            {
                boolean(false)
            }
            _ => {
                if let Some(v) = args.iter().find(|a| matches!(a, Value::Cell(_) | Value::Struct(_))) {
                    if !CONTAINER_OK.contains(&name) && !CELL_BUILTINS.contains(&name) && !self.functions.contains_key(name) {
                        return Err(ScriptError::runtime(format!("{name}: wrong type argument '{}'", type_desc(v))));
                    }
                }
                Ok(None)
            }
        }
    }

    /// `struct()`, `struct('a', 1, 'b', {x, y})`: cell values create struct arrays.
    fn make_struct(&mut self, args: &[Value]) -> RResult<Value> {
        match args {
            [Value::Struct(_)] => return Ok(args[0].clone()),
            [v @ (Value::Num(_) | Value::Str(_))] if v.matrix().is_empty() => {
                let (rows, cols) = v.matrix().dim();
                return Ok(Value::Struct(StructArray { rows, cols, fields: vec![], elems: vec![] }));
            }
            _ => {}
        }
        if args.len() % 2 != 0 {
            return Err(ScriptError::runtime("struct: additional arguments must occur as \"field\", VALUE pairs"));
        }
        let mut dims: Option<(usize, usize)> = None;
        for p in args.chunks(2) {
            if let Value::Cell(c) = &p[1] {
                if c.data.len() != 1 {
                    if dims.is_some_and(|d| d != (c.rows, c.cols)) {
                        return Err(ScriptError::runtime("struct: dimensions of parameter 2 do not match those of parameter 4"));
                    }
                    dims = Some((c.rows, c.cols));
                }
            }
        }
        let (rows, cols) = dims.unwrap_or((1, 1));
        let mut s = StructArray { rows, cols, fields: vec![], elems: vec![vec![]; rows * cols] };
        for p in args.chunks(2) {
            let name = text_arg(&p[0], "struct", "field names")?;
            if rows * cols == 0 && !s.fields.contains(&name) { s.fields.push(name.clone()); }
            for k in 0..rows * cols {
                let v = match &p[1] {
                    Value::Cell(c) if c.data.len() == 1 => c.data[0].clone(),
                    Value::Cell(c) => c.data[k].clone(),
                    other => other.clone(),
                };
                s.set(k, &name, v);
            }
        }
        Ok(Value::Struct(s))
    }

    /// `cellfun(f, C, ..., 'UniformOutput', tf, 'ErrorHandler', h)`.
    fn cellfun(&mut self, args: &[Value], nargout: usize) -> RResult<Vec<Value>> {
        let (pos, opts) = split_options(args, &["UniformOutput", "ErrorHandler"]);
        if pos.len() < 2 {
            return Err(ScriptError::runtime("Invalid call to cellfun"));
        }
        let h = self.handle_arg(&pos[0], "cellfun")?;
        let mut uniform_out = true;
        let mut handler = None;
        for (k, v) in &opts {
            match k.as_str() {
                "uniformoutput" => uniform_out = self.truthy(v),
                _ => handler = Some(self.handle_arg(v, "cellfun")?),
            }
        }
        let inputs: Vec<(usize, usize, Vec<Value>)> = pos[1..]
            .iter()
            .map(|v| match v {
                Value::Cell(c) => Ok((c.rows, c.cols, c.data.clone())),
                _ => Err(ScriptError::runtime("cellfun: C must be a cell array")),
            })
            .collect::<RResult<_>>()?;
        let (rows, cols) = (inputs[0].0, inputs[0].1);
        if inputs.iter().any(|i| (i.0, i.1) != (rows, cols)) {
            return Err(ScriptError::runtime("cellfun: all the input arguments must have the same size and shape"));
        }
        self.map_elements("cellfun", &h, handler.as_deref(), &inputs, rows, cols, uniform_out, nargout)
    }

    /// Calls `h` on each element tuple and assembles uniform or cell outputs.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn map_elements(
        &mut self,
        fname: &str,
        h: &Handle,
        handler: Option<&Handle>,
        inputs: &[(usize, usize, Vec<Value>)],
        rows: usize,
        cols: usize,
        uniform_out: bool,
        nargout: usize,
    ) -> RResult<Vec<Value>> {
        let nout = nargout.max(1);
        let mut outs: Vec<Vec<Value>> = vec![vec![]; nout];
        for k in 0..rows * cols {
            let call_args: Vec<Value> = inputs.iter().map(|i| i.2[k].clone()).collect();
            let r = match self.call_handle(h, call_args.clone(), nargout) {
                Ok(r) => r,
                Err(e) => match handler {
                    Some(eh) => {
                        let info = StructArray::from_fields(vec![
                            ("message".into(), Value::Str(e.message.clone())),
                            ("identifier".into(), Value::Str(String::new())),
                            ("index".into(), Value::num((k + 1) as f64)),
                        ]);
                        let mut a = vec![Value::Struct(info)];
                        a.extend(call_args);
                        self.call_handle(eh, a, nargout)?
                    }
                    None => return Err(e),
                },
            };
            if r.len() < nout {
                if nargout == 0 && r.is_empty() && !uniform_out { outs[0].push(empty()); continue; }
                if nargout == 0 && r.is_empty() { return Ok(vec![]); }
                return Err(ScriptError::runtime(format!("{fname}: function returned fewer than nargout values")));
            }
            for (o, v) in outs.iter_mut().zip(r) { o.push(v); }
        }
        outs.into_iter()
            .map(|vals| if uniform_out { uniform(rows, cols, vals, fname) } else { Ok(Value::Cell(CellArray { rows, cols, data: vals })) })
            .collect()
    }

    /// `structfun(f, S, 'UniformOutput', tf)` over the fields of a scalar struct.
    fn structfun(&mut self, args: &[Value], nargout: usize) -> RResult<Vec<Value>> {
        let (pos, opts) = split_options(args, &["UniformOutput", "ErrorHandler"]);
        let [f, Value::Struct(s)] = pos else { return Err(ScriptError::runtime("Invalid call to structfun")) };
        if s.elems.len() != 1 { return Err(ScriptError::runtime("structfun: S must be a scalar structure")); }
        let h = self.handle_arg(f, "structfun")?;
        let mut uniform_out = true;
        let mut handler = None;
        for (k, v) in &opts {
            match k.as_str() {
                "uniformoutput" => uniform_out = self.truthy(v),
                _ => handler = Some(self.handle_arg(v, "structfun")?),
            }
        }
        let n = s.fields.len();
        let input = (n, 1, s.elems[0].clone());
        let outs = self.map_elements("structfun", &h, handler.as_deref(), &[input], n, 1, uniform_out, nargout)?;
        if uniform_out { return Ok(outs); }
        Ok(outs
            .into_iter()
            .map(|o| match o {
                Value::Cell(c) => Value::Struct(StructArray { rows: 1, cols: 1, fields: s.fields.clone(), elems: vec![c.data] }),
                other => other,
            })
            .collect())
    }
}

/// `isequal` for values that may contain cells or structs (field order is ignored).
pub(super) fn values_equal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Cell(x), Value::Cell(y)) => {
            (x.rows, x.cols) == (y.rows, y.cols) && x.data.iter().zip(&y.data).all(|(p, q)| values_equal(p, q))
        }
        (Value::Struct(x), Value::Struct(y)) => {
            (x.rows, x.cols) == (y.rows, y.cols)
                && x.fields.len() == y.fields.len()
                && x.fields.iter().all(|f| y.index_of(f).is_some())
                && (0..x.elems.len()).all(|k| x.fields.iter().all(|f| values_equal(x.get(k, f).unwrap(), y.get(k, f).unwrap())))
        }
        (Value::Cell(_) | Value::Struct(_), _) | (_, Value::Cell(_) | Value::Struct(_)) => false,
        (Value::Func(x), Value::Func(y)) => x == y,
        (x, y) => {
            let (p, q) = (x.complex(), y.complex());
            p.re.dim() == q.re.dim() && p.re == q.re && p.im == q.im
        }
    }
}

/// Values of field `name` (one per struct element), or the legacy `err.message` text access.
fn field_values(v: Value, name: &str) -> RResult<Vec<Value>> {
    match v {
        Value::Struct(s) => match s.index_of(name) {
            Some(f) => Ok(s.elems.into_iter().map(|mut e| e.swap_remove(f)).collect()),
            None => Err(ScriptError::runtime("invalid use of undefined value")),
        },
        Value::Str(s) if name == "message" => Ok(vec![Value::Str(s)]),
        Value::Str(_) if name == "identifier" => Ok(vec![Value::Str(String::new())]),
        other => Err(ScriptError::runtime(format!("{} cannot be indexed with .", type_desc(&other)))),
    }
}
