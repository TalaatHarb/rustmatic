//! Interpreter forms of the functions in `rustmatic::array_more` that need strings, complex values,
//! cells, structs or function handles.

use super::functional::to_core;
use super::*;
use rustmatic::array_more as core;

/// Names always handled here; the transpiler uses its dynamic backend for them.
pub(super) const BUILTINS: &[&str] = &["gallery", "nargchk", "spfun", "vectorize", "which"];
/// Core functions handled here only when some argument is not a real matrix.
pub(super) const MIXED: &[&str] = &["accumdim", "cplxpair", "curl", "divergence", "logspace", "randg", "randp", "roundb", "vec"];
/// Core functions that reject every argument that is not a real matrix.
pub(super) const REAL_ONLY: &[&str] = &["list_primes"];

fn rt(message: impl Into<String>) -> ScriptError {
    ScriptError::runtime(message)
}

fn type_name(v: &Value) -> &'static str {
    match v {
        Value::Str(_) => "string",
        Value::Cx(_) => "complex",
        Value::Func(_) => "function handle",
        Value::Cell(_) => "cell",
        v => cells::type_desc(v),
    }
}

fn numeric(v: &Value, name: &str) -> RResult<CMatrix> {
    match v {
        Value::Num(_) | Value::Cx(_) => Ok(v.complex()),
        v => Err(rt(format!("{name}: {} arguments are not supported", type_name(v)))),
    }
}

/// A parameter that must be real, such as a tolerance or a dimension.
fn real(v: &Value, name: &str) -> RResult<Matrix> {
    match v {
        Value::Num(m) => Ok(m.clone()),
        v => Err(rt(format!("{name}: {} arguments are not supported", type_name(v)))),
    }
}

fn reals(args: &[Value], name: &str) -> RResult<Vec<Matrix>> {
    args.iter().map(|a| real(a, name)).collect()
}

impl Interpreter {
    pub(super) fn call_array_more(&mut self, name: &str, args: &[Value], nargout: usize) -> RResult<Option<Vec<Value>>> {
        let max_out = match name {
            "gallery" => 3,
            "curl" => 2,
            _ => 1,
        };
        if nargout > max_out {
            return Err(rt(format!("{name}: function called with too many outputs")));
        }
        let value = match (name, args) {
            ("which", _) => return self.which(args, nargout).map(Some),
            ("nargchk", [min, max, n]) => nargchk(min, max, n, None)?,
            ("nargchk", [min, max, n, kind]) => nargchk(min, max, n, Some(kind))?,
            ("vectorize", [f]) => self.vectorize(f)?,
            ("gallery", [Value::Str(kind), rest @ ..]) => return gallery(kind, rest, nargout).map(Some),
            ("gallery", [_, ..]) => return Err(rt("gallery: NAME must be a string")),
            ("spfun", [f, s]) => self.spfun(f, s)?,
            ("roundb", [Value::Cx(z)]) => Value::from_complex(CMatrix { re: core::roundb(&z.re), im: core::roundb(&z.im) }),
            ("roundb", [Value::Str(_)]) => return Err(rt("roundb: argument must be numeric")),
            ("roundb", [v]) => return Err(rt(format!("roundb: not defined for {}", type_name(v)))),
            ("vec", [x]) => vec_of(x, 1),
            ("vec", [x, d]) => vec_of(x, core::vec_dim(&real(d, name)?)?),
            ("logspace", _) => {
                let c = args.iter().map(|a| numeric(a, name)).collect::<RResult<Vec<_>>>()?;
                Value::from_complex(core::logspace(&c)?)
            }
            ("cplxpair", [z, rest @ ..]) if rest.len() <= 2 => {
                let opts = reals(rest, name)?;
                Value::from_complex(core::cplxpair(&numeric(z, name)?, opts.first(), opts.get(1))?)
            }
            ("accumdim", [subs, vals, rest @ ..]) if rest.len() <= 4 => self.accumdim(subs, vals, rest)?,
            ("divergence" | "curl", _) => return field(name, args, nargout).map(Some),
            ("randp" | "randg", _) => return self.random(name, args).map(Some),
            _ => return Err(rt(format!("Invalid call to {name}"))),
        };
        Ok(Some(vec![value]))
    }

    fn spfun(&mut self, f: &Value, s: &Value) -> RResult<Value> {
        let h = match f {
            Value::Func(_) | Value::Str(_) => self.handle_arg(f, "spfun")?,
            _ => return Err(rt("feval: first argument must be a string, inline function, or a function handle")),
        };
        if !matches!(s, Value::Num(_) | Value::Cx(_)) {
            return Err(rt("spfun: S must be numeric"));
        }
        let r = core::spfun(&s.complex(), |x| {
            let y = self.call_handle1(&h, vec![Value::from_complex(x)]).map_err(to_core)?;
            numeric(&y, "spfun").map_err(to_core)
        })?;
        Ok(Value::from_complex(r))
    }

    /// `accumdim(subs, vals, dim, n, fcn, fill)`; `fcn(x, dim)` reduces the gathered slices.
    fn accumdim(&mut self, subs: &Value, vals: &Value, rest: &[Value]) -> RResult<Value> {
        let name = "accumdim";
        if !matches!(vals, Value::Num(_) | Value::Cx(_)) {
            return Err(rt(format!("accumdim: wrong type argument '{}'", type_name(vals))));
        }
        let (vals, subs) = (vals.complex(), real(subs, name)?);
        let opts = reals(&rest[..rest.len().min(2)], name)?;
        let (dim, n) = (opts.first(), opts.get(1));
        let fill = rest.get(3).map(|v| numeric(v, name)).transpose()?;
        let h = match rest.get(2) {
            None => None,
            Some(Value::Num(m)) if m.is_empty() => None,
            Some(f @ Value::Func(_)) => Some(self.handle_arg(f, name)?),
            Some(_) => return Err(rt("accumdim: FCN must be a function handle")),
        };
        let Some(h) = h else {
            return Ok(Value::from_complex(core::accumdim(&subs, &vals, dim, n, fill.as_ref(), None)?));
        };
        // The dimension is the third argument of max and min.
        let extreme = matches!(&*h, Handle::Named(n) if n == "max" || n == "min");
        let mut reduce = |x: CMatrix, dim: usize| {
            let mut call = vec![Value::from_complex(x)];
            if extreme {
                call.push(cells::empty());
            }
            call.push(Value::num(dim as f64));
            let y = self.call_handle1(&h, call).map_err(to_core)?;
            numeric(&y, name).map_err(to_core)
        };
        Ok(Value::from_complex(core::accumdim(&subs, &vals, dim, n, fill.as_ref(), Some(&mut reduce))?))
    }

    /// `randp`/`randg` with a trailing class name or a legacy generator option.
    fn random(&mut self, name: &str, args: &[Value]) -> RResult<Vec<Value>> {
        match args {
            [Value::Str(s), ..] if matches!(s.as_str(), "seed" | "state" | "twister") => self.call("rand", args.to_vec(), 1),
            [rest @ .., Value::Str(s)] if !rest.is_empty() && matches!(s.as_str(), "double" | "single") => {
                Ok(core::dispatch(name, &reals(rest, name)?, 1)?.unwrap_or_default().into_iter().map(Value::Num).collect())
            }
            _ if args.iter().any(|a| matches!(a, Value::Str(_))) => Err(rt(format!("{name}: unrecognized string argument"))),
            _ => Err(reals(args, name).err().unwrap_or_else(|| rt(format!("Invalid call to {name}")))),
        }
    }

    fn vectorize(&mut self, f: &Value) -> RResult<Value> {
        if let Value::Str(s) = f {
            return Ok(Value::Str(core::vectorize(s)));
        }
        if let Value::Func(h) = f {
            if let Handle::Anon { captured, .. } = &**h {
                let parsed = self.handle_arg(&Value::Str(core::vectorize(&h.text())), "vectorize")?;
                if let Handle::Anon { params, body, .. } = &*parsed {
                    let (params, body, captured) = (params.clone(), body.clone(), captured.clone());
                    return Ok(Value::Func(Rc::new(Handle::Anon { params, body, captured, compiled: None })));
                }
            }
        }
        Err(rt("vectorize: FCN must be a string or anonymous function handle"))
    }

    /// What `which` reports for `name`: the returned text and the printed line.
    fn which_one(&self, name: &str) -> (String, String) {
        let from_file = !self.functions.contains_key(name) || self.function_from_file(name);
        let kind = if self.lookup(name).is_some() {
            return ("variable".into(), format!("'{name}' is a variable\n"));
        } else if let Some(path) = self.find_file(&format!("{name}.m")).filter(|_| from_file && !name.is_empty()) {
            let path = path.display().to_string();
            let line = format!("'{name}' is a function from the file {path}\n");
            return (path, line);
        } else {
            match self.exist_code(name) {
                103.0 => "command-line function",
                5.0 => "built-in function",
                _ => return (String::new(), String::new()),
            }
        };
        (kind.into(), format!("'{name}' is a {kind}\n"))
    }

    /// `which(name, ...)`: prints what each name refers to, or returns it for the first name.
    fn which(&mut self, args: &[Value], nargout: usize) -> RResult<Vec<Value>> {
        let invalid = || rt("Invalid call to which");
        let names = args.iter().map(|a| if let Value::Str(s) = a { Ok(s) } else { Err(invalid()) }).collect::<RResult<Vec<_>>>()?;
        let first = names.first().ok_or_else(invalid)?;
        if nargout > 0 {
            return Ok(vec![Value::Str(self.which_one(first).0)]);
        }
        for name in names {
            let line = self.which_one(name).1;
            self.write(&line)?;
        }
        Ok(vec![])
    }
}

/// `x(:)` for `dim == 1`, `x(:).'` for `dim == 2`, for any container.
fn vec_of(x: &Value, dim: usize) -> Value {
    let shape = |n: usize| if dim == 1 { (n, 1) } else { (1, n) };
    let flat = |m: &Matrix| {
        let v = rustmatic::reduce::flatten(m);
        if dim == 1 { v } else { v.t().to_owned() }
    };
    match x {
        Value::Num(m) => Value::Num(flat(m)),
        Value::Cx(z) => Value::from_complex(CMatrix { re: flat(&z.re), im: flat(&z.im) }),
        Value::Cell(c) => {
            let (rows, cols) = shape(c.data.len());
            Value::Cell(CellArray { rows, cols, data: c.data.clone() })
        }
        Value::Struct(s) => {
            let (rows, cols) = shape(s.elems.len());
            Value::Struct(StructArray { rows, cols, ..s.clone() })
        }
        // There are no character columns, so strings keep their row form.
        Value::Str(_) | Value::Func(_) => x.clone(),
    }
}

/// `divergence`/`curl` of complex fields: both are linear, so the parts are handled separately.
fn field(name: &str, args: &[Value], nargout: usize) -> RResult<Vec<Value>> {
    let (grid, fields) = args.split_at(if args.len() == 4 { 2 } else { 0 });
    let grid = reals(grid, name)?;
    let fields = fields.iter().map(|a| numeric(a, name)).collect::<RResult<Vec<_>>>()?;
    let part = |pick: fn(&CMatrix) -> &Matrix| -> RResult<Vec<Matrix>> {
        let a: Vec<Matrix> = grid.iter().cloned().chain(fields.iter().map(|c| pick(c).clone())).collect();
        Ok(core::dispatch(name, &a, nargout)?.unwrap_or_default())
    };
    Ok(part(|c| &c.re)?.into_iter().zip(part(|c| &c.im)?).map(|(re, im)| Value::from_complex(CMatrix { re, im })).collect())
}

fn gallery(kind: &str, args: &[Value], nargout: usize) -> RResult<Vec<Value>> {
    let is_numeric = |v: &Value| matches!(v, Value::Num(_) | Value::Cx(_));
    let key = kind.to_ascii_lowercase();
    let what = match key.as_str() {
        "compar" => "A must be a 2-D matrix",
        "krylov" => "A must be a square 2-D matrix",
        "cauchy" => "X must be numeric",
        _ => "",
    };
    if !what.is_empty() && args.first().is_some_and(|v| !is_numeric(v)) {
        return Err(rt(format!("gallery: {what} for {key} matrix")));
    }
    // Other non-numeric arguments fail the "numeric scalar"/"integer" checks as an empty value does.
    let args: Vec<CMatrix> =
        args.iter().map(|a| if is_numeric(a) { a.complex() } else { CMatrix::from_real(Matrix::zeros((0, 0))) }).collect();
    let out = core::gallery(kind, &args, nargout)?;
    Ok(out.into_iter().take(nargout.max(1)).map(Value::from_complex).collect())
}

/// `nargchk(minargs, maxargs, nargs, type)`: an error message or message struct, empty if valid.
fn nargchk(min: &Value, max: &Value, n: &Value, kind: Option<&Value>) -> RResult<Value> {
    let as_struct = match kind {
        None => false,
        Some(Value::Str(s)) if s.eq_ignore_ascii_case("string") => false,
        Some(Value::Str(s)) if s.eq_ignore_ascii_case("struct") => true,
        _ => return Err(rt("nargchk: output type must be either \"string\" or \"struct\"")),
    };
    let scalar = |v: &Value| match v {
        Value::Num(m) if m.len() == 1 => Ok(m[[0, 0]]),
        _ => Err(rt("nargchk: MINARGS, MAXARGS, and NARGS must be scalars")),
    };
    let (min, max, n) = (scalar(min)?, scalar(max)?, scalar(n)?);
    if min > max {
        return Err(rt("nargchk: MINARGS must be <= MAXARGS"));
    }
    let (message, id) = if n < min {
        ("not enough input arguments", "not-enough-inputs")
    } else if n > max {
        ("too many input arguments", "too-many-inputs")
    } else {
        ("", "")
    };
    if !as_struct {
        return Ok(Value::Str(message.into()));
    }
    let mut s = StructArray::from_fields(vec![
        ("message".into(), Value::Str(message.into())),
        ("identifier".into(), Value::Str(format!("Octave:nargchk:{id}"))),
    ]);
    if message.is_empty() {
        s.rows = 0;
        s.elems.clear();
    }
    Ok(Value::Struct(s))
}
