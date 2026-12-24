//! Interpreter forms of the functions in `rustmatic::signal_more` that need strings, complex values,
//! cells, structs or function handles.

use super::*;
use rustmatic::signal_more as sm;

/// Names always handled here; the transpiler uses its dynamic backend for them.
pub(super) const BUILTINS: &[&str] = &["fft2", "ifft2", "fftn", "ifftn", "freqz", "stft"];
/// Core functions handled here only when some argument is not a real matrix.
pub(super) const MIXED: &[&str] = &[
    "filter", "detrend", "blackman", "hamming", "hanning", "fftconv", "fftfilt", "filter2", "periodogram", "synthesis",
    "spectral_adf", "spectral_xdf",
];
/// Core functions that reject every argument that is not a real matrix.
pub(super) const REAL_ONLY: &[&str] = &[
    "sinetone", "sinewave", "spencer", "autoreg_matrix", "durbinlevinson", "yulewalker", "fractdiff", "hurst",
    "arch_fit", "arch_test", "arma_rnd",
];

fn err<T>(msg: impl Into<String>) -> RResult<T> {
    Err(ScriptError::runtime(msg.into()))
}

fn numeric(name: &str, v: &Value) -> RResult<CMatrix> {
    match v {
        Value::Num(_) | Value::Cx(_) => Ok(v.complex()),
        Value::Str(_) => err(format!("{name}: string arguments are not supported")),
        v => err(format!("{name}: wrong type argument '{}'", cells::type_desc(v))),
    }
}

fn real(name: &str, v: &Value) -> RResult<Matrix> {
    functional::real_arg(v, name)
}

/// The scalar at `i`; `[]` or a missing argument gives `None`.
fn scalar(name: &str, args: &[Value], i: usize, what: &str) -> RResult<Option<f64>> {
    let Some(v) = args.get(i) else { return Ok(None) };
    let m = real(name, v)?;
    match m.len() {
        0 => Ok(None),
        1 => Ok(Some(m[[0, 0]])),
        _ => err(format!("{name}: {what} must be a scalar")),
    }
}

impl Interpreter {
    pub(super) fn call_signal_more(&mut self, name: &str, args: &[Value], nargout: usize) -> RResult<Option<Vec<Value>>> {
        sm::check_counts(name, args.len(), nargout)?;
        let one = |v: Value| Ok(Some(vec![v]));
        match name {
            "fft2" | "ifft2" | "fftn" | "ifftn" => {
                let max = if name.ends_with('n') { 2 } else { 3 };
                if args.is_empty() || args.len() > max || nargout > 1 {
                    return err(format!("Invalid call to {name}"));
                }
                let x = numeric(name, &args[0])?;
                let sizes = args[1..].iter().map(|a| real(name, a)).collect::<RResult<Vec<_>>>()?;
                let size = sm::fft2_size(name, x.dim(), &sizes)?;
                one(Value::from_complex(sm::fft2(&x, size, name.starts_with('i'))?))
            }
            "freqz" => freqz(args, nargout),
            "stft" => self.stft(args, nargout),
            "filter" => {
                let args = args.iter().map(|a| match a {
                    Value::Num(_) | Value::Cx(_) => Ok(a.complex()),
                    _ => err("filter: arguments must be numeric arrays"),
                }).collect::<RResult<Vec<_>>>()?;
                let (y, sf) = sm::filter_complex(&args)?;
                Ok(Some(vec![Value::from_complex(y), Value::from_complex(sf)]))
            }
            "detrend" => {
                let x = match &args[0] {
                    v @ (Value::Num(_) | Value::Cx(_)) => v.complex(),
                    _ => return err("detrend: X must be a numeric vector or matrix"),
                };
                let p = match args.get(1) {
                    None => 1,
                    Some(Value::Str(s)) => sm::detrend_named(s)?,
                    Some(Value::Num(p)) => sm::detrend_order(p)?,
                    Some(_) => sm::detrend_named("")?,
                };
                one(Value::from_complex(CMatrix::new(sm::detrend(&x.re, p), sm::detrend(&x.im, p))?))
            }
            "blackman" | "hamming" | "hanning" => {
                let periodic = match args.get(1) {
                    None => false,
                    Some(Value::Str(s)) => sm::window_periodic(name, s)?,
                    Some(_) => sm::window_periodic(name, "")?,
                };
                one(Value::Num(sm::window(name, &real(name, &args[0])?, periodic)?))
            }
            "fftconv" | "fftfilt" => {
                let (a, b) = (numeric(name, &args[0])?, numeric(name, &args[1])?);
                let n = args.get(2).map(|n| real(name, n)).transpose()?;
                // The real dispatcher checks the size argument.
                one(Value::from_complex(sm::bilinear(&a, &b, |a, b| {
                    let mut call = vec![a.clone(), b.clone()];
                    call.extend(n.clone());
                    Ok(sm::dispatch(name, &call, 1)?.expect("implemented in core").remove(0))
                })?))
            }
            "filter2" => {
                let (b, x) = (numeric(name, &args[0])?, numeric(name, &args[1])?);
                let shape = match args.get(2) {
                    None => "same",
                    Some(Value::Str(s)) => s,
                    Some(_) => "",
                };
                one(Value::from_complex(sm::bilinear(&b, &x, |b, x| sm::filter2(b, x, shape))?))
            }
            "periodogram" => periodogram(args),
            "synthesis" => one(Value::Num(sm::synthesis(&numeric(name, &args[0])?, &real(name, &args[1])?)?)),
            "spectral_adf" | "spectral_xdf" => {
                let x = real(name, &args[0])?;
                let win = match args.get(1) {
                    None => sm::LagWindow::Triangle,
                    Some(Value::Str(s)) => sm::lag_window(name, s)?,
                    Some(_) => return err(format!("{name}: WIN must be a string")),
                };
                let b = args.get(2).map(|b| real(name, b)).transpose()?;
                let estimate = if name == "spectral_adf" { sm::spectral_adf } else { sm::spectral_xdf };
                one(Value::Num(estimate(&x, win, b.as_ref())?))
            }
            _ => Ok(None),
        }
    }

    /// `stft(x, win_size, inc, num_coef, win_type)`: magnitudes for one output, or the complex
    /// transform and the parameters needed by `synthesis`.
    fn stft(&mut self, args: &[Value], nargout: usize) -> RResult<Option<Vec<Value>>> {
        if args.is_empty() {
            return err("Invalid call to stft");
        }
        if args.len() > 5 {
            return err("stft: function called with too many inputs");
        }
        if nargout > 2 {
            return err("stft: function called with too many outputs");
        }
        let x = match &args[0] {
            v @ (Value::Num(_) | Value::Cx(_) | Value::Str(_)) => v.complex(),
            v => numeric("stft", v)?,
        };
        let kind = match args.get(4) {
            Some(Value::Str(s)) => sm::stft_window_type(s)?,
            _ => (1..=3).find(|&k| matches!(scalar("stft", args, 4, "WIN_TYPE"), Ok(v) if v.unwrap_or(1.0) == k as f64)).unwrap_or(0),
        };
        let mut get = [80.0, 24.0, 64.0];
        for (i, what) in ["WIN_SIZE", "INC", "NUM_COEF"].iter().enumerate() {
            get[i] = scalar("stft", args, i + 1, what)?.unwrap_or(get[i]);
        }
        let r = sm::stft(&x, get[0], get[1], get[2], kind)?;
        if let Some(size) = r.adjusted {
            writeln!(self.out, "stft: window size adjusted to {size:.6}").map_err(|e| ScriptError::runtime(e.to_string()))?;
        }
        if nargout > 1 {
            return Ok(Some(vec![Value::from_complex(r.y), Value::Num(r.c)]));
        }
        let (magnitude, (rows, cols)) = (r.y.abs(), r.y.dim());
        Ok(Some(vec![Value::Num(Matrix::from_shape_fn((rows / 2, cols), |i| magnitude[i]))]))
    }
}

/// `[h, w] = freqz(b, a, n, "whole", fs)`, with `fs` also accepted as the fourth argument.
fn freqz(args: &[Value], nargout: usize) -> RResult<Option<Vec<Value>>> {
    if args.is_empty() {
        return err("Invalid call to freqz");
    }
    if args.len() > 5 {
        return err("freqz: function called with too many inputs");
    }
    if nargout > 2 {
        return err("freqz: function called with too many outputs");
    }
    if nargout == 0 {
        return err("freqz: plotting is not supported; use [h, w] = freqz (...)");
    }
    let b = numeric("freqz", &args[0])?;
    let a = args.get(1).map_or(Ok(CMatrix::scalar(1.0, 0.0)), |a| numeric("freqz", a))?;
    let n = args.get(2).map(|n| real("freqz", n)).transpose()?.filter(|n| !n.is_empty());
    let whole = args.iter().skip(3).find_map(|v| match v {
        Value::Str(s) => Some(s == "whole"),
        _ => None,
    });
    let mut fs = None;
    for i in 3..args.len() {
        if !matches!(args[i], Value::Str(_)) {
            fs = scalar("freqz", args, i, "FS")?.or(fs);
        }
    }
    let (h, w) = sm::freqz(&b, &a, n.as_ref(), whole, fs)?;
    Ok(Some(vec![Value::from_complex(h), Value::Num(w)]))
}

/// `[pxx, w] = periodogram(x, win, nfft, fs, range)`; the range string may follow any argument.
fn periodogram(args: &[Value]) -> RResult<Option<Vec<Value>>> {
    let name = "periodogram";
    let mut onesided = None;
    let mut rest = vec![];
    for v in &args[1..] {
        match v {
            Value::Str(s) if s.eq_ignore_ascii_case("onesided") => onesided = Some(true),
            Value::Str(s) if s.eq_ignore_ascii_case("twosided") => onesided = Some(false),
            Value::Str(_) => {}
            v => rest.push(real(name, v)?),
        }
    }
    if rest.len() > 3 {
        return err("Invalid call to periodogram");
    }
    let x = match &args[0] {
        v @ (Value::Num(_) | Value::Cx(_)) => v.complex(),
        _ => return err("periodogram: X must be a real or complex vector"),
    };
    let get = |i: usize| rest.get(i).filter(|m| !m.is_empty());
    let (p, w) = sm::periodogram(&x, get(0), get(1), get(2), onesided)?;
    Ok(Some(vec![Value::Num(p), Value::Num(w)]))
}
