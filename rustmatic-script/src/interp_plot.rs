//! Plotting builtins: converts script values into [`rustmatic::plot::PlotArg`]s and forwards
//! them to the core dispatcher [`rustmatic::plot::call`]. Interpreter-only behaviour lives
//! here: `fplot` (evaluates a function handle), figure switching (`figure(n)` saves the
//! pending figure first) and complex data for the line-plot family.

use super::*;
use rustmatic::plot::{self as core_plot, PlotArg};

/// Builtins handled (at least partly) by this module; used by `exist` and `which`-style queries.
/// Every name in [`rustmatic::plot::FUNCTIONS`] plus the interpreter-only `fplot`.
pub(super) const PLOT_BUILTINS: &[&str] = &[
    "plot", "semilogx", "semilogy", "loglog", "plot3", "line", "stairs", "stem", "area", "fill",
    "patch", "errorbar", "polar", "quiver", "scatter", "scatter3", "bar", "barh", "hist",
    "histogram", "pie", "imagesc", "image", "pcolor", "surf", "mesh", "contour", "contourf",
    "colorbar", "colormap", "caxis", "clim", "shading", "view", "axis", "xticks", "yticks",
    "zticks", "xticklabels", "yticklabels", "xlim", "ylim", "zlim", "title", "xlabel", "ylabel",
    "zlabel", "text", "sgtitle", "legend", "box", "grid", "hold", "ishold", "figure", "clf",
    "cla", "close", "gcf", "gca", "subplot", "drawnow", "print", "saveas", "newplot", "refresh",
    "viridis", "parula", "jet", "gray", "hot", "cool", "spring", "summer", "autumn", "winter",
    "bone", "copper", "hsv", "fplot",
];

/// Line-plot functions where a complex data argument means `plot(real(z), imag(z))`.
const COMPLEX_XY: &[&str] = &["plot", "semilogx", "semilogy", "loglog", "line", "scatter", "polar"];

impl Interpreter {
    /// Returns `Ok(None)` when `name` (or this argument form) is not handled here, so the
    /// remaining dispatch chain runs.
    pub(super) fn call_plot(&mut self, name: &str, args: &[Value], nargout: usize) -> RResult<Option<Vec<Value>>> {
        if !PLOT_BUILTINS.contains(&name) {
            return Ok(None);
        }
        match name {
            "fplot" => return self.fplot(args, nargout).map(Some),
            "figure" if !args.iter().any(|a| matches!(a, Value::Num(_))) => {
                self.save_pending_figure();
                core_plot::reset();
                core_plot::set_figure_number(self.figure_count + 1);
                return Ok(Some(if nargout > 0 { vec![Value::num(core_plot::figure_number() as f64)] } else { vec![] }));
            }
            "figure" => {
                if let Some(Value::Num(m)) = args.first()
                    && m.len() == 1
                    && m[[0, 0]] >= 1.0
                    && m[[0, 0]].fract() == 0.0
                    && m[[0, 0]] as usize != core_plot::figure_number()
                {
                    self.save_pending_figure();
                }
            }
            "close" => {
                core_plot::reset();
                return Ok(Some(vec![]));
            }
            _ => {}
        }
        let pargs = plot_args(name, args)?;
        let out = core_plot::call(name, &pargs, nargout)?;
        Ok(out.map(|v| v.into_iter().map(Value::Num).collect()))
    }

    /// `fplot(f, [a b], ...)`: samples `f` at 200 points (vectorised call first, falling back
    /// to element-wise evaluation) and plots the result; `[x, y] = fplot(...)` only samples.
    fn fplot(&mut self, args: &[Value], nargout: usize) -> RResult<Vec<Value>> {
        let f = args.first().ok_or_else(|| ScriptError::runtime("Invalid call to fplot"))?;
        let h = self.handle_arg(f, "fplot")?;
        let (lo, hi, rest) = match args.get(1) {
            Some(Value::Num(m)) if m.len() >= 2 => (m.iter().copied().next().unwrap(), m.iter().copied().nth(1).unwrap(), &args[2..]),
            Some(Value::Num(_)) => return Err(ScriptError::runtime("fplot: LIMITS must be a 2-element vector")),
            _ => (-5.0, 5.0, &args[1.min(args.len())..]),
        };
        if !(hi > lo) {
            return Err(ScriptError::runtime("fplot: LIMITS(2) must be greater than LIMITS(1)"));
        }
        let x = rustmatic::linspace(lo, hi, 200);
        let vectorised = match self.call_handle1(&h, vec![Value::Num(x.clone())]) {
            Ok(Value::Num(y)) if y.len() == x.len() => Some(y.into_shape_with_order((1, x.len())).map_err(|e| ScriptError::runtime(e.to_string()))?),
            _ => None,
        };
        let y = match vectorised {
            Some(y) => y,
            None => {
                let mut ys = Vec::with_capacity(x.len());
                for &xv in x.iter() {
                    match self.call_handle1(&h, vec![Value::num(xv)])? {
                        Value::Num(m) if m.len() == 1 => ys.push(m[[0, 0]]),
                        _ => return Err(ScriptError::runtime("fplot: FCN must return a real scalar for each X")),
                    }
                }
                rustmatic::row(ys)
            }
        };
        if nargout > 0 {
            return Ok(vec![Value::Num(x.t().to_owned()), Value::Num(y.t().to_owned())]);
        }
        let mut pargs = vec![PlotArg::Num(x), PlotArg::Num(y)];
        pargs.extend(plot_args("fplot", rest)?);
        core_plot::call("plot", &pargs, 0)?;
        Ok(vec![])
    }
}

/// Converts script arguments for the core plotting dispatcher.
fn plot_args(name: &str, args: &[Value]) -> RResult<Vec<PlotArg>> {
    let mut out = Vec::with_capacity(args.len());
    for (k, a) in args.iter().enumerate() {
        match a {
            Value::Num(m) => out.push(PlotArg::Num(m.clone())),
            Value::Str(s) => out.push(PlotArg::Str(s.clone())),
            Value::Cell(c) => {
                let labels = c.data.iter().map(|v| match v {
                    Value::Str(s) => Ok(s.clone()),
                    Value::Num(m) if m.is_empty() => Ok(String::new()),
                    _ => Err(ScriptError::runtime(format!("{name}: cell array arguments must contain strings"))),
                });
                out.push(PlotArg::List(labels.collect::<RResult<Vec<String>>>()?));
            }
            Value::Cx(c) if COMPLEX_XY.contains(&name) => {
                // A complex series at the start of an argument group plots imag against real;
                // a complex Y paired with an explicit X uses its real part (as Octave does).
                let group_start = k == 0 || matches!(args[k - 1], Value::Str(_));
                let next_num = matches!(args.get(k + 1), Some(Value::Num(_) | Value::Cx(_)));
                if group_start && !next_num {
                    out.push(PlotArg::Num(c.re.clone()));
                    out.push(PlotArg::Num(c.im.clone()));
                } else {
                    out.push(PlotArg::Num(c.re.clone()));
                }
            }
            Value::Cx(_) => return Err(ScriptError::runtime(format!("{name}: complex arguments are not supported"))),
            Value::Func(_) => return Err(ScriptError::runtime(format!("{name}: function handle arguments are not supported"))),
            other => return Err(ScriptError::runtime(format!("{name}: wrong type argument '{}'", cells::type_desc(other)))),
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plot_builtins_cover_core_functions() {
        for f in rustmatic::plot::FUNCTIONS {
            assert!(PLOT_BUILTINS.contains(f), "{f} missing from PLOT_BUILTINS");
        }
    }
}
