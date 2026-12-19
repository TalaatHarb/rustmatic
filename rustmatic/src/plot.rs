//! Minimal 2-D plotting that renders figures to SVG.
//!
//! State lives in a thread-local "current figure", mirroring Octave's `plot`/`hold`/`title` workflow.

use crate::{Error, Matrix, Result};
use std::cell::RefCell;

const COLORS: [&str; 7] = ["#0072bd", "#d95319", "#edb120", "#7e2f8e", "#77ac30", "#4dbeee", "#a2142f"];

#[derive(Debug, Clone, PartialEq)]
pub enum Kind {
    Line,
    Scatter,
    Bar,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Series {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    pub kind: Kind,
    pub color: String,
    pub label: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct Figure {
    pub series: Vec<Series>,
    pub title: String,
    pub xlabel: String,
    pub ylabel: String,
    pub legend: Vec<String>,
    pub grid: bool,
    pub hold: bool,
    /// Set once the figure was saved: the next `plot` call starts a new figure (unless `hold on`).
    replace_next: bool,
}

thread_local! {
    static CURRENT: RefCell<Figure> = RefCell::new(Figure::default());
}

/// Parses an Octave line spec such as `"r--"`, `"go"`, `"b"` into (color, kind).
pub fn parse_spec(spec: &str, index: usize) -> (String, Kind) {
    let mut color = COLORS[index % COLORS.len()].to_string();
    let mut kind = Kind::Line;
    for ch in spec.chars() {
        match ch {
            'r' => color = "#ff0000".into(),
            'g' => color = "#00a000".into(),
            'b' => color = "#0000ff".into(),
            'k' => color = "#000000".into(),
            'm' => color = "#ff00ff".into(),
            'c' => color = "#00bfbf".into(),
            'y' => color = "#d0b000".into(),
            'o' | '*' | '+' | 'x' | '.' => kind = Kind::Scatter,
            _ => {}
        }
    }
    (color, kind)
}

impl Figure {
    pub fn add(&mut self, x: &Matrix, y: &Matrix, spec: &str, kind: Option<Kind>) -> Result<()> {
        if self.replace_next && !self.hold {
            self.series.clear();
        }
        self.replace_next = false;
        let cols_of = |m: &Matrix| -> Vec<Vec<f64>> {
            if m.nrows() == 1 || m.ncols() == 1 { vec![m.iter().copied().collect()] } else { m.columns().into_iter().map(|c| c.to_vec()).collect() }
        };
        let (xs, ys) = (cols_of(x), cols_of(y));
        for (k, yv) in ys.iter().enumerate() {
            let xv = if xs.len() == 1 { &xs[0] } else { &xs[k.min(xs.len() - 1)] };
            if xv.len() != yv.len() {
                return Err(Error::new("plot: vectors must be the same length"));
            }
            let (color, spec_kind) = parse_spec(spec, self.series.len());
            self.series.push(Series { x: xv.clone(), y: yv.clone(), kind: kind.clone().unwrap_or(spec_kind), color, label: None });
        }
        Ok(())
    }

    /// Renders the figure as a standalone SVG document.
    pub fn to_svg(&self) -> String {
        let (w, h, ml, mr, mt, mb) = (640.0, 480.0, 60.0, 20.0, 40.0, 50.0);
        let (pw, ph) = (w - ml - mr, h - mt - mb);
        let pts = || self.series.iter().flat_map(|s| s.x.iter().zip(&s.y)).filter(|(x, y)| x.is_finite() && y.is_finite());
        let bounds = |f: fn((&f64, &f64)) -> f64| {
            let (lo, hi) = pts().map(f).fold((f64::INFINITY, f64::NEG_INFINITY), |(l, h), v| (l.min(v), h.max(v)));
            if lo > hi { (0.0, 1.0) } else if lo == hi { (lo - 1.0, hi + 1.0) } else { (lo, hi) }
        };
        let (mut xlo, mut xhi) = bounds(|(x, _)| *x);
        let (mut ylo, mut yhi) = bounds(|(_, y)| *y);
        if self.series.iter().any(|s| s.kind == Kind::Bar) {
            ylo = ylo.min(0.0);
            yhi = yhi.max(0.0);
            xlo -= 0.5;
            xhi += 0.5;
        }
        let sx = |x: f64| ml + (x - xlo) / (xhi - xlo) * pw;
        let sy = |y: f64| mt + ph - (y - ylo) / (yhi - ylo) * ph;
        let esc = |s: &str| s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;");
        let mut o = format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w}\" height=\"{h}\" viewBox=\"0 0 {w} {h}\" font-family=\"sans-serif\" font-size=\"12\">\n<rect width=\"100%\" height=\"100%\" fill=\"white\"/>\n"
        );
        o += &format!("<rect x=\"{ml}\" y=\"{mt}\" width=\"{pw}\" height=\"{ph}\" fill=\"none\" stroke=\"black\"/>\n");
        for i in 0..=5 {
            let t = i as f64 / 5.0;
            let (xv, yv) = (xlo + t * (xhi - xlo), ylo + t * (yhi - ylo));
            if self.grid {
                o += &format!("<line x1=\"{0}\" y1=\"{mt}\" x2=\"{0}\" y2=\"{1}\" stroke=\"#ddd\"/>\n<line x1=\"{ml}\" y1=\"{2}\" x2=\"{3}\" y2=\"{2}\" stroke=\"#ddd\"/>\n", sx(xv), mt + ph, sy(yv), ml + pw);
            }
            o += &format!("<text x=\"{}\" y=\"{}\" text-anchor=\"middle\">{}</text>\n", sx(xv), mt + ph + 16.0, crate::format::fmt_g(xv, 4, false));
            o += &format!("<text x=\"{}\" y=\"{}\" text-anchor=\"end\">{}</text>\n", ml - 6.0, sy(yv) + 4.0, crate::format::fmt_g(yv, 4, false));
        }
        for s in &self.series {
            let pairs: Vec<(f64, f64)> = s.x.iter().copied().zip(s.y.iter().copied()).filter(|(x, y)| x.is_finite() && y.is_finite()).collect();
            match s.kind {
                Kind::Line => {
                    let p: Vec<String> = pairs.iter().map(|&(x, y)| format!("{:.2},{:.2}", sx(x), sy(y))).collect();
                    o += &format!("<polyline fill=\"none\" stroke=\"{}\" stroke-width=\"1.5\" points=\"{}\"/>\n", s.color, p.join(" "));
                }
                Kind::Scatter => {
                    for &(x, y) in &pairs {
                        o += &format!("<circle cx=\"{:.2}\" cy=\"{:.2}\" r=\"3\" fill=\"{}\"/>\n", sx(x), sy(y), s.color);
                    }
                }
                Kind::Bar => {
                    let bw = pw / (pairs.len().max(1) as f64) * 0.8;
                    for &(x, y) in &pairs {
                        let (top, base) = (sy(y.max(0.0)), sy(y.min(0.0)));
                        o += &format!("<rect x=\"{:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\" fill=\"{}\"/>\n", sx(x) - bw / 2.0, top, bw, base - top, s.color);
                    }
                }
            }
        }
        o += &format!("<text x=\"{}\" y=\"24\" text-anchor=\"middle\" font-size=\"16\">{}</text>\n", ml + pw / 2.0, esc(&self.title));
        o += &format!("<text x=\"{}\" y=\"{}\" text-anchor=\"middle\">{}</text>\n", ml + pw / 2.0, h - 10.0, esc(&self.xlabel));
        o += &format!("<text transform=\"translate(16,{}) rotate(-90)\" text-anchor=\"middle\">{}</text>\n", mt + ph / 2.0, esc(&self.ylabel));
        for (i, l) in self.legend.iter().enumerate() {
            let c = self.series.get(i).map_or("#000", |s| s.color.as_str());
            let y = mt + 14.0 + 16.0 * i as f64;
            o += &format!("<line x1=\"{0}\" y1=\"{y}\" x2=\"{1}\" y2=\"{y}\" stroke=\"{c}\" stroke-width=\"2\"/>\n<text x=\"{2}\" y=\"{3}\">{4}</text>\n", ml + pw - 110.0, ml + pw - 90.0, ml + pw - 85.0, y + 4.0, esc(l));
        }
        o + "</svg>\n"
    }
}

fn with<R>(f: impl FnOnce(&mut Figure) -> R) -> R {
    CURRENT.with(|c| f(&mut c.borrow_mut()))
}

/// `plot(x, y, spec)`.
pub fn plot(x: &Matrix, y: &Matrix, spec: &str) -> Result<()> {
    with(|f| f.add(x, y, spec, None))
}

/// `scatter(x, y)`.
pub fn scatter(x: &Matrix, y: &Matrix) -> Result<()> {
    with(|f| f.add(x, y, "", Some(Kind::Scatter)))
}

/// `bar(x, y)`.
pub fn bar(x: &Matrix, y: &Matrix) -> Result<()> {
    with(|f| f.add(x, y, "", Some(Kind::Bar)))
}

pub fn title(t: &str) { with(|f| f.title = t.to_string()) }
pub fn xlabel(t: &str) { with(|f| f.xlabel = t.to_string()) }
pub fn ylabel(t: &str) { with(|f| f.ylabel = t.to_string()) }
pub fn legend(labels: Vec<String>) { with(|f| f.legend = labels) }
pub fn grid(on: bool) { with(|f| f.grid = on) }
pub fn hold(on: bool) { with(|f| f.hold = on) }

/// `figure`/`close all`: starts a fresh figure.
pub fn reset() { with(|f| *f = Figure::default()) }

/// Marks the figure as saved so the next `plot` starts a new one (unless `hold on`).
pub fn finish_figure() { with(|f| f.replace_next = true) }

/// True if the current figure has series that have not been saved yet.
pub fn has_data() -> bool { with(|f| !f.series.is_empty() && !f.replace_next) }

/// Snapshot of the current figure.
pub fn current() -> Figure { with(|f| f.clone()) }

/// Writes the current figure to an SVG file.
pub fn save_svg(path: &str) -> Result<()> {
    let svg = with(|f| f.to_svg());
    std::fs::write(path, svg).map_err(|e| Error::new(format!("print: unable to write {path}: {e}")))?;
    finish_figure();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{linspace, row};

    #[test]
    fn spec_parsing() {
        assert_eq!(parse_spec("r--", 0), ("#ff0000".to_string(), Kind::Line));
        assert_eq!(parse_spec("bo", 0).1, Kind::Scatter);
    }

    #[test]
    fn svg_contains_series_and_labels() {
        reset();
        let x = linspace(0.0, 1.0, 5);
        plot(&x, &x.mapv(|v| v * v), "r").unwrap();
        title("T<1>");
        xlabel("x");
        grid(true);
        let svg = current().to_svg();
        assert!(svg.contains("<polyline") && svg.contains("#ff0000"));
        assert!(svg.contains("T&lt;1&gt;"));
        assert!(plot(&row(vec![1.0]), &row(vec![1.0, 2.0]), "").is_err());
        reset();
    }

    #[test]
    fn hold_semantics() {
        reset();
        let x = row(vec![1.0, 2.0]);
        plot(&x, &x, "").unwrap();
        finish_figure();
        plot(&x, &x, "").unwrap();
        assert_eq!(current().series.len(), 1);
        hold(true);
        plot(&x, &x, "").unwrap();
        assert_eq!(current().series.len(), 2);
        reset();
    }
}
