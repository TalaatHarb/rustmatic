//! Minimal figure model with SVG output.
//!
//! The module keeps a thread-local "current figure" (plus an optional
//! subplot grid) that plotting functions draw into, and renders it as a
//! standalone SVG document. [`call`] is a name-based dispatcher covering the
//! common Octave/MATLAB plotting functions so that the interpreter and the
//! transpiler share one implementation.

use crate::{Error, Matrix, Result};
use std::cell::RefCell;
use std::fmt::Write as _;

/// The kind of a plotted series.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Kind {
    /// Connected line (optionally with markers).
    #[default]
    Line,
    /// Markers only.
    Scatter,
    /// Vertical (or horizontal) bars.
    Bar,
    /// Stems from a baseline with markers.
    Stem,
    /// Filled polygon.
    Fill,
    /// Line with error bars.
    ErrorBar,
    /// Arrows (`quiver`).
    Quiver,
    /// 3-D or 2-D gridded surface (`surf`, `mesh`, `pcolor`).
    Surface,
    /// Pre-computed coloured polygons (`contourf`).
    Patches,
    /// Image / heat map (`imagesc`, `image`).
    Image,
}

/// Axis scale.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Scale {
    /// Linear axis.
    #[default]
    Linear,
    /// Base-10 logarithmic axis.
    Log,
}

/// Line dash style.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum LineStyle {
    /// `-`
    #[default]
    Solid,
    /// `--`
    Dashed,
    /// `:`
    Dotted,
    /// `-.`
    DashDot,
    /// `none`
    None,
}

impl LineStyle {
    fn dash(self) -> Option<&'static str> {
        match self {
            LineStyle::Dashed => Some("6,4"),
            LineStyle::Dotted => Some("2,3"),
            LineStyle::DashDot => Some("6,3,2,3"),
            _ => None,
        }
    }
}

/// Surface shading mode (`shading`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Shading {
    /// Coloured faces with black edges.
    #[default]
    Faceted,
    /// Coloured faces without edges.
    Flat,
    /// Treated like `Flat` (no per-vertex interpolation).
    Interp,
}

/// Fill colour of a polygon: explicit RGB, colormap value or none.
#[derive(Clone, Debug, PartialEq)]
pub enum Paint {
    /// `#rrggbb` colour.
    Rgb(String),
    /// Value mapped through the colormap and colour limits.
    Value(f64),
    /// No fill.
    None,
}

/// Visual style of a series.
#[derive(Clone, Debug, PartialEq)]
pub struct Style {
    /// Line dash style.
    pub line: LineStyle,
    /// Marker character (`o+*.xsd^v<>ph`).
    pub marker: Option<char>,
    /// Line width in pixels.
    pub width: f64,
    /// Marker size in pixels.
    pub marker_size: f64,
    /// Marker face colour (`"auto"` = series colour).
    pub face: Option<String>,
    /// Edge colour for filled shapes.
    pub edge: Option<String>,
    /// Fill opacity.
    pub alpha: f64,
}

impl Default for Style {
    fn default() -> Self {
        Style {
            line: LineStyle::Solid,
            marker: None,
            width: 1.5,
            marker_size: 6.0,
            face: None,
            edge: Some("#000000".into()),
            alpha: 1.0,
        }
    }
}

/// Gridded surface data.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Surface {
    /// X coordinates (same shape as `z`).
    pub x: Matrix,
    /// Y coordinates (same shape as `z`).
    pub y: Matrix,
    /// Heights.
    pub z: Matrix,
    /// Colour data.
    pub c: Matrix,
    /// Wireframe only (`mesh`).
    pub mesh: bool,
    /// Draw flat in 2-D (`pcolor`).
    pub flat: bool,
}

/// Image data (`imagesc`/`image`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Image {
    /// Colour data, one value per pixel.
    pub c: Matrix,
    /// X centres of the first/last column.
    pub x: (f64, f64),
    /// Y centres of the first/last row.
    pub y: (f64, f64),
    /// Direct colormap indexing (`image`) instead of scaling (`imagesc`).
    pub direct: bool,
}

/// One plotted series.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Series {
    /// X data.
    pub x: Vec<f64>,
    /// Y data.
    pub y: Vec<f64>,
    /// Z data (3-D plots), empty for 2-D.
    pub z: Vec<f64>,
    /// Series kind.
    pub kind: Kind,
    /// Stroke colour (`#rrggbb`).
    pub color: String,
    /// Legend label.
    pub label: Option<String>,
    /// Line/marker style.
    pub style: Style,
    /// Colour as a colormap value (contour lines).
    pub cval: Option<f64>,
    /// Per-point marker sizes (scatter).
    pub sizes: Vec<f64>,
    /// Per-point colours (scatter).
    pub paints: Vec<Paint>,
    /// Fill colour for bars/areas/patches.
    pub fill: Option<Paint>,
    /// Bar base values (stacked bars) or stem/area baseline.
    pub base: Vec<f64>,
    /// Bar width in data units.
    pub width: f64,
    /// Horizontal bars (`barh`) / horizontal error bars.
    pub horizontal: bool,
    /// Error bar extents: y-, y+, x-, x+.
    pub err: [Vec<f64>; 4],
    /// Quiver components.
    pub u: Vec<f64>,
    /// Quiver components.
    pub v: Vec<f64>,
    /// Surface data.
    pub surface: Option<Box<Surface>>,
    /// Coloured polygons.
    pub polys: Vec<(Vec<(f64, f64)>, Paint)>,
    /// Image data.
    pub image: Option<Box<Image>>,
    /// Use exact data limits for this series.
    pub tight: bool,
    /// Data range for automatic colour limits.
    pub crange: Option<(f64, f64)>,
}

/// Text annotation.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Text {
    /// X position (data units).
    pub x: f64,
    /// Y position (data units).
    pub y: f64,
    /// Optional Z position.
    pub z: Option<f64>,
    /// Text (may contain newlines).
    pub text: String,
}

/// One set of axes.
#[derive(Clone, Debug, PartialEq)]
pub struct Figure {
    /// Plotted series.
    pub series: Vec<Series>,
    /// Text annotations.
    pub texts: Vec<Text>,
    /// Axes title.
    pub title: Option<String>,
    /// X label.
    pub xlabel: Option<String>,
    /// Y label.
    pub ylabel: Option<String>,
    /// Z label.
    pub zlabel: Option<String>,
    /// Legend labels (explicit).
    pub legend: Vec<String>,
    /// Show legend.
    pub legend_on: bool,
    /// Legend location (`northeast`, `southwest`, ...).
    pub legend_location: String,
    /// Draw a box around the legend.
    pub legend_box: bool,
    /// Major grid.
    pub grid: bool,
    /// Minor grid.
    pub grid_minor: bool,
    /// Hold state.
    pub hold: bool,
    /// Manual x limits.
    pub xlim: Option<(f64, f64)>,
    /// Manual y limits.
    pub ylim: Option<(f64, f64)>,
    /// Manual z limits.
    pub zlim: Option<(f64, f64)>,
    /// Manual colour limits.
    pub clim: Option<(f64, f64)>,
    /// X axis scale.
    pub xscale: Scale,
    /// Y axis scale.
    pub yscale: Scale,
    /// Manual x tick positions.
    pub xticks: Option<Vec<f64>>,
    /// Manual y tick positions.
    pub yticks: Option<Vec<f64>>,
    /// Manual z tick positions.
    pub zticks: Option<Vec<f64>>,
    /// Manual x tick labels.
    pub xticklabels: Option<Vec<String>>,
    /// Manual y tick labels.
    pub yticklabels: Option<Vec<String>>,
    /// `axis equal`.
    pub axis_equal: bool,
    /// `axis square`.
    pub axis_square: bool,
    /// `axis tight`.
    pub axis_tight: bool,
    /// `axis off`.
    pub axis_off: bool,
    /// `box on/off`.
    pub box_on: bool,
    /// `axis ij` (y increases downwards).
    pub ydir_reverse: bool,
    /// Polar axes.
    pub polar: bool,
    /// 3-D view (azimuth, elevation) in degrees; `None` = 2-D.
    pub view: Option<(f64, f64)>,
    /// Show a colour bar.
    pub colorbar: bool,
    /// Surface shading.
    pub shading: Shading,
    replace_next: bool,
}

impl Default for Figure {
    fn default() -> Self {
        Figure {
            series: Vec::new(),
            texts: Vec::new(),
            title: None,
            xlabel: None,
            ylabel: None,
            zlabel: None,
            legend: Vec::new(),
            legend_on: false,
            legend_location: "northeast".into(),
            legend_box: true,
            grid: false,
            grid_minor: false,
            hold: false,
            xlim: None,
            ylim: None,
            zlim: None,
            clim: None,
            xscale: Scale::Linear,
            yscale: Scale::Linear,
            xticks: None,
            yticks: None,
            zticks: None,
            xticklabels: None,
            yticklabels: None,
            axis_equal: false,
            axis_square: false,
            axis_tight: false,
            axis_off: false,
            box_on: true,
            ydir_reverse: false,
            polar: false,
            view: None,
            colorbar: false,
            shading: Shading::Faceted,
            replace_next: false,
        }
    }
}

#[derive(Default)]
struct Grid {
    rows: usize,
    cols: usize,
    active: usize,
    panels: Vec<Option<Figure>>,
}

thread_local! {
    static CURRENT: RefCell<Figure> = RefCell::new(Figure::default());
    static GRID: RefCell<Grid> = RefCell::new(Grid::default());
    static CMAP: RefCell<Option<Vec<[f64; 3]>>> = const { RefCell::new(None) };
    static SGTITLE: RefCell<Option<String>> = const { RefCell::new(None) };
    static FIGNUM: RefCell<usize> = const { RefCell::new(1) };
}

const COLORS: [&str; 7] = [
    "#0072bd", "#d95319", "#edb120", "#7e2f8e", "#77ac30", "#4dbeee", "#a2142f",
];

fn with_fig<R>(f: impl FnOnce(&mut Figure) -> R) -> R {
    CURRENT.with(|c| f(&mut c.borrow_mut()))
}

/// Prepare the current axes for a new high-level plot: clears previous
/// content unless `hold` is on. Labels, limits and ticks are kept.
fn newplot() {
    with_fig(|f| {
        if !f.hold {
            f.series.clear();
            f.texts.clear();
            f.legend.clear();
            f.legend_on = false;
            f.ydir_reverse = false;
            f.polar = false;
            f.view = None;
            f.axis_equal = false;
            f.axis_square = false;
            f.axis_tight = false;
            f.axis_off = false;
            f.colorbar = false;
            f.xscale = Scale::Linear;
            f.yscale = Scale::Linear;
        }
        f.replace_next = false;
    })
}

/// Prepare for a low-level primitive (`line`, `text`, `patch`): only clears
/// a figure that was finished (saved) and is not held.
fn lowplot() {
    with_fig(|f| {
        if f.replace_next && !f.hold {
            *f = Figure { hold: f.hold, ..Figure::default() };
        }
        f.replace_next = false;
    })
}

fn next_color() -> String {
    with_fig(|f| COLORS[f.series.len() % COLORS.len()].to_string())
}

fn push(s: Series) {
    with_fig(|f| f.series.push(s));
}

// ---------------------------------------------------------------------------
// Colours and line specs
// ---------------------------------------------------------------------------

/// Resolve a colour name, single-letter code or `#hex` string.
pub fn color_name(s: &str) -> Option<String> {
    let c = match s.trim().to_ascii_lowercase().as_str() {
        "r" | "red" => "#ff0000",
        "g" | "green" => "#00a000",
        "b" | "blue" => "#0000ff",
        "k" | "black" => "#000000",
        "m" | "magenta" => "#ff00ff",
        "c" | "cyan" => "#00bfbf",
        "y" | "yellow" => "#d0b000",
        "w" | "white" => "#ffffff",
        "none" => "none",
        h if h.starts_with('#') && (h.len() == 7 || h.len() == 4) && h[1..].chars().all(|c| c.is_ascii_hexdigit()) => {
            return Some(h.to_string());
        }
        _ => return None,
    };
    Some(c.to_string())
}

fn rgb_hex(r: f64, g: f64, b: f64) -> String {
    let c = |v: f64| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    format!("#{:02x}{:02x}{:02x}", c(r), c(g), c(b))
}

/// Parsed line specification such as `"r--o"` or `"b;label;"`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Spec {
    /// Colour, if given.
    pub color: Option<String>,
    /// Line style, if given.
    pub line: Option<LineStyle>,
    /// Marker, if given.
    pub marker: Option<char>,
    /// Octave `;label;` legend text.
    pub label: Option<String>,
}

/// Parse an Octave format specification; returns `None` if `s` is not one.
pub fn parse_line_spec(s: &str) -> Option<Spec> {
    let mut spec = Spec::default();
    let mut rest = s;
    if let Some(start) = s.find(';') {
        let tail = &s[start + 1..];
        let end = tail.find(';')?;
        spec.label = Some(tail[..end].to_string());
        rest = &s[..start];
        if !tail[end + 1..].is_empty() {
            return None;
        }
    }
    let chars: Vec<char> = rest.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        match c {
            '-' => {
                if chars.get(i + 1) == Some(&'-') {
                    spec.line = Some(LineStyle::Dashed);
                    i += 1;
                } else if chars.get(i + 1) == Some(&'.') {
                    spec.line = Some(LineStyle::DashDot);
                    i += 1;
                } else {
                    spec.line = Some(LineStyle::Solid);
                }
            }
            ':' => spec.line = Some(LineStyle::Dotted),
            'r' | 'g' | 'b' | 'c' | 'm' | 'y' | 'k' | 'w' => {
                spec.color = color_name(&c.to_string())
            }
            '+' | 'o' | '*' | '.' | 'x' | 's' | 'd' | '^' | 'v' | '<' | '>' | 'p' | 'h' => {
                spec.marker = Some(c)
            }
            ' ' => {}
            _ => return None,
        }
        i += 1;
    }
    Some(spec)
}

/// Parse a simple spec into a colour and series kind (`Scatter` when the
/// spec has a marker but no line style).
pub fn parse_spec(spec: &str, index: usize) -> (String, Kind) {
    let p = parse_line_spec(spec).unwrap_or_default();
    let color = p.color.unwrap_or_else(|| COLORS[index % COLORS.len()].to_string());
    let kind = if p.marker.is_some() && p.line.is_none() { Kind::Scatter } else { Kind::Line };
    (color, kind)
}

// ---------------------------------------------------------------------------
// Colormaps
// ---------------------------------------------------------------------------

/// Names accepted by [`colormap_by_name`].
pub const COLORMAPS: &[&str] = &[
    "viridis", "parula", "jet", "gray", "grey", "hot", "cool", "spring", "summer", "autumn",
    "winter", "bone", "copper", "hsv", "turbo",
];

fn interp_anchors(anchors: &[[f64; 3]], n: usize) -> Vec<[f64; 3]> {
    (0..n)
        .map(|i| {
            let t = if n > 1 { i as f64 / (n - 1) as f64 } else { 0.0 };
            let p = t * (anchors.len() - 1) as f64;
            let k = (p.floor() as usize).min(anchors.len() - 2);
            let f = p - k as f64;
            let (a, b) = (anchors[k], anchors[k + 1]);
            [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f]
        })
        .collect()
}

/// Build an `n`-row colormap by name (`viridis`, `parula`, `jet`, `gray`,
/// `hot`, `cool`, `spring`, `summer`, `autumn`, `winter`, `bone`, `copper`,
/// `hsv`).
pub fn colormap_by_name(name: &str, n: usize) -> Option<Vec<[f64; 3]>> {
    let lin = |i: usize| if n > 1 { i as f64 / (n - 1) as f64 } else { 0.0 };
    let rows: Vec<[f64; 3]> = match name.to_ascii_lowercase().as_str() {
        "viridis" => interp_anchors(
            &[
                [0.267, 0.005, 0.329],
                [0.283, 0.141, 0.458],
                [0.254, 0.265, 0.530],
                [0.207, 0.372, 0.553],
                [0.164, 0.471, 0.558],
                [0.128, 0.567, 0.551],
                [0.135, 0.659, 0.518],
                [0.267, 0.749, 0.441],
                [0.478, 0.821, 0.318],
                [0.741, 0.873, 0.150],
                [0.993, 0.906, 0.144],
            ],
            n,
        ),
        "parula" => interp_anchors(
            &[
                [0.208, 0.166, 0.529],
                [0.012, 0.388, 0.882],
                [0.020, 0.533, 0.831],
                [0.078, 0.639, 0.737],
                [0.259, 0.718, 0.584],
                [0.588, 0.749, 0.416],
                [0.851, 0.729, 0.337],
                [0.988, 0.808, 0.180],
                [0.976, 0.984, 0.055],
            ],
            n,
        ),
        "jet" | "turbo" => (0..n)
            .map(|i| {
                let t = lin(i);
                let f = |o: f64| (1.5 - (4.0 * t - o).abs()).clamp(0.0, 1.0);
                [f(3.0), f(2.0), f(1.0)]
            })
            .collect(),
        "gray" | "grey" => (0..n).map(|i| [lin(i); 3]).collect(),
        "hot" => (0..n)
            .map(|i| {
                let t = lin(i);
                [(3.0 * t).min(1.0), (3.0 * t - 1.0).clamp(0.0, 1.0), (3.0 * t - 2.0).clamp(0.0, 1.0)]
            })
            .collect(),
        "cool" => (0..n).map(|i| [lin(i), 1.0 - lin(i), 1.0]).collect(),
        "spring" => (0..n).map(|i| [1.0, lin(i), 1.0 - lin(i)]).collect(),
        "summer" => (0..n).map(|i| [lin(i), 0.5 + lin(i) / 2.0, 0.4]).collect(),
        "autumn" => (0..n).map(|i| [1.0, lin(i), 0.0]).collect(),
        "winter" => (0..n).map(|i| [0.0, lin(i), 1.0 - lin(i) / 2.0]).collect(),
        "bone" => interp_anchors(&[[0.0, 0.0, 0.0], [0.319, 0.319, 0.444], [0.652, 0.777, 0.777], [1.0, 1.0, 1.0]], n),
        "copper" => (0..n).map(|i| [(1.25 * lin(i)).min(1.0), 0.7812 * lin(i), 0.4975 * lin(i)]).collect(),
        "hsv" => (0..n)
            .map(|i| {
                let h = if n > 0 { i as f64 / n as f64 * 6.0 } else { 0.0 };
                let x = 1.0 - ((h % 2.0) - 1.0).abs();
                match h as usize {
                    0 => [1.0, x, 0.0],
                    1 => [x, 1.0, 0.0],
                    2 => [0.0, 1.0, x],
                    3 => [0.0, x, 1.0],
                    4 => [x, 0.0, 1.0],
                    _ => [1.0, 0.0, x],
                }
            })
            .collect(),
        _ => return None,
    };
    Some(rows)
}

/// The current colormap (default: 64-entry viridis).
pub fn current_colormap() -> Vec<[f64; 3]> {
    CMAP.with(|c| c.borrow().clone()).unwrap_or_else(|| colormap_by_name("viridis", 64).unwrap())
}

/// Set the current colormap.
pub fn set_colormap(map: Vec<[f64; 3]>) {
    CMAP.with(|c| *c.borrow_mut() = Some(map));
}

fn cmap_matrix(rows: &[[f64; 3]]) -> Matrix {
    Matrix::from_shape_fn((rows.len(), 3), |(i, j)| rows[i][j])
}

fn map_color(map: &[[f64; 3]], v: f64, lo: f64, hi: f64) -> String {
    if !v.is_finite() || map.is_empty() {
        return "none".into();
    }
    let t = if hi > lo { ((v - lo) / (hi - lo)).clamp(0.0, 1.0) } else { 0.5 };
    let k = ((t * map.len() as f64).floor() as usize).min(map.len() - 1);
    let c = map[k];
    rgb_hex(c[0], c[1], c[2])
}

fn direct_color(map: &[[f64; 3]], v: f64) -> String {
    if !v.is_finite() || map.is_empty() {
        return "none".into();
    }
    let k = (v.round().max(1.0) as usize - 1).min(map.len() - 1);
    let c = map[k];
    rgb_hex(c[0], c[1], c[2])
}
// ---------------------------------------------------------------------------
// Simple public API (kept for the transpiler and older callers)
// ---------------------------------------------------------------------------

fn columns_of(m: &Matrix) -> Vec<Vec<f64>> {
    if m.nrows() == 1 || m.ncols() == 1 {
        vec![m.iter().copied().collect()]
    } else {
        m.columns().into_iter().map(|c| c.to_vec()).collect()
    }
}

/// Pair up `x` and `y` data into series following Octave's rules: vectors
/// must have equal length; a matrix is split along the dimension matching
/// the vector length (columns first).
fn pair_xy(name: &str, x: &Matrix, y: &Matrix) -> Result<Vec<(Vec<f64>, Vec<f64>)>> {
    let is_vec = |m: &Matrix| m.nrows() == 1 || m.ncols() == 1;
    let split = |m: &Matrix, n: usize| -> Option<Vec<Vec<f64>>> {
        if m.nrows() == n {
            Some(m.columns().into_iter().map(|c| c.to_vec()).collect())
        } else if m.ncols() == n {
            Some(m.rows().into_iter().map(|r| r.to_vec()).collect())
        } else {
            None
        }
    };
    let err = || Error::new(format!("{name}: vectors must be the same length"));
    if x.is_empty() && y.is_empty() {
        return Ok(vec![]);
    }
    match (is_vec(x), is_vec(y)) {
        (true, true) => {
            if x.len() != y.len() {
                return Err(err());
            }
            Ok(vec![(x.iter().copied().collect(), y.iter().copied().collect())])
        }
        (true, false) => {
            let xv: Vec<f64> = x.iter().copied().collect();
            Ok(split(y, xv.len()).ok_or_else(err)?.into_iter().map(|c| (xv.clone(), c)).collect())
        }
        (false, true) => {
            let yv: Vec<f64> = y.iter().copied().collect();
            Ok(split(x, yv.len()).ok_or_else(err)?.into_iter().map(|c| (c, yv.clone())).collect())
        }
        (false, false) => {
            if x.dim() != y.dim() {
                return Err(err());
            }
            Ok(columns_of(x).into_iter().zip(columns_of(y)).collect())
        }
    }
}

/// `plot(x, y, spec)`: adds one line series per column.
pub fn plot(x: &Matrix, y: &Matrix, spec: &str) -> Result<()> {
    let pairs = pair_xy("plot", x, y)?;
    newplot();
    let sp = parse_line_spec(spec).unwrap_or_default();
    for (xv, yv) in pairs {
        let mut s = Series { x: xv, y: yv, color: sp.color.clone().unwrap_or_else(next_color), label: sp.label.clone(), ..Default::default() };
        s.style.marker = sp.marker;
        s.style.line = sp.line.unwrap_or(if sp.marker.is_some() { LineStyle::None } else { LineStyle::Solid });
        if s.style.line == LineStyle::None {
            s.kind = Kind::Scatter;
        }
        push(s);
    }
    Ok(())
}

/// `scatter(x, y)`.
pub fn scatter(x: &Matrix, y: &Matrix) -> Result<()> {
    call("scatter", &[PlotArg::Num(x.clone()), PlotArg::Num(y.clone())], 0).map(|_| ())
}

/// `bar(x, y)`.
pub fn bar(x: &Matrix, y: &Matrix) -> Result<()> {
    call("bar", &[PlotArg::Num(x.clone()), PlotArg::Num(y.clone())], 0).map(|_| ())
}

/// Sets the axes title.
pub fn title(t: &str) {
    with_fig(|f| f.title = Some(t.to_string()))
}
/// Sets the horizontal axis label.
pub fn xlabel(t: &str) {
    with_fig(|f| f.xlabel = Some(t.to_string()))
}
/// Sets the vertical axis label.
pub fn ylabel(t: &str) {
    with_fig(|f| f.ylabel = Some(t.to_string()))
}
/// Sets the depth axis label.
pub fn zlabel(t: &str) {
    with_fig(|f| f.zlabel = Some(t.to_string()))
}
/// Sets legend labels, in the same order as the current series, and shows the legend.
pub fn legend(labels: Vec<String>) {
    with_fig(|f| {
        f.legend = labels;
        f.legend_on = true;
    })
}
/// Enables or disables the coordinate grid.
pub fn grid(on: bool) {
    with_fig(|f| {
        f.grid = on;
        if !on {
            f.grid_minor = false;
        }
    })
}
/// Enables or disables accumulation of new series on the current axes.
pub fn hold(on: bool) {
    with_fig(|f| f.hold = on)
}
/// `xlim([lo hi])`.
pub fn xlim(lo: f64, hi: f64) {
    with_fig(|f| f.xlim = Some((lo, hi)))
}
/// `ylim([lo hi])`.
pub fn ylim(lo: f64, hi: f64) {
    with_fig(|f| f.ylim = Some((lo, hi)))
}

/// `figure`/`close all`: starts a fresh figure (also resets the colormap
/// and super title).
pub fn reset() {
    with_fig(|f| *f = Figure::default());
    GRID.with(|g| *g.borrow_mut() = Grid::default());
    SGTITLE.with(|s| *s.borrow_mut() = None);
    CMAP.with(|c| *c.borrow_mut() = None);
}

/// Marks the figure as saved so the next primitive starts a new one (unless `hold on`).
pub fn finish_figure() {
    GRID.with(|g| *g.borrow_mut() = Grid::default());
    SGTITLE.with(|s| *s.borrow_mut() = None);
    with_fig(|f| f.replace_next = true)
}

/// True if the current figure has content that has not been saved yet.
pub fn has_data() -> bool {
    let nonempty = |f: &Figure| !f.series.is_empty() || !f.texts.is_empty();
    with_fig(|f| nonempty(f) && !f.replace_next) || GRID.with(|g| g.borrow().panels.iter().flatten().any(nonempty))
}

/// Current figure number (`gcf`).
pub fn figure_number() -> usize {
    FIGNUM.with(|n| *n.borrow())
}

/// Sets the current figure number (the caller is responsible for saving or
/// resetting the previous figure).
pub fn set_figure_number(n: usize) {
    FIGNUM.with(|f| *f.borrow_mut() = n.max(1))
}

/// `subplot(rows, cols, index)`: selects a panel (1-based, row-major) of a rows x cols layout.
pub fn subplot(rows: usize, cols: usize, index: usize) -> Result<()> {
    if rows == 0 || cols == 0 || index == 0 || index > rows * cols {
        return Err(Error::new("subplot: INDEX must be between 1 and ROWS*COLS"));
    }
    GRID.with(|g| {
        let mut g = g.borrow_mut();
        let mut cur = CURRENT.with(|c| c.borrow().clone());
        if g.panels.is_empty() || (g.rows, g.cols) != (rows, cols) {
            // A figure drawn before the first subplot call is discarded, as in Octave.
            *g = Grid { rows, cols, active: index - 1, panels: vec![None; rows * cols] };
            cur = Figure::default();
        }
        let prev = g.active;
        g.panels[prev] = Some(cur);
        g.active = index - 1;
        let mut next = g.panels[index - 1].take().unwrap_or_default();
        next.replace_next = false;
        CURRENT.with(|c| *c.borrow_mut() = next);
    });
    Ok(())
}

/// A copy of the current axes.
pub fn current() -> Figure {
    CURRENT.with(|c| c.borrow().clone())
}

/// Render the whole current figure (all subplot panels and `sgtitle`) as SVG.
pub fn current_svg() -> String {
    let cur = current();
    let sg = SGTITLE.with(|s| s.borrow().clone());
    let grid = GRID.with(|g| {
        let g = g.borrow();
        (!g.panels.is_empty()).then(|| {
            let mut panels = g.panels.clone();
            panels[g.active] = Some(cur.clone());
            (g.rows, g.cols, panels)
        })
    });
    let (rows, cols, panels) = grid.unwrap_or((1, 1, vec![Some(cur)]));
    let (pw, ph) = if rows * cols == 1 { (640.0, 480.0) } else { (640.0, 360.0) };
    let top = if sg.is_some() { 30.0 } else { 0.0 };
    let (w, h) = (pw * cols as f64, ph * rows as f64 + top);
    let mut o = format!(
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w}\" height=\"{h}\" viewBox=\"0 0 {w} {h}\" font-family=\"sans-serif\" font-size=\"12\">\n<rect width=\"100%\" height=\"100%\" fill=\"white\"/>\n"
    );
    if let Some(t) = sg {
        let _ = writeln!(o, "<text x=\"{}\" y=\"20\" text-anchor=\"middle\" font-size=\"16\" font-weight=\"bold\">{}</text>", w / 2.0, esc(&t));
    }
    for (i, p) in panels.iter().enumerate() {
        let fig = p.clone().unwrap_or_default();
        let _ = writeln!(
            o,
            "<g transform=\"translate({},{})\">\n{}</g>",
            (i % cols) as f64 * pw,
            (i / cols) as f64 * ph + top,
            fig.render(pw, ph, i)
        );
    }
    o + "</svg>\n"
}

/// Write the current figure to `path` as SVG and mark it finished.
pub fn save_svg(path: &str) -> Result<()> {
    let svg = current_svg();
    std::fs::write(path, svg).map_err(|e| Error::new(format!("print: unable to write {path}: {e}")))?;
    finish_figure();
    Ok(())
}

fn esc(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

// ---------------------------------------------------------------------------
// Numeric helpers: ticks, histogram, contours
// ---------------------------------------------------------------------------

/// A "nice" tick step (1, 2, 5 x 10^k) giving roughly five intervals.
pub fn nice_step(range: f64) -> f64 {
    if !(range > 0.0) || !range.is_finite() {
        return 1.0;
    }
    let raw = range / 5.0;
    let p = 10f64.powf(raw.log10().floor());
    let m = raw / p;
    let k = if m < 1.5 { 1.0 } else if m < 3.0 { 2.0 } else if m < 7.0 { 5.0 } else { 10.0 };
    k * p
}

/// Linear tick positions within `[lo, hi]`.
pub fn linear_ticks(lo: f64, hi: f64) -> Vec<f64> {
    let step = nice_step(hi - lo);
    let mut v = Vec::new();
    let mut t = (lo / step - 1e-9).ceil() * step;
    while t <= hi + step * 1e-9 && v.len() < 100 {
        v.push(if t.abs() < step * 1e-9 { 0.0 } else { t });
        t += step;
    }
    v
}

/// Expand automatic limits outwards to tick multiples.
fn nice_limits(lo: f64, hi: f64) -> (f64, f64) {
    let step = nice_step(hi - lo);
    ((lo / step + 1e-9).floor() * step, (hi / step - 1e-9).ceil() * step)
}

/// Tick positions on a logarithmic axis covering `[lo, hi]` (both > 0):
/// decades, plus 2..9 multiples when the range spans fewer than two decades.
pub fn log_ticks(lo: f64, hi: f64) -> Vec<f64> {
    if !(lo > 0.0 && hi > lo) {
        return vec![];
    }
    let (e0, e1) = (lo.log10().floor() as i32, hi.log10().ceil() as i32);
    let fine = hi / lo < 100.0;
    let step = ((e1 - e0) as f64 / 8.0).ceil().max(1.0) as i32;
    let mut v = Vec::new();
    let mut e = e0;
    while e <= e1 {
        let base = 10f64.powi(e);
        let mults: &[f64] = if fine { &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0] } else { &[1.0] };
        for m in mults {
            let t = m * base;
            if t >= lo * (1.0 - 1e-9) && t <= hi * (1.0 + 1e-9) {
                v.push(t);
            }
        }
        e += if fine { 1 } else { step };
    }
    v
}

/// Octave `hist` bin centres for `n` bins.
pub fn hist_centers(data: &[f64], n: usize) -> Vec<f64> {
    let fin: Vec<f64> = data.iter().copied().filter(|v| v.is_finite()).collect();
    let (mut lo, mut hi) = fin.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
    if fin.is_empty() {
        lo = 0.0;
        hi = 1.0;
    }
    if lo == hi {
        lo -= 0.5;
        hi += 0.5;
    }
    let delta = (hi - lo) / n as f64 / 2.0;
    (0..n)
        .map(|i| if n == 1 { (lo + hi) / 2.0 } else { lo + delta + (hi - lo - 2.0 * delta) * i as f64 / (n - 1) as f64 })
        .collect()
}

/// Count `data` into bins with the given centres (bin edges at midpoints).
pub fn hist_counts(data: &[f64], centers: &[f64]) -> Vec<f64> {
    let cut: Vec<f64> = centers.windows(2).map(|w| (w[0] + w[1]) / 2.0).collect();
    let mut counts = vec![0.0; centers.len()];
    for &v in data.iter().filter(|v| !v.is_nan()) {
        let k = cut.partition_point(|&c| c < v);
        if let Some(c) = counts.get_mut(k) {
            *c += 1.0;
        }
    }
    counts
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
struct EdgeKey(usize, usize, bool);

/// Iso-lines of `z` (rows follow `y`, columns follow `x`) at `level`, using
/// marching squares with centre-value saddle disambiguation. Each returned
/// polyline is a list of `(x, y)` points.
pub fn contour_lines(x: &[f64], y: &[f64], z: &Matrix, level: f64) -> Vec<Vec<(f64, f64)>> {
    use std::collections::HashMap;
    let (nr, nc) = z.dim();
    if nr < 2 || nc < 2 {
        return vec![];
    }
    let pt = |a: (usize, usize), b: (usize, usize)| -> (f64, f64) {
        let (za, zb) = (z[a], z[b]);
        let t = if zb != za { ((level - za) / (zb - za)).clamp(0.0, 1.0) } else { 0.5 };
        (x[a.1] + (x[b.1] - x[a.1]) * t, y[a.0] + (y[b.0] - y[a.0]) * t)
    };
    let mut points: HashMap<EdgeKey, (f64, f64)> = HashMap::new();
    let mut segs: Vec<(EdgeKey, EdgeKey)> = Vec::new();
    for i in 0..nr - 1 {
        for j in 0..nc - 1 {
            let c = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)];
            if c.iter().any(|&p| !z[p].is_finite()) {
                continue;
            }
            let above: Vec<bool> = c.iter().map(|&p| z[p] > level).collect();
            // Edges: 0 bottom (c0-c1), 1 right (c1-c2), 2 top (c3-c2), 3 left (c0-c3).
            let edges = [
                (EdgeKey(i, j, true), c[0], c[1]),
                (EdgeKey(i, j + 1, false), c[1], c[2]),
                (EdgeKey(i + 1, j, true), c[3], c[2]),
                (EdgeKey(i, j, false), c[0], c[3]),
            ];
            let crossing: Vec<usize> = (0..4).filter(|&e| above[[0, 1, 3, 0][e]] != above[[1, 2, 2, 3][e]]).collect();
            for &e in &crossing {
                let (k, a, b) = edges[e];
                points.entry(k).or_insert_with(|| pt(a, b));
            }
            match crossing.len() {
                2 => segs.push((edges[crossing[0]].0, edges[crossing[1]].0)),
                4 => {
                    let center = (z[c[0]] + z[c[1]] + z[c[2]] + z[c[3]]) / 4.0 > level;
                    if center == above[0] {
                        // corners 1 and 3 are isolated
                        segs.push((edges[0].0, edges[1].0));
                        segs.push((edges[2].0, edges[3].0));
                    } else {
                        segs.push((edges[0].0, edges[3].0));
                        segs.push((edges[1].0, edges[2].0));
                    }
                }
                _ => {}
            }
        }
    }
    let mut by_key: HashMap<EdgeKey, Vec<usize>> = HashMap::new();
    for (k, s) in segs.iter().enumerate() {
        by_key.entry(s.0).or_default().push(k);
        by_key.entry(s.1).or_default().push(k);
    }
    let mut used = vec![false; segs.len()];
    let mut lines = Vec::new();
    let next_from = |key: EdgeKey, used: &mut Vec<bool>| -> Option<EdgeKey> {
        let k = *by_key.get(&key)?.iter().find(|&&k| !used[k])?;
        used[k] = true;
        Some(if segs[k].0 == key { segs[k].1 } else { segs[k].0 })
    };
    for s in 0..segs.len() {
        if used[s] {
            continue;
        }
        used[s] = true;
        let mut chain = vec![segs[s].0, segs[s].1];
        while let Some(k) = next_from(*chain.last().unwrap(), &mut used) {
            chain.push(k);
        }
        let mut back = Vec::new();
        while let Some(k) = next_from(*back.last().unwrap_or(&chain[0]), &mut used) {
            back.push(k);
        }
        back.reverse();
        back.extend(chain);
        lines.push(back.iter().map(|k| points[k]).collect());
    }
    lines
}

/// Clip a polygon with per-vertex values to `lo <= z <= hi`.
fn clip_band(poly: &[(f64, f64, f64)], lo: f64, hi: f64) -> Vec<(f64, f64)> {
    fn clip(p: &[(f64, f64, f64)], keep: impl Fn(f64) -> bool, level: f64) -> Vec<(f64, f64, f64)> {
        let mut out = Vec::new();
        for i in 0..p.len() {
            let (a, b) = (p[i], p[(i + 1) % p.len()]);
            let (ka, kb) = (keep(a.2), keep(b.2));
            if ka {
                out.push(a);
            }
            if ka != kb {
                let t = if b.2 != a.2 { (level - a.2) / (b.2 - a.2) } else { 0.5 };
                out.push((a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t, level));
            }
        }
        out
    }
    let p = if lo.is_finite() { clip(poly, |v| v >= lo, lo) } else { poly.to_vec() };
    let p = if hi.is_finite() && !p.is_empty() { clip(&p, |v| v <= hi, hi) } else { p };
    p.into_iter().map(|(x, y, _)| (x, y)).collect()
}

/// Default contour levels: nice values strictly inside `(zmin, zmax)`, or
/// `n` evenly spaced interior levels.
pub fn contour_levels(zmin: f64, zmax: f64, n: Option<usize>) -> Vec<f64> {
    if !(zmax > zmin) {
        return vec![zmin];
    }
    match n {
        Some(n) => (1..=n).map(|k| zmin + (zmax - zmin) * k as f64 / (n + 1) as f64).collect(),
        None => linear_ticks(zmin, zmax).into_iter().filter(|&v| v > zmin && v < zmax).collect(),
    }
}
// ---------------------------------------------------------------------------
// Name-based dispatcher
// ---------------------------------------------------------------------------

/// An argument to a plotting function.
#[derive(Clone, Debug, PartialEq)]
pub enum PlotArg {
    /// Numeric matrix.
    Num(Matrix),
    /// String.
    Str(String),
    /// List of strings (cell array of strings).
    List(Vec<String>),
}

/// Every function name handled by [`call`].
pub const FUNCTIONS: &[&str] = &[
    "plot", "semilogx", "semilogy", "loglog", "plot3", "line", "stairs", "stem", "area", "fill",
    "patch", "errorbar", "polar", "quiver", "scatter", "scatter3", "bar", "barh", "hist",
    "histogram", "pie", "imagesc", "image", "pcolor", "surf", "mesh", "contour", "contourf",
    "colorbar", "colormap", "caxis", "clim", "shading", "view", "axis", "xticks", "yticks",
    "zticks", "xticklabels", "yticklabels", "xlim", "ylim", "zlim", "title", "xlabel", "ylabel",
    "zlabel", "text", "sgtitle", "legend", "box", "grid", "hold", "ishold", "figure", "clf",
    "cla", "close", "gcf", "gca", "subplot", "drawnow", "print", "saveas", "newplot", "refresh",
    "viridis", "parula", "jet", "gray", "hot", "cool", "spring", "summer", "autumn", "winter",
    "bone", "copper", "hsv",
];

/// Properties recognised in property/value pairs. Unlisted names are not
/// treated as properties; listed but unused ones are accepted and ignored.
const PROPS: &[&str] = &[
    "linewidth", "color", "linestyle", "marker", "markersize", "markerfacecolor",
    "markeredgecolor", "displayname", "facecolor", "edgecolor", "facealpha", "edgealpha",
    "linecolor", "levellist", "levelstep", "showtext", "barwidth", "basevalue", "autoscale",
    "autoscalefactor", "maxheadsize", "numbins", "binedges", "binwidth", "normalization",
    "fontsize", "fontweight", "fontname", "fontangle", "horizontalalignment",
    "verticalalignment", "interpreter", "location", "orientation", "units", "position",
    "visible", "tag", "linejoin", "rotation", "backgroundcolor", "margin", "textcolor",
    "showbaseline", "clipping", "handlevisibility", "userdata", "alphadata", "cdatamapping",
];

static HANDLE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(100);

fn handle_out(nargout: usize) -> Option<Vec<Matrix>> {
    if nargout == 0 {
        Some(vec![])
    } else {
        Some(vec![crate::scalar(HANDLE.fetch_add(1, std::sync::atomic::Ordering::Relaxed) as f64)])
    }
}

fn arg_str(a: Option<&PlotArg>) -> Option<&str> {
    match a {
        Some(PlotArg::Str(s)) => Some(s),
        _ => None,
    }
}

fn arg_num(a: Option<&PlotArg>) -> Option<&Matrix> {
    match a {
        Some(PlotArg::Num(m)) => Some(m),
        _ => None,
    }
}

fn vec_of(m: &Matrix) -> Vec<f64> {
    m.iter().copied().collect()
}

fn scalar_of(name: &str, a: &PlotArg) -> Result<f64> {
    match a {
        PlotArg::Num(m) if m.len() == 1 => Ok(m[[0, 0]]),
        _ => Err(Error::new(format!("{name}: expected a numeric scalar"))),
    }
}

fn text_of(name: &str, a: &PlotArg) -> Result<String> {
    Ok(match a {
        PlotArg::Str(s) => s.clone(),
        PlotArg::List(l) => l.join("\n"),
        PlotArg::Num(m) => m.iter().map(|&v| crate::format::fmt_g(v, 5, false)).collect::<Vec<_>>().join(" "),
    })
    .map_err(|e: Error| Error::new(format!("{name}: {e}")))
}

fn is_prop(a: &PlotArg) -> bool {
    matches!(a, PlotArg::Str(s) if PROPS.contains(&s.to_ascii_lowercase().as_str()))
}

type Props = Vec<(String, PlotArg)>;

/// Split trailing property/value pairs off the positional arguments.
fn split_props(name: &str, args: &[PlotArg]) -> Result<(Vec<PlotArg>, Props)> {
    let Some(start) = args.iter().position(is_prop) else { return Ok((args.to_vec(), vec![])) };
    let mut props = Vec::new();
    let mut i = start;
    while i < args.len() {
        let PlotArg::Str(p) = &args[i] else {
            return Err(Error::new(format!("{name}: expected a property name")));
        };
        let v = args.get(i + 1).ok_or_else(|| Error::new(format!("{name}: property '{p}' requires a value")))?;
        props.push((p.to_ascii_lowercase(), v.clone()));
        i += 2;
    }
    Ok((args[..start].to_vec(), props))
}

fn prop<'a>(props: &'a Props, key: &str) -> Option<&'a PlotArg> {
    props.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v)
}

/// Parse a colour argument: name, letter, `#hex` or a 1x3 RGB vector.
fn color_arg(name: &str, a: &PlotArg) -> Result<String> {
    match a {
        PlotArg::Str(s) => color_name(s).ok_or_else(|| Error::new(format!("{name}: invalid color '{s}'"))),
        PlotArg::Num(m) if m.len() == 3 => {
            let v = vec_of(m);
            let k = if v.iter().any(|&c| c > 1.0) { 255.0 } else { 1.0 };
            Ok(rgb_hex(v[0] / k, v[1] / k, v[2] / k))
        }
        _ => Err(Error::new(format!("{name}: invalid color value"))),
    }
}

fn marker_of(name: &str, s: &str) -> Result<Option<char>> {
    Ok(match s.to_ascii_lowercase().as_str() {
        "none" => None,
        "o" | "circle" => Some('o'),
        "s" | "square" => Some('s'),
        "d" | "diamond" => Some('d'),
        "^" | "v" | "<" | ">" | "+" | "*" | "." | "x" | "p" | "h" => s.chars().next(),
        "pentagram" => Some('p'),
        "hexagram" => Some('h'),
        _ => return Err(Error::new(format!("{name}: invalid marker '{s}'"))),
    })
}

fn line_style_of(name: &str, s: &str) -> Result<LineStyle> {
    Ok(match s {
        "-" => LineStyle::Solid,
        "--" => LineStyle::Dashed,
        ":" => LineStyle::Dotted,
        "-." => LineStyle::DashDot,
        "none" => LineStyle::None,
        _ => return Err(Error::new(format!("{name}: invalid line style '{s}'"))),
    })
}

/// Apply the style properties shared by most graphics objects.
fn apply_props(name: &str, s: &mut Series, props: &Props) -> Result<()> {
    for (k, v) in props {
        let num = || scalar_of(name, v);
        let st = || arg_str(Some(v)).ok_or_else(|| Error::new(format!("{name}: property '{k}' expects a string")));
        match k.as_str() {
            "linewidth" => s.style.width = num()? * 4.0 / 3.0,
            "color" => {
                s.color = color_arg(name, v)?;
                if matches!(s.kind, Kind::Fill | Kind::Bar) {
                    s.fill = Some(Paint::Rgb(s.color.clone()));
                }
            }
            "linecolor" => s.color = color_arg(name, v)?,
            "linestyle" => s.style.line = line_style_of(name, st()?)?,
            "marker" => s.style.marker = marker_of(name, st()?)?,
            "markersize" => s.style.marker_size = num()?,
            "markerfacecolor" => {
                s.style.face = match v {
                    PlotArg::Str(t) if t == "auto" => Some("auto".into()),
                    PlotArg::Str(t) if t == "none" => None,
                    _ => Some(color_arg(name, v)?),
                }
            }
            "markeredgecolor" => {
                if !matches!(v, PlotArg::Str(t) if t == "auto" || t == "none") {
                    s.color = color_arg(name, v)?;
                }
            }
            "displayname" => s.label = Some(text_of(name, v)?),
            "facecolor" => match v {
                PlotArg::Str(t) if t == "none" => s.fill = Some(Paint::None),
                PlotArg::Str(t) if t == "flat" || t == "interp" || t == "auto" => {}
                _ => s.fill = Some(Paint::Rgb(color_arg(name, v)?)),
            },
            "edgecolor" => match v {
                PlotArg::Str(t) if t == "none" => s.style.edge = None,
                PlotArg::Str(t) if t == "flat" || t == "interp" || t == "auto" => {}
                _ => s.style.edge = Some(color_arg(name, v)?),
            },
            "facealpha" => s.style.alpha = num()?.clamp(0.0, 1.0),
            _ => {}
        }
    }
    Ok(())
}

/// Call the plotting function `name`. Returns `Ok(None)` if `name` is not a
/// plotting function, otherwise the output values (empty when nothing is
/// returned). Graphics functions return a numeric handle when `nargout > 0`.
pub fn call(name: &str, args: &[PlotArg], nargout: usize) -> Result<Option<Vec<Matrix>>> {
    if COLORMAPS.contains(&name) && FUNCTIONS.contains(&name) {
        let rows = match args.first() {
            Some(a) => scalar_of(name, a)?.max(0.0) as usize,
            None => current_colormap().len(),
        };
        return Ok(Some(vec![cmap_matrix(&colormap_by_name(name, rows).unwrap())]));
    }
    let out = match name {
        "plot" => lines(name, args, nargout, (Scale::Linear, Scale::Linear), false)?,
        "semilogx" => lines(name, args, nargout, (Scale::Log, Scale::Linear), false)?,
        "semilogy" => lines(name, args, nargout, (Scale::Linear, Scale::Log), false)?,
        "loglog" => lines(name, args, nargout, (Scale::Log, Scale::Log), false)?,
        "plot3" => plot3(args, nargout)?,
        "line" => lines(name, args, nargout, (Scale::Linear, Scale::Linear), true)?,
        "stairs" => stairs(args, nargout)?,
        "stem" => stem(args, nargout)?,
        "area" => area(args, nargout)?,
        "fill" | "patch" => fill(name, args, nargout)?,
        "errorbar" => errorbar(args, nargout)?,
        "polar" => polar(args, nargout)?,
        "quiver" => quiver(args, nargout)?,
        "scatter" | "scatter3" => scatter_fn(name, args, nargout)?,
        "bar" | "barh" => bar_fn(name, args, nargout)?,
        "hist" => hist(args, nargout)?,
        "histogram" => histogram(args, nargout)?,
        "pie" => pie(args, nargout)?,
        "imagesc" | "image" => image(name, args, nargout)?,
        "pcolor" | "surf" | "mesh" => surface(name, args, nargout)?,
        "contour" | "contourf" => contour(name, args, nargout)?,
        _ => return axes_call(name, args, nargout),
    };
    Ok(Some(out))
}
/// Split positional arguments into `(numeric..., spec?)` groups of at most
/// `dims` numeric arguments each.
fn groups(name: &str, pos: &[PlotArg], dims: usize) -> Result<Vec<(Vec<Matrix>, Spec)>> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < pos.len() {
        let mut nums = Vec::new();
        while nums.len() < dims {
            match pos.get(i) {
                Some(PlotArg::Num(m)) => {
                    nums.push(m.clone());
                    i += 1;
                }
                _ => break,
            }
        }
        if nums.is_empty() {
            let shown = match &pos[i] {
                PlotArg::Str(s) => s.clone(),
                _ => "{...}".into(),
            };
            return Err(Error::new(format!("{name}: invalid format or property '{shown}'")));
        }
        let mut spec = Spec::default();
        if let Some(PlotArg::Str(s)) = pos.get(i) {
            spec = parse_line_spec(s).ok_or_else(|| Error::new(format!("{name}: invalid format or property '{s}'")))?;
            i += 1;
        }
        out.push((nums, spec));
    }
    Ok(out)
}

fn index_x(y: &Matrix) -> Matrix {
    let n = if y.nrows() == 1 { y.ncols() } else { y.nrows() };
    Matrix::from_shape_fn((n, 1), |(i, _)| (i + 1) as f64)
}

fn styled(xv: Vec<f64>, yv: Vec<f64>, sp: &Spec, kind: Kind) -> Series {
    let mut s = Series { x: xv, y: yv, kind, color: sp.color.clone().unwrap_or_else(next_color), label: sp.label.clone(), ..Default::default() };
    s.style.marker = sp.marker;
    s.style.line = sp.line.unwrap_or(if sp.marker.is_some() { LineStyle::None } else { LineStyle::Solid });
    if kind == Kind::Line && s.style.line == LineStyle::None {
        s.kind = Kind::Scatter;
    }
    s
}

/// `plot`, `semilogx`, `semilogy`, `loglog` and `line`.
fn lines(name: &str, args: &[PlotArg], nargout: usize, scales: (Scale, Scale), low: bool) -> Result<Vec<Matrix>> {
    let (pos, props) = split_props(name, args)?;
    let mut pending = Vec::new();
    for (nums, sp) in groups(name, &pos, if low { 3 } else { 2 })? {
        let (x, y) = match nums.len() {
            1 => (index_x(&nums[0]), nums[0].clone()),
            _ => (nums[0].clone(), nums[1].clone()),
        };
        if nums.len() == 3 {
            for ((xv, yv), (_, zv)) in pair_xy(name, &x, &y)?.into_iter().zip(pair_xy(name, &x, &nums[2])?) {
                pending.push((xv, yv, zv, sp.clone()));
            }
        } else {
            for (xv, yv) in pair_xy(name, &x, &y)? {
                pending.push((xv, yv, vec![], sp.clone()));
            }
        }
    }
    if low { lowplot() } else { newplot() }
    with_fig(|f| {
        if !low && (scales.0 == Scale::Log || !f.hold) {
            f.xscale = scales.0;
        }
        if !low && (scales.1 == Scale::Log || !f.hold) {
            f.yscale = scales.1;
        }
    });
    for (xv, yv, zv, sp) in pending {
        let mut s = styled(xv, yv, &sp, Kind::Line);
        s.z = zv;
        apply_props(name, &mut s, &props)?;
        if s.style.line == LineStyle::None && s.style.marker.is_some() {
            s.kind = Kind::Scatter;
        } else if s.kind == Kind::Scatter && s.style.line != LineStyle::None {
            s.kind = Kind::Line;
        }
        if !s.z.is_empty() {
            with_fig(|f| f.view = f.view.or(Some((-37.5, 30.0))));
        }
        push(s);
    }
    Ok(handle_out(nargout).unwrap())
}

fn plot3(args: &[PlotArg], nargout: usize) -> Result<Vec<Matrix>> {
    let (pos, props) = split_props("plot3", args)?;
    let mut pending = Vec::new();
    for (nums, sp) in groups("plot3", &pos, 3)? {
        if nums.len() != 3 {
            return Err(Error::new("plot3: expected X, Y and Z arguments"));
        }
        let xy = pair_xy("plot3", &nums[0], &nums[1])?;
        let xz = pair_xy("plot3", &nums[0], &nums[2])?;
        if xy.len() != xz.len() {
            return Err(Error::new("plot3: X, Y and Z must have the same size"));
        }
        for ((xv, yv), (_, zv)) in xy.into_iter().zip(xz) {
            pending.push((xv, yv, zv, sp.clone()));
        }
    }
    newplot();
    with_fig(|f| f.view = f.view.or(Some((-37.5, 30.0))));
    for (xv, yv, zv, sp) in pending {
        let mut s = styled(xv, yv, &sp, Kind::Line);
        s.z = zv;
        apply_props("plot3", &mut s, &props)?;
        if s.style.line == LineStyle::None {
            s.kind = Kind::Scatter;
        }
        push(s);
    }
    Ok(handle_out(nargout).unwrap())
}

/// Split `(x?, y, spec?)` with an optional x.
fn xy_spec(name: &str, pos: &[PlotArg]) -> Result<(Vec<(Vec<f64>, Vec<f64>)>, Spec, Vec<String>)> {
    let nums: Vec<&Matrix> = pos.iter().filter_map(|a| arg_num(Some(a))).collect();
    let mut spec = Spec::default();
    let mut opts = Vec::new();
    for a in pos.iter() {
        if let PlotArg::Str(s) = a {
            match parse_line_spec(s) {
                Some(p) if !s.is_empty() => spec = p,
                _ => opts.push(s.to_ascii_lowercase()),
            }
        }
    }
    let pairs = match nums.as_slice() {
        [y] | [y, _] if nums.len() == 1 || name == "area" && nums[1].len() == 1 => pair_xy(name, &index_x(y), y)?,
        [x, y, ..] => pair_xy(name, x, y)?,
        _ => return Err(Error::new(format!("{name}: invalid arguments"))),
    };
    Ok((pairs, spec, opts))
}

fn stairs(args: &[PlotArg], nargout: usize) -> Result<Vec<Matrix>> {
    let (pos, props) = split_props("stairs", args)?;
    let (pairs, sp, _) = xy_spec("stairs", &pos)?;
    let steps: Vec<(Vec<f64>, Vec<f64>)> = pairs
        .into_iter()
        .map(|(x, y)| {
            let (mut xs, mut ys) = (Vec::new(), Vec::new());
            for i in 0..x.len() {
                if i > 0 {
                    xs.push(x[i]);
                    ys.push(y[i - 1]);
                }
                xs.push(x[i]);
                ys.push(y[i]);
            }
            (xs, ys)
        })
        .collect();
    if nargout >= 2 {
        let (xs, ys) = steps.into_iter().next().unwrap_or_default();
        let col = |v: Vec<f64>| Matrix::from_shape_vec((v.len(), 1), v).unwrap();
        return Ok(vec![col(xs), col(ys)]);
    }
    newplot();
    for (xs, ys) in steps {
        let mut s = styled(xs, ys, &sp, Kind::Line);
        apply_props("stairs", &mut s, &props)?;
        push(s);
    }
    Ok(handle_out(nargout).unwrap())
}

fn stem(args: &[PlotArg], nargout: usize) -> Result<Vec<Matrix>> {
    let (pos, props) = split_props("stem", args)?;
    let (pairs, sp, opts) = xy_spec("stem", &pos)?;
    newplot();
    for (x, y) in pairs {
        let mut s = styled(x, y, &sp, Kind::Stem);
        s.kind = Kind::Stem;
        s.style.line = sp.line.unwrap_or(LineStyle::Solid);
        s.style.marker = Some(sp.marker.unwrap_or('o'));
        if opts.iter().any(|o| o == "filled") {
            s.style.face = Some("auto".into());
        }
        s.base = vec![0.0];
        apply_props("stem", &mut s, &props)?;
        push(s);
    }
    Ok(handle_out(nargout).unwrap())
}

fn area(args: &[PlotArg], nargout: usize) -> Result<Vec<Matrix>> {
    let (pos, props) = split_props("area", args)?;
    let nums: Vec<&Matrix> = pos.iter().filter_map(|a| arg_num(Some(a))).collect();
    let (x, y, base) = match nums.as_slice() {
        [y] => (index_x(y), (*y).clone(), 0.0),
        [y, b] if b.len() == 1 => (index_x(y), (*y).clone(), b[[0, 0]]),
        [x, y] => ((*x).clone(), (*y).clone(), 0.0),
        [x, y, b] => ((*x).clone(), (*y).clone(), b[[0, 0]]),
        _ => return Err(Error::new("area: invalid arguments")),
    };
    let base = match prop(&props, "basevalue") {
        Some(v) => scalar_of("area", v)?,
        None => base,
    };
    let pairs = pair_xy("area", &x, &y)?;
    newplot();
    let mut bottom: Vec<f64> = vec![base; pairs.first().map_or(0, |p| p.0.len())];
    for (k, (xv, yv)) in pairs.into_iter().enumerate() {
        let top: Vec<f64> = if k == 0 { yv.iter().map(|v| v + 0.0).collect() } else { yv.iter().zip(&bottom).map(|(v, b)| v + b).collect() };
        let top = if k == 0 && base != 0.0 { yv.clone() } else { top };
        let mut px = xv.clone();
        let mut py = top.clone();
        px.extend(xv.iter().rev());
        py.extend(bottom.iter().rev());
        let mut s = Series { x: px, y: py, kind: Kind::Fill, color: "#000000".into(), ..Default::default() };
        s.fill = Some(Paint::Rgb(COLORS[(with_fig(|f| f.series.len())) % COLORS.len()].into()));
        apply_props("area", &mut s, &props)?;
        push(s);
        bottom = top;
    }
    Ok(handle_out(nargout).unwrap())
}

/// Resolve a `fill`/`patch` colour argument into a paint.
fn paint_arg(name: &str, a: &PlotArg) -> Result<Paint> {
    match a {
        PlotArg::Str(s) if s == "none" => Ok(Paint::None),
        PlotArg::Num(m) if m.len() == 3 && m.nrows() == 1 => Ok(Paint::Rgb(color_arg(name, a)?)),
        PlotArg::Num(m) if !m.is_empty() => Ok(Paint::Value(m.iter().sum::<f64>() / m.len() as f64)),
        _ => Ok(Paint::Rgb(color_arg(name, a)?)),
    }
}

fn fill(name: &str, args: &[PlotArg], nargout: usize) -> Result<Vec<Matrix>> {
    let (pos, props) = split_props(name, args)?;
    let mut polys = Vec::new();
    let mut i = 0;
    while i < pos.len() {
        let (Some(x), Some(y)) = (arg_num(pos.get(i)), arg_num(pos.get(i + 1))) else {
            return Err(Error::new(format!("{name}: expected X, Y and C arguments")));
        };
        let c = match pos.get(i + 2) {
            Some(c) => paint_arg(name, c)?,
            None if name == "patch" => Paint::Rgb("#000000".into()),
            None => return Err(Error::new(format!("{name}: expected X, Y and C arguments"))),
        };
        for (xv, yv) in pair_xy(name, x, y)? {
            polys.push((xv, yv, c.clone()));
        }
        i += 3;
    }
    if name == "patch" { lowplot() } else { newplot() }
    for (x, y, c) in polys {
        let mut s = Series { x, y, kind: Kind::Fill, color: "#000000".into(), fill: Some(c.clone()), ..Default::default() };
        if let Paint::Value(v) = c {
            s.crange = Some((v, v));
        }
        apply_props(name, &mut s, &props)?;
        push(s);
    }
    Ok(handle_out(nargout).unwrap())
}

fn errorbar(args: &[PlotArg], nargout: usize) -> Result<Vec<Matrix>> {
    let (pos, props) = split_props("errorbar", args)?;
    let nums: Vec<Vec<f64>> = pos.iter().filter_map(|a| arg_num(Some(a))).map(vec_of).collect();
    let mut spec = Spec::default();
    let (mut horiz, mut both) = (false, false);
    for a in &pos {
        if let PlotArg::Str(s) = a {
            let l = s.to_ascii_lowercase();
            match l.as_str() {
                "horizontal" => horiz = true,
                "both" => both = true,
                "vertical" => {}
                _ => {
                    let has_h = l.contains('>');
                    let has_v = l.contains('~');
                    both |= has_h && has_v;
                    horiz |= has_h && !has_v;
                    let rest: String = s.chars().filter(|c| *c != '~' && *c != '>').collect();
                    spec = parse_line_spec(&rest).ok_or_else(|| Error::new(format!("errorbar: invalid format '{s}'")))?;
                }
            }
        }
    }
    let n_of = |v: &Vec<f64>, n: usize| -> Result<Vec<f64>> {
        match v.len() {
            1 => Ok(vec![v[0]; n]),
            k if k == n => Ok(v.clone()),
            _ => Err(Error::new("errorbar: error data must match the size of Y")),
        }
    };
    let (x, y) = match nums.len() {
        2 => ((1..=nums[0].len()).map(|v| v as f64).collect::<Vec<_>>(), nums[0].clone()),
        3 | 4 | 6 => (nums[0].clone(), nums[1].clone()),
        _ => return Err(Error::new("errorbar: invalid number of numeric arguments")),
    };
    if x.len() != y.len() {
        return Err(Error::new("errorbar: X and Y must have the same length"));
    }
    let n = y.len();
    let empty = || vec![0.0; n];
    let e = |k: usize| n_of(&nums[k], n);
    let mut err = [empty(), empty(), empty(), empty()];
    match nums.len() {
        2 => err[0..2].clone_from_slice(&[e(1)?, e(1)?]),
        3 => {
            if !horiz || both {
                err[0..2].clone_from_slice(&[e(2)?, e(2)?]);
            }
            if horiz || both {
                err[2..4].clone_from_slice(&[e(2)?, e(2)?]);
            }
        }
        4 if both => err = [e(3)?, e(3)?, e(2)?, e(2)?],
        4 if horiz => err[2..4].clone_from_slice(&[e(2)?, e(3)?]),
        4 => err[0..2].clone_from_slice(&[e(2)?, e(3)?]),
        _ => err = [e(2)?, e(3)?, e(4)?, e(5)?],
    }
    newplot();
    let mut s = styled(x, y, &spec, Kind::ErrorBar);
    s.kind = Kind::ErrorBar;
    s.err = err;
    apply_props("errorbar", &mut s, &props)?;
    push(s);
    Ok(handle_out(nargout).unwrap())
}

fn polar(args: &[PlotArg], nargout: usize) -> Result<Vec<Matrix>> {
    let (pos, props) = split_props("polar", args)?;
    let gs = groups("polar", &pos, 2)?;
    let mut pending = Vec::new();
    for (nums, sp) in gs {
        let (t, r) = match nums.len() {
            1 => (index_x(&nums[0]), nums[0].clone()),
            _ => (nums[0].clone(), nums[1].clone()),
        };
        for (tv, rv) in pair_xy("polar", &t, &r)? {
            let x = tv.iter().zip(&rv).map(|(t, r)| r * t.cos()).collect();
            let y = tv.iter().zip(&rv).map(|(t, r)| r * t.sin()).collect();
            pending.push((x, y, sp.clone()));
        }
    }
    newplot();
    with_fig(|f| {
        f.polar = true;
        f.axis_equal = true;
    });
    for (x, y, sp) in pending {
        let mut s = styled(x, y, &sp, Kind::Line);
        apply_props("polar", &mut s, &props)?;
        push(s);
    }
    Ok(handle_out(nargout).unwrap())
}

/// Expand vector `x`/`y` against an `r x c` grid (meshgrid semantics).
fn grid_xy(name: &str, x: &Matrix, y: &Matrix, r: usize, c: usize) -> Result<(Matrix, Matrix)> {
    let is_vec = |m: &Matrix| m.nrows() == 1 || m.ncols() == 1;
    if x.dim() == (r, c) && y.dim() == (r, c) {
        return Ok((x.clone(), y.clone()));
    }
    if is_vec(x) && is_vec(y) && x.len() == c && y.len() == r {
        let (xv, yv) = (vec_of(x), vec_of(y));
        return Ok((Matrix::from_shape_fn((r, c), |(_, j)| xv[j]), Matrix::from_shape_fn((r, c), |(i, _)| yv[i])));
    }
    Err(Error::new(format!("{name}: X and Y must match the size of the data")))
}

fn index_grid(r: usize, c: usize) -> (Matrix, Matrix) {
    (Matrix::from_shape_fn((r, c), |(_, j)| (j + 1) as f64), Matrix::from_shape_fn((r, c), |(i, _)| (i + 1) as f64))
}

fn quiver(args: &[PlotArg], nargout: usize) -> Result<Vec<Matrix>> {
    let (pos, props) = split_props("quiver", args)?;
    let nums: Vec<&Matrix> = pos.iter().filter_map(|a| arg_num(Some(a))).collect();
    let spec = pos.iter().find_map(|a| arg_str(Some(a)).and_then(parse_line_spec)).unwrap_or_default();
    let (x, y, u, v, scale) = match nums.as_slice() {
        [u, v] | [u, v, _] if nums.len() == 2 || nums[2].len() == 1 && u.len() > 1 => {
            let (x, y) = index_grid(u.nrows(), u.ncols());
            (x, y, (*u).clone(), (*v).clone(), nums.get(2).map(|s| s[[0, 0]]))
        }
        [x, y, u, v, rest @ ..] => {
            let (x, y) = if u.nrows() == 1 || u.ncols() == 1 {
                if x.len() != u.len() || y.len() != u.len() {
                    return Err(Error::new("quiver: X, Y, U and V must have the same size"));
                }
                ((*x).clone().into_shape_with_order(u.dim()).map_err(|e| Error::new(e.to_string()))?, (*y).clone().into_shape_with_order(u.dim()).map_err(|e| Error::new(e.to_string()))?)
            } else {
                grid_xy("quiver", x, y, u.nrows(), u.ncols())?
            };
            (x, y, (*u).clone(), (*v).clone(), rest.first().map(|s| s[[0, 0]]))
        }
        _ => return Err(Error::new("quiver: expected U, V or X, Y, U, V")),
    };
    if u.dim() != v.dim() {
        return Err(Error::new("quiver: U and V must have the same size"));
    }
    let scale = match prop(&props, "autoscalefactor") {
        Some(a) => Some(scalar_of("quiver", a)?),
        None => scale,
    };
    let auto_off = matches!(prop(&props, "autoscale"), Some(PlotArg::Str(s)) if s == "off");
    let s = scale.unwrap_or(1.0);
    let factor = if s == 0.0 || auto_off {
        1.0
    } else {
        let span = |m: &Matrix, n: usize| {
            let (lo, hi) = m.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
            if hi > lo { (hi - lo) / n.max(2).saturating_sub(1) as f64 } else { 1.0 }
        };
        let n = (u.len() as f64).sqrt().ceil() as usize;
        let (dx, dy) = (span(&x, if u.ncols() > 1 { u.ncols() } else { n }), span(&y, if u.nrows() > 1 { u.nrows() } else { n }));
        let len = u.iter().zip(v.iter()).map(|(a, b)| ((a / dx).powi(2) + (b / dy).powi(2)).sqrt()).fold(0.0, f64::max);
        if len > 0.0 { 0.9 * s / len } else { 1.0 }
    };
    newplot();
    let mut ser = styled(vec_of(&x), vec_of(&y), &spec, Kind::Quiver);
    ser.kind = Kind::Quiver;
    ser.style.line = LineStyle::Solid;
    ser.u = u.iter().map(|a| a * factor).collect();
    ser.v = v.iter().map(|a| a * factor).collect();
    ser.style.width = 1.0;
    apply_props("quiver", &mut ser, &props)?;
    push(ser);
    Ok(handle_out(nargout).unwrap())
}

fn scatter_fn(name: &str, args: &[PlotArg], nargout: usize) -> Result<Vec<Matrix>> {
    let (pos, props) = split_props(name, args)?;
    let dims = if name == "scatter3" { 3 } else { 2 };
    let mut nums = Vec::new();
    let mut i = 0;
    while let Some(PlotArg::Num(m)) = pos.get(i) {
        nums.push(m.clone());
        i += 1;
    }
    if nums.len() < dims {
        return Err(Error::new(format!("{name}: expected at least {dims} numeric arguments")));
    }
    let n = nums[0].len();
    if nums[..dims].iter().any(|m| m.len() != n) {
        return Err(Error::new(format!("{name}: vectors must be the same length")));
    }
    let mut s = Series { x: vec_of(&nums[0]), y: vec_of(&nums[1]), kind: Kind::Scatter, color: String::new(), ..Default::default() };
    if dims == 3 {
        s.z = vec_of(&nums[2]);
    }
    s.style.marker = Some('o');
    s.style.line = LineStyle::None;
    if let Some(sz) = nums.get(dims).filter(|m| !m.is_empty()) {
        let r: Vec<f64> = sz.iter().map(|a| a.max(0.0).sqrt() * 0.667).collect();
        s.sizes = if r.len() == 1 { vec![r[0]; n] } else if r.len() == n { r } else { return Err(Error::new(format!("{name}: size must be a scalar or match the data length"))) };
    }
    if let Some(c) = nums.get(dims + 1) {
        if c.len() == 3 && c.nrows() == 1 {
            s.color = color_arg(name, &PlotArg::Num(c.clone()))?;
        } else if c.len() == n {
            s.paints = c.iter().map(|&v| Paint::Value(v)).collect();
            let (lo, hi) = c.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
            s.crange = Some((lo, hi));
        } else if c.dim() == (n, 3) {
            s.paints = c.rows().into_iter().map(|r| Paint::Rgb(rgb_hex(r[0], r[1], r[2]))).collect();
        } else {
            return Err(Error::new(format!("{name}: color must be an RGB triple or match the data length")));
        }
    }
    for a in &pos[i..] {
        match a {
            PlotArg::Str(t) if t.eq_ignore_ascii_case("filled") => s.style.face = Some("auto".into()),
            PlotArg::Str(t) => {
                if let Some(c) = (nums.len() == dims + 1).then(|| color_name(t)).flatten() {
                    s.color = c;
                } else {
                    let sp = parse_line_spec(t).ok_or_else(|| Error::new(format!("{name}: invalid option '{t}'")))?;
                    if let Some(c) = sp.color {
                        s.color = c;
                    }
                    if let Some(m) = sp.marker {
                        s.style.marker = Some(m);
                    }
                }
            }
            _ => return Err(Error::new(format!("{name}: invalid argument"))),
        }
    }
    apply_props(name, &mut s, &props)?;
    newplot();
    if dims == 3 {
        with_fig(|f| f.view = f.view.or(Some((-37.5, 30.0))));
    }
    s.color = if s.color.is_empty() { next_color() } else { s.color };
    push(s);
    Ok(handle_out(nargout).unwrap())
}
fn bar_series(name: &str, x: &[f64], ys: &[Vec<f64>], width: f64, stacked: bool, color: Option<String>, props: &Props) -> Result<()> {
    let k = ys.len().max(1);
    let dx = x.windows(2).map(|w| (w[1] - w[0]).abs()).filter(|d| *d > 0.0).fold(f64::INFINITY, f64::min);
    let dx = if dx.is_finite() { dx } else { 1.0 };
    let gw = if stacked || k == 1 { width * dx } else { width.min(k as f64 / (k as f64 + 1.5)) * dx };
    let bw = if stacked { gw } else { gw / k as f64 };
    let mut pos_base = vec![0.0; x.len()];
    let mut neg_base = vec![0.0; x.len()];
    for (j, y) in ys.iter().enumerate() {
        let c = color.clone().unwrap_or_else(|| COLORS[(with_fig(|f| f.series.len())) % COLORS.len()].to_string());
        let mut s = Series { kind: Kind::Bar, color: c.clone(), width: bw, horizontal: name == "barh", ..Default::default() };
        s.fill = Some(Paint::Rgb(c));
        s.style.width = 0.8;
        if stacked {
            s.x = x.to_vec();
            s.base = y.iter().enumerate().map(|(i, &v)| if v >= 0.0 { pos_base[i] } else { neg_base[i] }).collect();
            s.y = y.iter().zip(&s.base).map(|(v, b)| v + b).collect();
            for (i, &v) in y.iter().enumerate() {
                if v >= 0.0 { pos_base[i] += v } else { neg_base[i] += v }
            }
        } else {
            let off = -gw / 2.0 + bw * (j as f64 + 0.5);
            s.x = x.iter().map(|v| v + if k > 1 { off } else { 0.0 }).collect();
            s.y = y.clone();
            s.base = vec![0.0; x.len()];
        }
        apply_props(name, &mut s, props)?;
        push(s);
    }
    Ok(())
}

fn bar_fn(name: &str, args: &[PlotArg], nargout: usize) -> Result<Vec<Matrix>> {
    let (pos, props) = split_props(name, args)?;
    let nums: Vec<&Matrix> = pos.iter().filter_map(|a| arg_num(Some(a))).collect();
    let mut stacked = false;
    let mut color = None;
    for a in &pos {
        if let PlotArg::Str(s) = a {
            match s.to_ascii_lowercase().as_str() {
                "stacked" => stacked = true,
                "grouped" | "hist" | "histc" => {}
                l => color = Some(color_name(l).ok_or_else(|| Error::new(format!("{name}: invalid option '{s}'")))?),
            }
        }
    }
    let as_cols = |y: &Matrix| -> Matrix { if y.nrows() == 1 { y.t().to_owned() } else { y.clone() } };
    let (x, y, width) = match nums.as_slice() {
        [y] => (vec_of(&index_x(y)), as_cols(y), 0.8),
        [y, w] if w.len() == 1 && y.len() > 1 => (vec_of(&index_x(y)), as_cols(y), w[[0, 0]]),
        [x, y] => (vec_of(x), as_cols(y), 0.8),
        [x, y, w] => (vec_of(x), as_cols(y), w[[0, 0]]),
        _ => return Err(Error::new(format!("{name}: invalid arguments"))),
    };
    let y = if y.nrows() != x.len() && y.ncols() == x.len() { y.t().to_owned() } else { y };
    if y.nrows() != x.len() {
        return Err(Error::new(format!("{name}: length of X and Y must be equal")));
    }
    let ys: Vec<Vec<f64>> = y.columns().into_iter().map(|c| c.to_vec()).collect();
    newplot();
    bar_series(name, &x, &ys, width, stacked, color, &props)?;
    Ok(handle_out(nargout).unwrap())
}

fn hist(args: &[PlotArg], nargout: usize) -> Result<Vec<Matrix>> {
    let (pos, props) = split_props("hist", args)?;
    let y = arg_num(pos.first()).ok_or_else(|| Error::new("hist: Y must be numeric"))?;
    let cols: Vec<Vec<f64>> = if y.nrows() == 1 || y.ncols() == 1 { vec![vec_of(y)] } else { columns_of(y) };
    let all: Vec<f64> = y.iter().copied().collect();
    let centers = match arg_num(pos.get(1)) {
        None => hist_centers(&all, 10),
        Some(m) if m.len() == 1 => {
            let n = m[[0, 0]];
            if n < 1.0 {
                return Err(Error::new("hist: number of bins NBINS must be positive"));
            }
            hist_centers(&all, n as usize)
        }
        Some(m) => {
            let mut c = vec_of(m);
            c.sort_by(|a, b| a.total_cmp(b));
            c
        }
    };
    let norm = match arg_num(pos.get(2)) {
        Some(m) => Some(m[[0, 0]]),
        None => None,
    };
    let counts: Vec<Vec<f64>> = cols
        .iter()
        .map(|c| {
            let mut n = hist_counts(c, &centers);
            if let Some(t) = norm {
                let s: f64 = n.iter().sum();
                if s > 0.0 {
                    n.iter_mut().for_each(|v| *v *= t / s);
                }
            }
            n
        })
        .collect();
    if nargout > 0 {
        let nb = centers.len();
        let vector = cols.len() == 1;
        let nn = if vector { crate::row(counts[0].clone()) } else { Matrix::from_shape_fn((nb, cols.len()), |(i, j)| counts[j][i]) };
        let xx = if vector { crate::row(centers) } else { Matrix::from_shape_vec((nb, 1), centers).unwrap() };
        return Ok(vec![nn, xx]);
    }
    let color = pos.iter().find_map(|a| arg_str(Some(a)).and_then(color_name));
    newplot();
    bar_series("hist", &centers, &counts, 1.0, false, color, &props)?;
    Ok(vec![])
}

fn histogram(args: &[PlotArg], nargout: usize) -> Result<Vec<Matrix>> {
    let (pos, props) = split_props("histogram", args)?;
    let data: Vec<f64> = arg_num(pos.first()).ok_or_else(|| Error::new("histogram: X must be numeric"))?.iter().copied().filter(|v| v.is_finite()).collect();
    let (lo, hi) = data.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
    let (lo, hi) = if data.is_empty() { (0.0, 1.0) } else if lo == hi { (lo - 0.5, hi + 0.5) } else { (lo, hi) };
    let bins_arg = arg_num(pos.get(1)).cloned().or_else(|| arg_num(prop(&props, "binedges")).cloned());
    let nbins = match prop(&props, "numbins") {
        Some(a) => Some(scalar_of("histogram", a)?.max(1.0) as usize),
        None => None,
    };
    let edges: Vec<f64> = match (bins_arg, nbins, prop(&props, "binwidth")) {
        (Some(m), _, _) if m.len() > 1 => vec_of(&m),
        (Some(m), _, _) => crate::linspace(lo, hi, m[[0, 0]].max(1.0) as usize + 1).iter().copied().collect(),
        (None, Some(n), _) => crate::linspace(lo, hi, n + 1).iter().copied().collect(),
        (None, None, Some(w)) => {
            let w = scalar_of("histogram", w)?;
            let start = (lo / w).floor() * w;
            let n = (((hi - start) / w).floor() as usize + 1).max(1);
            (0..=n).map(|k| start + w * k as f64).collect()
        }
        _ => {
            let n = ((data.len().max(1) as f64).log2() + 1.0).ceil() as usize;
            crate::linspace(lo, hi, n.max(1) + 1).iter().copied().collect()
        }
    };
    let nb = edges.len().saturating_sub(1);
    let mut counts = vec![0.0; nb];
    for &v in &data {
        if nb == 0 || v < edges[0] || v > edges[nb] {
            continue;
        }
        let k = edges.partition_point(|&e| e <= v).saturating_sub(1).min(nb - 1);
        counts[k] += 1.0;
    }
    let total = data.len().max(1) as f64;
    let widths: Vec<f64> = edges.windows(2).map(|w| w[1] - w[0]).collect();
    let norm = match prop(&props, "normalization") {
        Some(PlotArg::Str(s)) => s.to_ascii_lowercase(),
        _ => "count".into(),
    };
    let vals: Vec<f64> = match norm.as_str() {
        "count" => counts.clone(),
        "probability" => counts.iter().map(|c| c / total).collect(),
        "pdf" => counts.iter().zip(&widths).map(|(c, w)| c / total / w).collect(),
        "countdensity" => counts.iter().zip(&widths).map(|(c, w)| c / w).collect(),
        "cumcount" => counts.iter().scan(0.0, |a, c| { *a += c; Some(*a) }).collect(),
        "cdf" => counts.iter().scan(0.0, |a, c| { *a += c; Some(*a / total) }).collect(),
        _ => return Err(Error::new(format!("histogram: unknown normalization '{norm}'"))),
    };
    newplot();
    let color = COLORS[0].to_string();
    for k in 0..nb {
        let mut s = Series { kind: Kind::Bar, color: color.clone(), x: vec![(edges[k] + edges[k + 1]) / 2.0], y: vec![vals[k]], base: vec![0.0], width: widths[k], ..Default::default() };
        s.fill = Some(Paint::Rgb(color.clone()));
        s.style.alpha = 0.6;
        s.style.width = 0.8;
        apply_props("histogram", &mut s, &props)?;
        if k > 0 {
            s.label = None;
        }
        push(s);
    }
    Ok(if nargout > 0 { vec![crate::row(vals), crate::row(edges)] } else { vec![] })
}

fn pie(args: &[PlotArg], nargout: usize) -> Result<Vec<Matrix>> {
    let (pos, _props) = split_props("pie", args)?;
    let x: Vec<f64> = arg_num(pos.first()).ok_or_else(|| Error::new("pie: X must be numeric"))?.iter().map(|v| v.abs()).collect();
    let explode: Vec<f64> = match arg_num(pos.get(1)) {
        Some(m) if m.len() == x.len() => vec_of(m),
        Some(_) => return Err(Error::new("pie: EXPLODE must have the same length as X")),
        None => vec![0.0; x.len()],
    };
    let labels: Option<Vec<String>> = pos.iter().find_map(|a| match a {
        PlotArg::List(l) => Some(l.clone()),
        PlotArg::Str(s) => Some(vec![s.clone()]),
        _ => None,
    });
    if let Some(l) = &labels
        && l.len() != x.len()
    {
        return Err(Error::new("pie: number of labels must match the number of slices"));
    }
    let sum: f64 = x.iter().sum();
    if sum <= 0.0 {
        return Err(Error::new("pie: all data in X must be zero or positive and not all zero"));
    }
    let total = if sum < 1.0 { 1.0 } else { sum };
    newplot();
    with_fig(|f| {
        f.axis_equal = true;
        f.axis_off = true;
    });
    let map = current_colormap();
    let mut a0 = std::f64::consts::FRAC_PI_2;
    let n = x.len();
    for (i, &v) in x.iter().enumerate() {
        let frac = v / total;
        let a1 = a0 + frac * std::f64::consts::TAU;
        let mid = (a0 + a1) / 2.0;
        let (ox, oy) = if explode[i] != 0.0 { (0.1 * mid.cos(), 0.1 * mid.sin()) } else { (0.0, 0.0) };
        let steps = ((frac * 100.0).ceil() as usize).max(2);
        let (mut px, mut py) = (vec![ox], vec![oy]);
        for k in 0..=steps {
            let a = a0 + (a1 - a0) * k as f64 / steps as f64;
            px.push(ox + a.cos());
            py.push(oy + a.sin());
        }
        let c = map_color(&map, i as f64, 0.0, (n.max(2) - 1) as f64);
        let label = match &labels {
            Some(l) => l[i].clone(),
            None => format!("{}%", (frac * 100.0).round()),
        };
        push(Series { x: px, y: py, kind: Kind::Fill, color: "#000000".into(), fill: Some(Paint::Rgb(c)), label: Some(label.clone()), ..Default::default() });
        with_fig(|f| f.texts.push(Text { x: ox + 1.15 * mid.cos(), y: oy + 1.15 * mid.sin(), z: None, text: label }));
        a0 = a1;
    }
    Ok(handle_out(nargout).unwrap())
}

fn minmax(it: impl Iterator<Item = f64>) -> (f64, f64) {
    it.filter(|v| v.is_finite()).fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| (a.min(v), b.max(v)))
}

fn image(name: &str, args: &[PlotArg], nargout: usize) -> Result<Vec<Matrix>> {
    let (pos, _props) = split_props(name, args)?;
    let nums: Vec<&Matrix> = pos.iter().filter_map(|a| arg_num(Some(a))).collect();
    let (x, y, c, clims) = match nums.as_slice() {
        [c] => (None, None, *c, None),
        [c, l] if l.len() == 2 && c.len() > 2 => (None, None, *c, Some(*l)),
        [x, y, c] => (Some(*x), Some(*y), *c, None),
        [x, y, c, l] => (Some(*x), Some(*y), *c, Some(*l)),
        _ => return Err(Error::new(format!("{name}: invalid arguments"))),
    };
    let ends = |m: Option<&Matrix>, n: usize| -> (f64, f64) {
        match m {
            Some(m) if !m.is_empty() => (m[[0, 0]], *m.iter().last().unwrap()),
            _ => (1.0, n as f64),
        }
    };
    let (xr, yr) = (ends(x, c.ncols()), ends(y, c.nrows()));
    newplot();
    with_fig(|f| {
        f.ydir_reverse = true;
        if let Some(l) = clims {
            f.clim = Some((l[[0, 0]], *l.iter().last().unwrap()));
        }
    });
    let direct = name == "image";
    let crange = minmax(c.iter().copied());
    push(Series {
        kind: Kind::Image,
        image: Some(Box::new(Image { c: c.clone(), x: xr, y: yr, direct })),
        tight: true,
        crange: (!direct).then_some(crange),
        ..Default::default()
    });
    Ok(handle_out(nargout).unwrap())
}

fn surface(name: &str, args: &[PlotArg], nargout: usize) -> Result<Vec<Matrix>> {
    let (pos, props) = split_props(name, args)?;
    let nums: Vec<&Matrix> = pos.iter().filter_map(|a| arg_num(Some(a))).collect();
    let (x, y, z, c) = match nums.as_slice() {
        [z] => {
            let (x, y) = index_grid(z.nrows(), z.ncols());
            (x, y, (*z).clone(), (*z).clone())
        }
        [z, c] if c.dim() == z.dim() => {
            let (x, y) = index_grid(z.nrows(), z.ncols());
            (x, y, (*z).clone(), (*c).clone())
        }
        [x, y, z] => {
            let (x, y) = grid_xy(name, x, y, z.nrows(), z.ncols())?;
            (x, y, (*z).clone(), (*z).clone())
        }
        [x, y, z, c] => {
            let (x, y) = grid_xy(name, x, y, z.nrows(), z.ncols())?;
            if c.dim() != z.dim() {
                return Err(Error::new(format!("{name}: C must have the same size as Z")));
            }
            (x, y, (*z).clone(), (*c).clone())
        }
        _ => return Err(Error::new(format!("{name}: invalid arguments"))),
    };
    let flat = name == "pcolor";
    newplot();
    if !flat {
        with_fig(|f| f.view = f.view.or(Some((-37.5, 30.0))));
    }
    let crange = minmax(c.iter().copied());
    let z_used = if flat { Matrix::zeros(z.dim()) } else { z };
    let mut s = Series {
        kind: Kind::Surface,
        color: "#000000".into(),
        x: vec_of(&x),
        y: vec_of(&y),
        z: if flat { vec![] } else { vec_of(&z_used) },
        surface: Some(Box::new(Surface { x, y, z: z_used, c, mesh: name == "mesh", flat })),
        tight: true,
        crange: Some(crange),
        ..Default::default()
    };
    s.style.width = 0.5;
    apply_props(name, &mut s, &props)?;
    push(s);
    Ok(handle_out(nargout).unwrap())
}

fn contour(name: &str, args: &[PlotArg], nargout: usize) -> Result<Vec<Matrix>> {
    let (pos, props) = split_props(name, args)?;
    let nums: Vec<&Matrix> = pos.iter().filter_map(|a| arg_num(Some(a))).collect();
    let spec = pos.iter().find_map(|a| arg_str(Some(a)).and_then(parse_line_spec)).unwrap_or_default();
    let (x, y, z, lv) = match nums.as_slice() {
        [z] => (None, None, *z, None),
        [z, l] => (None, None, *z, Some(*l)),
        [x, y, z] => (Some(*x), Some(*y), *z, None),
        [x, y, z, l] => (Some(*x), Some(*y), *z, Some(*l)),
        _ => return Err(Error::new(format!("{name}: invalid arguments"))),
    };
    let (gx, gy) = match (x, y) {
        (Some(x), Some(y)) => grid_xy(name, x, y, z.nrows(), z.ncols())?,
        _ => index_grid(z.nrows(), z.ncols()),
    };
    let xv: Vec<f64> = gx.row(0).to_vec();
    let yv: Vec<f64> = gy.column(0).to_vec();
    let (zmin, zmax) = minmax(z.iter().copied());
    let lv = match prop(&props, "levellist") {
        Some(PlotArg::Num(m)) => Some(m.clone()),
        _ => lv.cloned(),
    };
    let levels: Vec<f64> = match lv {
        None => contour_levels(zmin, zmax, None),
        Some(m) if m.len() == 1 => contour_levels(zmin, zmax, Some(m[[0, 0]].max(1.0) as usize)),
        Some(m) if m.len() == 2 && m[[0, 0]] == m[[0, 1]] => vec![m[[0, 0]]],
        Some(m) => vec_of(&m),
    };
    let lines_at: Vec<(f64, Vec<Vec<(f64, f64)>>)> = levels.iter().map(|&l| (l, contour_lines(&xv, &yv, z, l))).collect();
    newplot();
    if name == "contourf" {
        let mut bounds = vec![f64::NEG_INFINITY];
        bounds.extend(levels.iter().copied());
        bounds.push(f64::INFINITY);
        let mut polys = Vec::new();
        for i in 0..z.nrows().saturating_sub(1) {
            for j in 0..z.ncols().saturating_sub(1) {
                let cell: Vec<(f64, f64, f64)> = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)].iter().map(|&p| (gx[p], gy[p], z[p])).collect();
                if cell.iter().any(|p| !p.2.is_finite()) {
                    continue;
                }
                for b in 0..bounds.len() - 1 {
                    let poly = clip_band(&cell, bounds[b], bounds[b + 1]);
                    if poly.len() >= 3 {
                        let v = if b == 0 { zmin } else { bounds[b] };
                        polys.push((poly, Paint::Value(v)));
                    }
                }
            }
        }
        push(Series { kind: Kind::Patches, polys, x: vec![xv[0], *xv.last().unwrap()], y: vec![yv[0], *yv.last().unwrap()], tight: true, crange: Some((zmin, zmax)), ..Default::default() });
    }
    let line_color = match prop(&props, "linecolor") {
        Some(PlotArg::Str(s)) if s == "none" => Some("none".to_string()),
        Some(a) => Some(color_arg(name, a)?),
        None if name == "contourf" => Some("#000000".to_string()),
        None => spec.color.clone(),
    };
    let mut cm = Vec::new();
    for (l, ls) in &lines_at {
        for line in ls {
            cm.push((*l, line.clone()));
            if line_color.as_deref() == Some("none") {
                continue;
            }
            let mut s = Series { x: line.iter().map(|p| p.0).collect(), y: line.iter().map(|p| p.1).collect(), kind: Kind::Line, tight: true, crange: Some((zmin, zmax)), ..Default::default() };
            match &line_color {
                Some(c) => s.color = c.clone(),
                None => s.cval = Some(*l),
            }
            s.style.line = spec.line.unwrap_or(LineStyle::Solid);
            s.style.width = if name == "contourf" { 0.8 } else { 1.2 };
            apply_props(name, &mut s, &props)?;
            if let Some(c) = &line_color {
                s.color = c.clone();
            }
            push(s);
        }
    }
    if nargout == 0 {
        return Ok(vec![]);
    }
    let total: usize = cm.iter().map(|(_, l)| l.len() + 1).sum();
    let mut c = Matrix::zeros((2, total));
    let mut k = 0;
    for (l, line) in cm {
        c[[0, k]] = l;
        c[[1, k]] = line.len() as f64;
        k += 1;
        for (px, py) in line {
            c[[0, k]] = px;
            c[[1, k]] = py;
            k += 1;
        }
    }
    let mut out = vec![c];
    out.extend(handle_out(1).unwrap());
    Ok(out)
}
fn on_off(name: &str, a: Option<&PlotArg>, cur: bool) -> Result<bool> {
    match a {
        None => Ok(!cur),
        Some(PlotArg::Str(s)) => match s.to_ascii_lowercase().as_str() {
            "on" | "all" | "show" => Ok(true),
            "off" | "hide" => Ok(false),
            "toggle" => Ok(!cur),
            _ => Err(Error::new(format!("{name}: expected \"on\" or \"off\", found '{s}'"))),
        },
        Some(_) => Err(Error::new(format!("{name}: expected \"on\" or \"off\""))),
    }
}

fn pair_out(p: (f64, f64)) -> Vec<Matrix> {
    vec![crate::row(vec![p.0, p.1])]
}

fn lim_call(name: &str, args: &[PlotArg]) -> Result<Option<Vec<Matrix>>> {
    let lim = with_fig(|f| f.limits());
    let cur = match name {
        "xlim" => lim.x,
        "ylim" => lim.y,
        _ => lim.z,
    };
    let set = |v: Option<(f64, f64)>| {
        with_fig(|f| match name {
            "xlim" => f.xlim = v,
            "ylim" => f.ylim = v,
            _ => f.zlim = v,
        })
    };
    match args.first() {
        None => return Ok(Some(pair_out(cur))),
        Some(PlotArg::Num(m)) if m.len() == 2 => {
            let (lo, hi) = (m[[0, 0]], *m.iter().last().unwrap());
            if !(lo < hi) && lo.is_finite() && hi.is_finite() {
                return Err(Error::new(format!("{name}: LIMITS must be increasing")));
            }
            set(Some((lo, hi)));
        }
        Some(PlotArg::Str(s)) if s == "auto" => set(None),
        Some(PlotArg::Str(s)) if s == "manual" => set(Some(cur)),
        Some(PlotArg::Str(s)) if s == "mode" => return Ok(Some(vec![])),
        _ => return Err(Error::new(format!("{name}: LIMITS must be a 2-element vector"))),
    }
    Ok(Some(vec![]))
}

fn axis_call(args: &[PlotArg], nargout: usize) -> Result<Option<Vec<Matrix>>> {
    if args.is_empty() {
        let l = with_fig(|f| (f.limits(), f.view.is_some()));
        let mut v = vec![l.0.x.0, l.0.x.1, l.0.y.0, l.0.y.1];
        if l.1 {
            v.extend([l.0.z.0, l.0.z.1]);
        }
        return Ok(Some(vec![crate::row(v)]));
    }
    for a in args {
        match a {
            PlotArg::Num(m) if m.len() == 4 || m.len() == 6 => {
                let v = vec_of(m);
                with_fig(|f| {
                    f.xlim = Some((v[0], v[1]));
                    f.ylim = Some((v[2], v[3]));
                    if v.len() == 6 {
                        f.zlim = Some((v[4], v[5]));
                    }
                });
            }
            PlotArg::Num(_) => return Err(Error::new("axis: LIMITS vector must have 4 or 6 elements")),
            PlotArg::Str(s) => {
                let s = s.to_ascii_lowercase();
                with_fig(|f| -> Result<()> {
                    match s.as_str() {
                        "equal" => f.axis_equal = true,
                        "image" => {
                            f.axis_equal = true;
                            f.axis_tight = true;
                        }
                        "tight" => f.axis_tight = true,
                        "square" => f.axis_square = true,
                        "normal" => {
                            f.axis_equal = false;
                            f.axis_square = false;
                        }
                        "off" => f.axis_off = true,
                        "on" => f.axis_off = false,
                        "auto" => {
                            f.xlim = None;
                            f.ylim = None;
                            f.zlim = None;
                            f.axis_tight = false;
                        }
                        "manual" => {
                            let l = f.limits();
                            f.xlim = Some(l.x);
                            f.ylim = Some(l.y);
                        }
                        "ij" => f.ydir_reverse = true,
                        "xy" => f.ydir_reverse = false,
                        "fill" | "vis3d" | "padded" => {}
                        _ => return Err(Error::new(format!("axis: unknown option '{s}'"))),
                    }
                    Ok(())
                })?;
            }
            PlotArg::List(_) => return Err(Error::new("axis: invalid argument")),
        }
    }
    let _ = nargout;
    Ok(Some(vec![]))
}

fn ticks_call(name: &str, args: &[PlotArg]) -> Result<Option<Vec<Matrix>>> {
    let axis = name.chars().next().unwrap();
    if name.ends_with("labels") {
        let labels = match args.first() {
            None => return Ok(Some(vec![])),
            Some(PlotArg::Str(s)) if s == "auto" => None,
            Some(PlotArg::Str(s)) => Some(s.split('|').map(str::to_string).collect()),
            Some(PlotArg::List(l)) => Some(l.clone()),
            Some(PlotArg::Num(m)) => Some(m.iter().map(|&v| crate::format::fmt_g(v, 5, false)).collect()),
        };
        with_fig(|f| if axis == 'x' { f.xticklabels = labels } else { f.yticklabels = labels });
        return Ok(Some(vec![]));
    }
    match args.first() {
        None => {
            let t = with_fig(|f| f.ticks(axis));
            Ok(Some(vec![crate::row(t)]))
        }
        Some(a) => {
            let v = match a {
                PlotArg::Num(m) => {
                    let mut v = vec_of(m);
                    v.sort_by(|a, b| a.total_cmp(b));
                    Some(v)
                }
                PlotArg::Str(s) if s == "auto" => None,
                PlotArg::Str(s) if s == "manual" || s == "mode" => return Ok(Some(vec![])),
                _ => return Err(Error::new(format!("{name}: TICKS must be a numeric vector"))),
            };
            with_fig(|f| match axis {
                'x' => f.xticks = v,
                'y' => f.yticks = v,
                _ => f.zticks = v,
            });
            Ok(Some(vec![]))
        }
    }
}

fn legend_call(args: &[PlotArg]) -> Result<()> {
    let mut labels = Vec::new();
    let mut show = true;
    let mut i = 0;
    while i < args.len() {
        match &args[i] {
            PlotArg::Str(s) => match s.to_ascii_lowercase().as_str() {
                "off" | "hide" | "delete" => show = false,
                "show" | "on" => show = true,
                "toggle" => show = !with_fig(|f| f.legend_on),
                "boxoff" => with_fig(|f| f.legend_box = false),
                "boxon" => with_fig(|f| f.legend_box = true),
                "location" => {
                    let loc = arg_str(args.get(i + 1)).ok_or_else(|| Error::new("legend: location requires a value"))?;
                    let loc = loc.to_ascii_lowercase().replace("outside", "");
                    with_fig(|f| f.legend_location = if loc == "best" || loc.is_empty() { "northeast".into() } else { loc });
                    i += 1;
                }
                "orientation" | "textcolor" | "fontsize" | "interpreter" | "autoupdate" | "numcolumns" | "title" | "color" | "edgecolor" => i += 1,
                _ => labels.push(s.clone()),
            },
            PlotArg::List(l) => labels.extend(l.iter().cloned()),
            PlotArg::Num(_) => {}
        }
        i += 1;
    }
    with_fig(|f| {
        if !labels.is_empty() {
            f.legend = labels;
        }
        f.legend_on = show;
    });
    Ok(())
}

fn print_call(name: &str, args: &[PlotArg]) -> Result<()> {
    let mut file = None;
    let mut fmt = None;
    for (k, a) in args.iter().enumerate() {
        match a {
            PlotArg::Str(s) if name == "print" && s.starts_with("-d") => fmt = Some(s[2..].to_ascii_lowercase()),
            PlotArg::Str(s) if s.starts_with('-') => {}
            PlotArg::Str(s) if name == "saveas" && file.is_some() && k >= 1 => fmt = Some(s.to_ascii_lowercase()),
            PlotArg::Str(s) => file = file.or(Some(s.clone())),
            _ => {}
        }
    }
    let unsupported = || Error::new(format!("{name}: only SVG output is supported (use a .svg file name)"));
    if let Some(f) = &fmt
        && f != "svg"
    {
        return Err(unsupported());
    }
    let mut file = file.ok_or_else(|| Error::new(format!("{name}: a file name is required")))?;
    let ext = std::path::Path::new(&file).extension().map(|e| e.to_string_lossy().to_ascii_lowercase());
    match ext.as_deref() {
        Some("svg") => {}
        None => file.push_str(".svg"),
        Some(_) => return Err(unsupported()),
    }
    save_svg(&file)
}

fn axes_call(name: &str, args: &[PlotArg], nargout: usize) -> Result<Option<Vec<Matrix>>> {
    let none = Ok(Some(vec![]));
    match name {
        "colorbar" => {
            let on = !matches!(args.first(), Some(PlotArg::Str(s)) if s == "off" || s == "delete" || s == "hide");
            with_fig(|f| f.colorbar = on);
            Ok(handle_out(nargout))
        }
        "colormap" => {
            match args.first() {
                None => return Ok(Some(vec![cmap_matrix(&current_colormap())])),
                Some(PlotArg::Str(s)) => {
                    let n = match args.get(1) {
                        Some(a) => scalar_of(name, a)? as usize,
                        None => 64,
                    };
                    let s = if s == "default" { "viridis" } else { s.as_str() };
                    set_colormap(colormap_by_name(s, n).ok_or_else(|| Error::new(format!("colormap: unknown colormap '{s}'")))?);
                }
                Some(PlotArg::Num(m)) if m.ncols() == 3 && m.nrows() > 0 => {
                    if m.iter().any(|v| !(0.0..=1.0).contains(v)) {
                        return Err(Error::new("colormap: MAP values must be in the range [0, 1]"));
                    }
                    set_colormap(m.rows().into_iter().map(|r| [r[0], r[1], r[2]]).collect());
                }
                _ => return Err(Error::new("colormap: MAP must be a colormap name or an N x 3 matrix")),
            }
            Ok(Some(if nargout > 0 { vec![cmap_matrix(&current_colormap())] } else { vec![] }))
        }
        "caxis" | "clim" => {
            match args.first() {
                None => return Ok(Some(pair_out(with_fig(|f| f.color_limits())))),
                Some(PlotArg::Num(m)) if m.len() == 2 => with_fig(|f| f.clim = Some((m[[0, 0]], *m.iter().last().unwrap()))),
                Some(PlotArg::Str(s)) if s == "auto" => with_fig(|f| f.clim = None),
                Some(PlotArg::Str(s)) if s == "manual" => with_fig(|f| f.clim = Some(f.color_limits())),
                _ => return Err(Error::new(format!("{name}: LIMITS must be a 2-element vector"))),
            }
            none
        }
        "shading" => {
            let s = arg_str(args.last()).ok_or_else(|| Error::new("shading: expected 'flat', 'interp' or 'faceted'"))?;
            let sh = match s.to_ascii_lowercase().as_str() {
                "flat" => Shading::Flat,
                "interp" => Shading::Interp,
                "faceted" => Shading::Faceted,
                _ => return Err(Error::new(format!("shading: unknown mode '{s}'"))),
            };
            with_fig(|f| f.shading = sh);
            none
        }
        "view" => {
            let v = match args {
                [] => {
                    let (az, el) = with_fig(|f| f.view).unwrap_or((0.0, 90.0));
                    return Ok(Some(pair_out((az, el))));
                }
                [PlotArg::Num(m)] if m.len() == 1 && m[[0, 0]] == 2.0 => None,
                [PlotArg::Num(m)] if m.len() == 1 && m[[0, 0]] == 3.0 => Some((-37.5, 30.0)),
                [PlotArg::Num(m)] if m.len() == 2 => Some((m[[0, 0]], m[[0, 1]])),
                [a, b] => Some((scalar_of(name, a)?, scalar_of(name, b)?)),
                _ => return Err(Error::new("view: expected [AZ EL], AZ, EL, 2 or 3")),
            };
            let v = v.filter(|&(az, el)| !(az == 0.0 && el == 90.0));
            with_fig(|f| f.view = v);
            none
        }
        "axis" => axis_call(args, nargout),
        "xticks" | "yticks" | "zticks" | "xticklabels" | "yticklabels" => ticks_call(name, args),
        "xlim" | "ylim" | "zlim" => lim_call(name, args),
        "title" | "xlabel" | "ylabel" | "zlabel" | "sgtitle" => {
            let t = text_of(name, args.first().ok_or_else(|| Error::new(format!("{name}: TEXT is required")))?)?;
            match name {
                "title" => title(&t),
                "xlabel" => xlabel(&t),
                "ylabel" => ylabel(&t),
                "zlabel" => zlabel(&t),
                _ => SGTITLE.with(|s| *s.borrow_mut() = Some(t)),
            }
            Ok(handle_out(nargout))
        }
        "text" => {
            let (pos, _props) = split_props(name, args)?;
            let nums: Vec<&Matrix> = pos.iter().take_while(|a| matches!(a, PlotArg::Num(_))).filter_map(|a| arg_num(Some(a))).collect();
            let strs: Vec<String> = match pos.get(nums.len()) {
                Some(PlotArg::Str(s)) => vec![s.clone()],
                Some(PlotArg::List(l)) => l.clone(),
                Some(PlotArg::Num(_)) | None => return Err(Error::new("text: expected X, Y and a string")),
            };
            if nums.len() < 2 || nums.len() > 3 {
                return Err(Error::new("text: expected X, Y and a string"));
            }
            let (xs, ys) = (vec_of(nums[0]), vec_of(nums[1]));
            let zs = nums.get(2).map(|m| vec_of(m));
            if xs.len() != ys.len() {
                return Err(Error::new("text: X and Y must have the same length"));
            }
            lowplot();
            for i in 0..xs.len() {
                let text = if strs.len() == xs.len() { strs[i].clone() } else { strs.join("\n") };
                with_fig(|f| f.texts.push(Text { x: xs[i], y: ys[i], z: zs.as_ref().and_then(|z| z.get(i).copied()), text }));
            }
            Ok(handle_out(nargout))
        }
        "legend" => {
            legend_call(args)?;
            Ok(handle_out(nargout))
        }
        "box" => {
            let cur = with_fig(|f| f.box_on);
            let on = on_off(name, args.first(), cur)?;
            with_fig(|f| f.box_on = on);
            none
        }
        "grid" => {
            match arg_str(args.first()).map(|s| s.to_ascii_lowercase()) {
                Some(m) if m == "minor" => with_fig(|f| {
                    f.grid_minor = !f.grid_minor;
                    if f.grid_minor {
                        f.grid = true;
                    }
                }),
                _ => {
                    let on = on_off(name, args.first(), with_fig(|f| f.grid))?;
                    grid(on);
                }
            }
            none
        }
        "hold" => {
            let on = on_off(name, args.first(), with_fig(|f| f.hold))?;
            hold(on);
            none
        }
        "ishold" => Ok(Some(vec![crate::scalar(if with_fig(|f| f.hold) { 1.0 } else { 0.0 })])),
        "figure" => {
            if let Some(a) = args.first().filter(|a| matches!(a, PlotArg::Num(_))) {
                let n = scalar_of(name, a)?;
                if n < 1.0 || n.fract() != 0.0 {
                    return Err(Error::new("figure: N must be a positive integer"));
                }
                if n as usize != figure_number() {
                    reset();
                    set_figure_number(n as usize);
                }
            } else {
                reset();
            }
            Ok(Some(if nargout > 0 { vec![crate::scalar(figure_number() as f64)] } else { vec![] }))
        }
        "clf" | "close" => {
            reset();
            none
        }
        "cla" => {
            with_fig(|f| {
                let hold = f.hold;
                *f = Figure { hold, ..Figure::default() }
            });
            none
        }
        "gcf" => Ok(Some(vec![crate::scalar(figure_number() as f64)])),
        "gca" => Ok(Some(vec![crate::scalar(GRID.with(|g| g.borrow().active) as f64 + 1.0 + figure_number() as f64 * 1000.0)])),
        "subplot" => {
            let nums: Vec<&Matrix> = args.iter().filter_map(|a| arg_num(Some(a))).collect();
            let (r, c, k) = match nums.as_slice() {
                [v] if v.len() == 1 => {
                    let v = v[[0, 0]] as usize;
                    (v / 100, v / 10 % 10, v % 10)
                }
                [r, c, k, ..] if !k.is_empty() => (r[[0, 0]] as usize, c[[0, 0]] as usize, k[[0, 0]] as usize),
                _ => return Err(Error::new("subplot: expected ROWS, COLS and INDEX")),
            };
            subplot(r, c, k)?;
            Ok(handle_out(nargout))
        }
        "newplot" => {
            newplot();
            none
        }
        "drawnow" | "refresh" => none,
        "print" | "saveas" => {
            print_call(name, args)?;
            none
        }
        _ => Ok(None),
    }
}
// ---------------------------------------------------------------------------
// Limits and rendering
// ---------------------------------------------------------------------------

/// Resolved axis limits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Limits {
    /// X range.
    pub x: (f64, f64),
    /// Y range.
    pub y: (f64, f64),
    /// Z range.
    pub z: (f64, f64),
}

fn n1(v: f64) -> String {
    let s = format!("{v:.1}");
    s.strip_suffix(".0").map(str::to_string).unwrap_or(s)
}

fn ticks_for(lim: (f64, f64), scale: Scale) -> Vec<f64> {
    match scale {
        Scale::Log => log_ticks(lim.0, lim.1),
        Scale::Linear => linear_ticks(lim.0, lim.1),
    }
}

fn tick_label(v: f64, scale: Scale) -> String {
    if scale == Scale::Log && v > 0.0 {
        let e = v.log10();
        if (e - e.round()).abs() < 1e-9 {
            return format!("10<tspan dy=\"-6\" font-size=\"9\">{}</tspan>", e.round() as i64);
        }
    }
    esc(&crate::format::fmt_g(v, 4, false))
}

fn text_el(o: &mut String, x: f64, y: f64, attrs: &str, s: &str) {
    let lines: Vec<&str> = s.split('\n').collect();
    if lines.len() == 1 {
        let _ = writeln!(o, "<text x=\"{}\" y=\"{}\"{attrs}>{}</text>", n1(x), n1(y), esc(s));
    } else {
        let _ = write!(o, "<text x=\"{}\" y=\"{}\"{attrs}>", n1(x), n1(y));
        for (k, l) in lines.iter().enumerate() {
            let _ = write!(o, "<tspan x=\"{}\" dy=\"{}\">{}</tspan>", n1(x), if k == 0 { 0 } else { 15 }, esc(l));
        }
        o.push_str("</text>\n");
    }
}

fn polylines(o: &mut String, pts: &[Option<(f64, f64)>], attrs: &str) {
    let mut seg: Vec<(f64, f64)> = Vec::new();
    for p in pts.iter().chain(std::iter::once(&None)) {
        match p {
            Some(p) => seg.push(*p),
            None => {
                if seg.len() >= 2 {
                    let d: Vec<String> = seg.iter().map(|(x, y)| format!("{},{}", n1(*x), n1(*y))).collect();
                    let _ = writeln!(o, "<polyline points=\"{}\"{attrs}/>", d.join(" "));
                }
                seg.clear();
            }
        }
    }
}

fn stroke_attrs(color: &str, st: &Style) -> String {
    let dash = st.line.dash().map(|d| format!(" stroke-dasharray=\"{d}\"")).unwrap_or_default();
    format!(" fill=\"none\" stroke=\"{color}\" stroke-width=\"{}\"{dash} stroke-linejoin=\"round\"", n1(st.width))
}

fn marker(o: &mut String, m: char, x: f64, y: f64, r: f64, stroke: &str, fill: &str) {
    let (xs, ys, rs) = (n1(x), n1(y), n1(r));
    let poly = |o: &mut String, pts: Vec<(f64, f64)>| {
        let p: Vec<String> = pts.iter().map(|(a, b)| format!("{},{}", n1(*a), n1(*b))).collect();
        let _ = writeln!(o, "<polygon points=\"{}\" fill=\"{fill}\" stroke=\"{stroke}\"/>", p.join(" "));
    };
    let star = |n: usize, inner: f64| -> Vec<(f64, f64)> {
        (0..2 * n)
            .map(|k| {
                let a = -std::f64::consts::FRAC_PI_2 + k as f64 * std::f64::consts::PI / n as f64;
                let rr = if k % 2 == 0 { r * 1.2 } else { r * 1.2 * inner };
                (x + rr * a.cos(), y + rr * a.sin())
            })
            .collect()
    };
    match m {
        'o' => {
            let _ = writeln!(o, "<circle cx=\"{xs}\" cy=\"{ys}\" r=\"{rs}\" fill=\"{fill}\" stroke=\"{stroke}\"/>");
        }
        '.' => {
            let _ = writeln!(o, "<circle cx=\"{xs}\" cy=\"{ys}\" r=\"{}\" fill=\"{stroke}\" stroke=\"none\"/>", n1((r / 2.5).max(1.5)));
        }
        's' => {
            let _ = writeln!(o, "<rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\" fill=\"{fill}\" stroke=\"{stroke}\"/>", n1(x - r), n1(y - r), n1(2.0 * r), n1(2.0 * r));
        }
        'd' => poly(o, vec![(x, y - r * 1.3), (x + r, y), (x, y + r * 1.3), (x - r, y)]),
        '^' => poly(o, vec![(x, y - r), (x + r, y + r * 0.8), (x - r, y + r * 0.8)]),
        'v' => poly(o, vec![(x, y + r), (x + r, y - r * 0.8), (x - r, y - r * 0.8)]),
        '<' => poly(o, vec![(x - r, y), (x + r * 0.8, y - r), (x + r * 0.8, y + r)]),
        '>' => poly(o, vec![(x + r, y), (x - r * 0.8, y - r), (x - r * 0.8, y + r)]),
        'p' => poly(o, star(5, 0.4)),
        'h' => poly(o, star(6, 0.55)),
        _ => {
            let mut d = String::new();
            if m == '+' || m == '*' {
                let _ = write!(d, "M{},{}H{}M{},{}V{}", n1(x - r), ys, n1(x + r), xs, n1(y - r), n1(y + r));
            }
            if m == 'x' || m == '*' {
                let k = if m == '*' { r * 0.7 } else { r };
                let _ = write!(d, "M{},{}L{},{}M{},{}L{},{}", n1(x - k), n1(y - k), n1(x + k), n1(y + k), n1(x - k), n1(y + k), n1(x + k), n1(y - k));
            }
            let _ = writeln!(o, "<path d=\"{d}\" fill=\"none\" stroke=\"{stroke}\"/>");
        }
    }
}

fn face_fill(st: &Style, color: &str) -> String {
    match st.face.as_deref() {
        Some("auto") => color.to_string(),
        Some(c) => c.to_string(),
        None => "none".into(),
    }
}

/// Mapping from data to pixel coordinates for 2-D axes.
struct Ax {
    l: f64,
    t: f64,
    w: f64,
    h: f64,
    x: (f64, f64),
    y: (f64, f64),
    xs: Scale,
    ys: Scale,
    rev: bool,
}

impl Ax {
    fn frac(v: f64, lim: (f64, f64), s: Scale) -> f64 {
        let (a, b, v) = match s {
            Scale::Log => (lim.0.log10(), lim.1.log10(), if v > 0.0 { v.log10() } else { f64::NAN }),
            Scale::Linear => (lim.0, lim.1, v),
        };
        if b > a { (v - a) / (b - a) } else { 0.5 }
    }
    fn tx(&self, v: f64) -> f64 {
        self.l + Self::frac(v, self.x, self.xs) * self.w
    }
    fn ty(&self, v: f64) -> f64 {
        let f = Self::frac(v, self.y, self.ys);
        if self.rev { self.t + f * self.h } else { self.t + self.h - f * self.h }
    }
    fn pt(&self, x: f64, y: f64) -> Option<(f64, f64)> {
        let p = (self.tx(x), self.ty(y));
        (p.0.is_finite() && p.1.is_finite()).then_some(p)
    }
}

struct Ctx {
    cmap: Vec<[f64; 3]>,
    clim: (f64, f64),
}

impl Ctx {
    fn paint(&self, p: &Paint) -> String {
        match p {
            Paint::Rgb(c) => c.clone(),
            Paint::Value(v) => map_color(&self.cmap, *v, self.clim.0, self.clim.1),
            Paint::None => "none".into(),
        }
    }
    fn series_color(&self, s: &Series) -> String {
        match s.cval {
            Some(v) => map_color(&self.cmap, v, self.clim.0, self.clim.1),
            None => s.color.clone(),
        }
    }
}

fn draw_colorbar(o: &mut String, ctx: &Ctx, x: f64, t: f64, ph: f64) {
    let n = ctx.cmap.len().max(1);
    let step = ph / n as f64;
    o.push_str("<g shape-rendering=\"crispEdges\">\n");
    for (k, c) in ctx.cmap.iter().enumerate() {
        let _ = writeln!(o, "<rect x=\"{}\" y=\"{}\" width=\"15\" height=\"{}\" fill=\"{}\"/>", n1(x), n1(t + ph - (k + 1) as f64 * step), n1(step + 0.5), rgb_hex(c[0], c[1], c[2]));
    }
    o.push_str("</g>\n");
    let _ = writeln!(o, "<rect x=\"{}\" y=\"{}\" width=\"15\" height=\"{}\" fill=\"none\" stroke=\"#000000\" stroke-width=\"0.8\"/>", n1(x), n1(t), n1(ph));
    let (lo, hi) = ctx.clim;
    for v in linear_ticks(lo, hi) {
        let y = t + ph - (v - lo) / (hi - lo) * ph;
        let _ = writeln!(o, "<text x=\"{}\" y=\"{}\" font-size=\"11\">{}</text>", n1(x + 20.0), n1(y + 4.0), esc(&crate::format::fmt_g(v, 4, false)));
    }
}

impl Figure {
    fn bounds(&self) -> [(f64, f64); 3] {
        let mut b = [(f64::INFINITY, f64::NEG_INFINITY); 3];
        let logs = [self.xscale == Scale::Log, self.yscale == Scale::Log, false];
        let mut add = |k: usize, v: f64| {
            if v.is_finite() && !(logs[k] && v <= 0.0) {
                b[k].0 = b[k].0.min(v);
                b[k].1 = b[k].1.max(v);
            }
        };
        for s in &self.series {
            match s.kind {
                Kind::Bar => {
                    let (pk, vk) = if s.horizontal { (1, 0) } else { (0, 1) };
                    for i in 0..s.x.len().min(s.y.len()) {
                        add(pk, s.x[i] - s.width / 2.0);
                        add(pk, s.x[i] + s.width / 2.0);
                        add(vk, s.y[i]);
                        add(vk, s.base.get(i).copied().unwrap_or(0.0));
                    }
                }
                Kind::Image => {
                    if let Some(im) = &s.image {
                        let (nr, nc) = im.c.dim();
                        let dx = if nc > 1 { (im.x.1 - im.x.0) / (nc - 1) as f64 } else { 1.0 };
                        let dy = if nr > 1 { (im.y.1 - im.y.0) / (nr - 1) as f64 } else { 1.0 };
                        add(0, im.x.0 - dx / 2.0);
                        add(0, im.x.1 + dx / 2.0);
                        add(1, im.y.0 - dy / 2.0);
                        add(1, im.y.1 + dy / 2.0);
                    }
                }
                Kind::Surface => {
                    if let Some(sf) = &s.surface {
                        sf.x.iter().for_each(|&v| add(0, v));
                        sf.y.iter().for_each(|&v| add(1, v));
                        if !sf.flat {
                            sf.z.iter().for_each(|&v| add(2, v));
                        }
                    }
                }
                Kind::Patches => {
                    for (p, _) in &s.polys {
                        for &(x, y) in p {
                            add(0, x);
                            add(1, y);
                        }
                    }
                }
                _ => {
                    for i in 0..s.x.len().min(s.y.len()) {
                        let (x, y) = (s.x[i], s.y[i]);
                        add(0, x);
                        add(1, y);
                        if let Some(&z) = s.z.get(i) {
                            add(2, z);
                        }
                        match s.kind {
                            Kind::Quiver => {
                                add(0, x + s.u.get(i).copied().unwrap_or(0.0));
                                add(1, y + s.v.get(i).copied().unwrap_or(0.0));
                            }
                            Kind::ErrorBar => {
                                let e = |k: usize| s.err[k].get(i).copied().unwrap_or(0.0);
                                add(1, y - e(0));
                                add(1, y + e(1));
                                add(0, x - e(2));
                                add(0, x + e(3));
                            }
                            Kind::Stem => add(1, s.base.first().copied().unwrap_or(0.0)),
                            _ => {}
                        }
                    }
                }
            }
        }
        b
    }

    /// The axis limits used for rendering (manual limits, or automatic
    /// limits expanded to nice tick values unless `axis tight`).
    pub fn limits(&self) -> Limits {
        let b = self.bounds();
        let tight = self.axis_tight || (!self.series.is_empty() && self.series.iter().all(|s| s.tight));
        let auto = |k: usize, scale: Scale, manual: Option<(f64, f64)>| -> (f64, f64) {
            let (mut lo, mut hi) = b[k];
            let log = scale == Scale::Log;
            if lo > hi {
                (lo, hi) = if log { (1.0, 10.0) } else { (0.0, 1.0) };
            } else if lo == hi {
                if log {
                    lo /= 10.0;
                    hi *= 10.0;
                } else {
                    let d = if lo == 0.0 { 1.0 } else { lo.abs() * 0.1 };
                    lo -= d;
                    hi += d;
                }
            } else if !tight {
                if log {
                    lo = 10f64.powf(lo.log10().floor());
                    hi = 10f64.powf(hi.log10().ceil());
                } else {
                    (lo, hi) = nice_limits(lo, hi);
                }
            }
            match manual {
                Some((a, c)) => (if a.is_finite() { a } else { lo }, if c.is_finite() { c } else { hi }),
                None => (lo, hi),
            }
        };
        if self.polar && self.xlim.is_none() && self.ylim.is_none() {
            let r = self.series.iter().flat_map(|s| s.x.iter().chain(&s.y)).filter(|v| v.is_finite()).fold(0.0f64, |a, v| a.max(v.abs()));
            let r = if r > 0.0 { r } else { 1.0 };
            let step = nice_step(r);
            let r = (r / step - 1e-9).ceil() * step;
            return Limits { x: (-r, r), y: (-r, r), z: (-1.0, 1.0) };
        }
        Limits {
            x: auto(0, self.xscale, self.xlim),
            y: auto(1, self.yscale, self.ylim),
            z: auto(2, Scale::Linear, self.zlim),
        }
    }

    /// Colour limits: manual `caxis` values or the range of the colour data.
    pub fn color_limits(&self) -> (f64, f64) {
        if let Some(c) = self.clim {
            return c;
        }
        let (lo, hi) = self.series.iter().filter_map(|s| s.crange).fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), (l, h)| (a.min(l), b.max(h)));
        if lo > hi {
            (0.0, 1.0)
        } else if lo == hi {
            (lo - 0.5, hi + 0.5)
        } else {
            (lo, hi)
        }
    }

    fn ticks(&self, axis: char) -> Vec<f64> {
        let l = self.limits();
        let (manual, lim, scale) = match axis {
            'x' => (&self.xticks, l.x, self.xscale),
            'y' => (&self.yticks, l.y, self.yscale),
            _ => (&self.zticks, l.z, Scale::Linear),
        };
        manual.clone().unwrap_or_else(|| ticks_for(lim, scale))
    }

    /// Render these axes as a standalone 640x480 SVG document.
    pub fn to_svg(&self) -> String {
        format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"640\" height=\"480\" viewBox=\"0 0 640 480\" font-family=\"sans-serif\" font-size=\"12\">\n<rect width=\"100%\" height=\"100%\" fill=\"white\"/>\n{}</svg>\n",
            self.render(640.0, 480.0, 0)
        )
    }

    fn legend_items(&self) -> Vec<(String, &Series)> {
        let eligible: Vec<&Series> = self
            .series
            .iter()
            .filter(|s| !matches!(s.kind, Kind::Surface | Kind::Patches | Kind::Image) && !(s.kind == Kind::Line && s.tight))
            .collect();
        if !self.legend.is_empty() {
            return self.legend.iter().cloned().zip(eligible).collect();
        }
        eligible.iter().enumerate().map(|(k, s)| (s.label.clone().unwrap_or_else(|| format!("data{}", k + 1)), *s)).collect()
    }

    fn render(&self, w: f64, h: f64, id: usize) -> String {
        let mut o = String::new();
        let ctx = Ctx { cmap: current_colormap(), clim: self.color_limits() };
        if self.view.is_some() {
            self.render3d(&mut o, &ctx, w, h);
        } else {
            self.render2d(&mut o, &ctx, w, h, id);
        }
        o
    }

    fn draw_legend(&self, o: &mut String, ctx: &Ctx, l: f64, t: f64, pw: f64, ph: f64) {
        if !self.legend_on {
            return;
        }
        let items = self.legend_items();
        if items.is_empty() {
            return;
        }
        let lw = items.iter().map(|(s, _)| s.chars().count()).max().unwrap_or(0) as f64 * 7.0 + 50.0;
        let lh = items.len() as f64 * 18.0 + 8.0;
        let loc = self.legend_location.as_str();
        let x = if loc.ends_with("west") { l + 10.0 } else if loc == "north" || loc == "south" { l + (pw - lw) / 2.0 } else { l + pw - lw - 10.0 };
        let y = if loc.starts_with("south") { t + ph - lh - 10.0 } else if loc == "east" || loc == "west" { t + (ph - lh) / 2.0 } else { t + 10.0 };
        let stroke = if self.legend_box { "#000000" } else { "none" };
        let _ = writeln!(o, "<rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\" fill=\"white\" fill-opacity=\"0.9\" stroke=\"{stroke}\" stroke-width=\"0.8\"/>", n1(x), n1(y), n1(lw), n1(lh));
        for (k, (label, s)) in items.iter().enumerate() {
            let cy = y + 13.0 + k as f64 * 18.0;
            let color = ctx.series_color(s);
            match s.kind {
                Kind::Bar | Kind::Fill => {
                    let fill = s.fill.as_ref().map(|p| ctx.paint(p)).unwrap_or_else(|| color.clone());
                    let _ = writeln!(o, "<rect x=\"{}\" y=\"{}\" width=\"20\" height=\"10\" fill=\"{fill}\" stroke=\"{}\"/>", n1(x + 8.0), n1(cy - 5.0), s.style.edge.as_deref().unwrap_or("none"));
                }
                _ => {
                    if s.style.line != LineStyle::None && s.kind != Kind::Scatter {
                        let _ = writeln!(o, "<line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\"{}/>", n1(x + 6.0), n1(cy), n1(x + 30.0), n1(cy), stroke_attrs(&color, &s.style));
                    }
                    if let Some(m) = s.style.marker {
                        let r = s.sizes.first().copied().unwrap_or(s.style.marker_size / 2.0).min(6.0);
                        marker(o, m, x + 18.0, cy, r, &color, &face_fill(&s.style, &color));
                    }
                }
            }
            text_el(o, x + 38.0, cy + 4.0, "", label);
        }
    }
}
impl Figure {
    fn render2d(&self, o: &mut String, ctx: &Ctx, w: f64, h: f64, id: usize) {
        let cb = if self.colorbar { 70.0 } else { 0.0 };
        let (ml, mr, mt, mb) = (70.0, 20.0 + cb, 40.0, 50.0);
        let (mut l, mut t, mut pw, mut ph) = (ml, mt, w - ml - mr, h - mt - mb);
        if self.axis_square || self.polar {
            let s = pw.min(ph);
            l += (pw - s) / 2.0;
            t += (ph - s) / 2.0;
            pw = s;
            ph = s;
        }
        let lim = self.limits();
        let (mut xl, mut yl) = (lim.x, lim.y);
        if self.axis_equal && self.xscale == Scale::Linear && self.yscale == Scale::Linear {
            let (ux, uy) = ((xl.1 - xl.0) / pw, (yl.1 - yl.0) / ph);
            if ux > uy {
                let (c, half) = ((yl.0 + yl.1) / 2.0, ux * ph / 2.0);
                yl = (c - half, c + half);
            } else {
                let (c, half) = ((xl.0 + xl.1) / 2.0, uy * pw / 2.0);
                xl = (c - half, c + half);
            }
        }
        let ax = Ax { l, t, w: pw, h: ph, x: xl, y: yl, xs: self.xscale, ys: self.yscale, rev: self.ydir_reverse };
        let xt = self.xticks.clone().unwrap_or_else(|| ticks_for(xl, self.xscale));
        let yt = self.yticks.clone().unwrap_or_else(|| ticks_for(yl, self.yscale));
        let _ = writeln!(o, "<defs><clipPath id=\"clip{id}\"><rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\"/></clipPath></defs>", n1(l), n1(t), n1(pw), n1(ph));
        let show_axes = !self.axis_off && !self.polar;
        if show_axes && self.grid {
            if self.grid_minor {
                let minor = |ticks: &[f64], scale: Scale| -> Vec<f64> {
                    match scale {
                        Scale::Log => ticks.iter().flat_map(|&t| (2..10).map(move |k| t * k as f64)).collect(),
                        Scale::Linear => ticks.windows(2).flat_map(|w| (1..5).map(move |k| w[0] + (w[1] - w[0]) * k as f64 / 5.0)).collect(),
                    }
                };
                let mut d = String::new();
                for v in minor(&xt, self.xscale) {
                    let x = ax.tx(v);
                    if x > l && x < l + pw {
                        let _ = write!(d, "M{},{}V{}", n1(x), n1(t), n1(t + ph));
                    }
                }
                for v in minor(&yt, self.yscale) {
                    let y = ax.ty(v);
                    if y > t && y < t + ph {
                        let _ = write!(d, "M{},{}H{}", n1(l), n1(y), n1(l + pw));
                    }
                }
                let _ = writeln!(o, "<path d=\"{d}\" stroke=\"#ececec\" stroke-width=\"0.5\" fill=\"none\"/>");
            }
            let mut d = String::new();
            for &v in &xt {
                let _ = write!(d, "M{},{}V{}", n1(ax.tx(v)), n1(t), n1(t + ph));
            }
            for &v in &yt {
                let _ = write!(d, "M{},{}H{}", n1(l), n1(ax.ty(v)), n1(l + pw));
            }
            let _ = writeln!(o, "<path d=\"{d}\" stroke=\"#d8d8d8\" stroke-width=\"0.7\" fill=\"none\"/>");
        }
        if self.polar && !self.axis_off {
            let (cx, cy) = (ax.tx(0.0), ax.ty(0.0));
            let r = xl.1;
            let s = pw / (xl.1 - xl.0);
            for v in linear_ticks(0.0, r).into_iter().filter(|v| *v > 0.0) {
                let edge = if (v - r).abs() < 1e-9 * r.max(1.0) { "#000000" } else { "#d0d0d0" };
                let _ = writeln!(o, "<circle cx=\"{}\" cy=\"{}\" r=\"{}\" fill=\"none\" stroke=\"{edge}\" stroke-width=\"0.7\"/>", n1(cx), n1(cy), n1(v * s));
                text_el(o, cx + v * s * 0.17 + 2.0, cy - v * s * 0.98 - 2.0, " font-size=\"10\"", &crate::format::fmt_g(v, 4, false));
            }
            let mut d = String::new();
            for k in 0..12 {
                let a = (k as f64 * 30.0).to_radians();
                let _ = write!(d, "M{},{}L{},{}", n1(cx), n1(cy), n1(cx + r * s * a.cos()), n1(cy - r * s * a.sin()));
                text_el(o, cx + (r * s + 14.0) * a.cos(), cy - (r * s + 14.0) * a.sin() + 4.0, " text-anchor=\"middle\" font-size=\"10\"", &format!("{}", k * 30));
            }
            let _ = writeln!(o, "<path d=\"{d}\" stroke=\"#d0d0d0\" stroke-width=\"0.7\" fill=\"none\"/>");
        }
        let _ = writeln!(o, "<g clip-path=\"url(#clip{id})\">");
        for s in &self.series {
            self.draw2d(o, ctx, &ax, s);
        }
        o.push_str("</g>\n");
        if show_axes {
            if self.box_on {
                let _ = writeln!(o, "<rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\" fill=\"none\" stroke=\"#000000\"/>", n1(l), n1(t), n1(pw), n1(ph));
            } else {
                let _ = writeln!(o, "<path d=\"M{},{}V{}H{}\" fill=\"none\" stroke=\"#000000\"/>", n1(l), n1(t), n1(t + ph), n1(l + pw));
            }
            let mut d = String::new();
            for (k, &v) in xt.iter().enumerate() {
                let x = ax.tx(v);
                if !(x >= l - 0.5 && x <= l + pw + 0.5) {
                    continue;
                }
                let _ = write!(d, "M{},{}v-5", n1(x), n1(t + ph));
                let label = match &self.xticklabels {
                    Some(ls) => esc(ls.get(k).map(String::as_str).unwrap_or("")),
                    None => tick_label(v, self.xscale),
                };
                let _ = writeln!(o, "<text x=\"{}\" y=\"{}\" text-anchor=\"middle\">{label}</text>", n1(x), n1(t + ph + 17.0));
            }
            for (k, &v) in yt.iter().enumerate() {
                let y = ax.ty(v);
                if !(y >= t - 0.5 && y <= t + ph + 0.5) {
                    continue;
                }
                let _ = write!(d, "M{},{}h5", n1(l), n1(y));
                let label = match &self.yticklabels {
                    Some(ls) => esc(ls.get(k).map(String::as_str).unwrap_or("")),
                    None => tick_label(v, self.yscale),
                };
                let _ = writeln!(o, "<text x=\"{}\" y=\"{}\" text-anchor=\"end\">{label}</text>", n1(l - 6.0), n1(y + 4.0));
            }
            let _ = writeln!(o, "<path d=\"{d}\" stroke=\"#000000\" fill=\"none\"/>");
        }
        for tx in &self.texts {
            if let Some((x, y)) = ax.pt(tx.x, tx.y) {
                text_el(o, x, y, "", &tx.text);
            }
        }
        if let Some(s) = &self.title {
            text_el(o, l + pw / 2.0, t - 14.0, " text-anchor=\"middle\" font-size=\"14\" font-weight=\"bold\"", s);
        }
        if !self.axis_off {
            if let Some(s) = &self.xlabel {
                text_el(o, l + pw / 2.0, t + ph + 38.0, " text-anchor=\"middle\" font-size=\"13\"", s);
            }
            if let Some(s) = &self.ylabel {
                let (x, y) = (l - 52.0, t + ph / 2.0);
                let _ = writeln!(o, "<text x=\"{}\" y=\"{}\" text-anchor=\"middle\" font-size=\"13\" transform=\"rotate(-90 {} {})\">{}</text>", n1(x), n1(y), n1(x), n1(y), esc(s));
            }
        }
        self.draw_legend(o, ctx, l, t, pw, ph);
        if self.colorbar {
            draw_colorbar(o, ctx, l + pw + 15.0, t, ph);
        }
    }

    fn draw2d(&self, o: &mut String, ctx: &Ctx, ax: &Ax, s: &Series) {
        let color = ctx.series_color(s);
        let pts: Vec<Option<(f64, f64)>> = s.x.iter().zip(&s.y).map(|(&x, &y)| ax.pt(x, y)).collect();
        let draw_markers = |o: &mut String| {
            if let Some(m) = s.style.marker {
                let fill = face_fill(&s.style, &color);
                for (i, p) in pts.iter().enumerate() {
                    if let Some((x, y)) = p {
                        let r = s.sizes.get(i).copied().unwrap_or(s.style.marker_size / 2.0);
                        let c = s.paints.get(i).map(|p| ctx.paint(p)).unwrap_or_else(|| color.clone());
                        let f = if s.paints.is_empty() || fill == "none" { fill.clone() } else { c.clone() };
                        marker(o, m, *x, *y, r, &c, &f);
                    }
                }
            }
        };
        match s.kind {
            Kind::Line | Kind::ErrorBar => {
                if s.style.line != LineStyle::None {
                    polylines(o, &pts, &stroke_attrs(&color, &s.style));
                }
                if s.kind == Kind::ErrorBar {
                    let mut d = String::new();
                    for i in 0..s.x.len().min(s.y.len()) {
                        let (x, y) = (s.x[i], s.y[i]);
                        let e = |k: usize| s.err[k].get(i).copied().unwrap_or(0.0);
                        if (e(0) != 0.0 || e(1) != 0.0)
                            && let (Some(a), Some(b)) = (ax.pt(x, y - e(0)), ax.pt(x, y + e(1)))
                        {
                            let _ = write!(d, "M{},{}V{}M{},{}h8M{},{}h8", n1(a.0), n1(a.1), n1(b.1), n1(a.0 - 4.0), n1(a.1), n1(b.0 - 4.0), n1(b.1));
                        }
                        if (e(2) != 0.0 || e(3) != 0.0)
                            && let (Some(a), Some(b)) = (ax.pt(x - e(2), y), ax.pt(x + e(3), y))
                        {
                            let _ = write!(d, "M{},{}H{}M{},{}v8M{},{}v8", n1(a.0), n1(a.1), n1(b.0), n1(a.0), n1(a.1 - 4.0), n1(b.0), n1(b.1 - 4.0));
                        }
                    }
                    let _ = writeln!(o, "<path d=\"{d}\" fill=\"none\" stroke=\"{color}\" stroke-width=\"1\"/>");
                }
                draw_markers(o);
            }
            Kind::Scatter => draw_markers(o),
            Kind::Stem => {
                let b = s.base.first().copied().unwrap_or(0.0);
                let by = ax.ty(b);
                let _ = writeln!(o, "<line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"#000000\" stroke-width=\"0.8\"/>", n1(ax.l), n1(by), n1(ax.l + ax.w), n1(by));
                let mut d = String::new();
                for p in pts.iter().flatten() {
                    let _ = write!(d, "M{},{}V{}", n1(p.0), n1(by), n1(p.1));
                }
                let _ = writeln!(o, "<path d=\"{d}\"{}/>", stroke_attrs(&color, &s.style));
                draw_markers(o);
            }
            Kind::Bar => {
                let fill = s.fill.as_ref().map(|p| ctx.paint(p)).unwrap_or_else(|| color.clone());
                let edge = s.style.edge.clone().unwrap_or_else(|| "none".into());
                for i in 0..s.x.len().min(s.y.len()) {
                    let (p, v, b) = (s.x[i], s.y[i], s.base.get(i).copied().unwrap_or(0.0));
                    let (r0, r1) = if s.horizontal {
                        let (y0, y1) = (ax.ty(p - s.width / 2.0), ax.ty(p + s.width / 2.0));
                        let x0 = if self.xscale == Scale::Log && b <= 0.0 { ax.l } else { ax.tx(b) };
                        ((x0, y0), (ax.tx(v), y1))
                    } else {
                        let (x0, x1) = (ax.tx(p - s.width / 2.0), ax.tx(p + s.width / 2.0));
                        let y0 = if self.yscale == Scale::Log && b <= 0.0 { ax.t + ax.h } else { ax.ty(b) };
                        ((x0, y0), (x1, ax.ty(v)))
                    };
                    if [r0.0, r0.1, r1.0, r1.1].iter().all(|v| v.is_finite()) {
                        let _ = writeln!(
                            o,
                            "<rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\" fill=\"{fill}\" fill-opacity=\"{}\" stroke=\"{edge}\" stroke-width=\"{}\"/>",
                            n1(r0.0.min(r1.0)),
                            n1(r0.1.min(r1.1)),
                            n1((r1.0 - r0.0).abs()),
                            n1((r1.1 - r0.1).abs()),
                            s.style.alpha,
                            n1(s.style.width)
                        );
                    }
                }
            }
            Kind::Fill => {
                let fill = s.fill.as_ref().map(|p| ctx.paint(p)).unwrap_or_else(|| color.clone());
                let edge = s.style.edge.clone().unwrap_or_else(|| "none".into());
                let p: Vec<String> = pts.iter().flatten().map(|(x, y)| format!("{},{}", n1(*x), n1(*y))).collect();
                let _ = writeln!(o, "<polygon points=\"{}\" fill=\"{fill}\" fill-opacity=\"{}\" stroke=\"{edge}\" stroke-width=\"1\"/>", p.join(" "), s.style.alpha);
            }
            Kind::Quiver => {
                let mut d = String::new();
                for i in 0..pts.len().min(s.u.len()).min(s.v.len()) {
                    let (Some(a), Some(b)) = (pts[i], ax.pt(s.x[i] + s.u[i], s.y[i] + s.v[i])) else { continue };
                    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
                    let len = (dx * dx + dy * dy).sqrt();
                    if len < 1e-9 {
                        continue;
                    }
                    let hl = (len * 0.3).min(10.0);
                    let ang = dy.atan2(dx);
                    let h1 = (b.0 - hl * (ang - 0.4).cos(), b.1 - hl * (ang - 0.4).sin());
                    let h2 = (b.0 - hl * (ang + 0.4).cos(), b.1 - hl * (ang + 0.4).sin());
                    let _ = write!(d, "M{},{}L{},{}M{},{}L{},{}L{},{}", n1(a.0), n1(a.1), n1(b.0), n1(b.1), n1(h1.0), n1(h1.1), n1(b.0), n1(b.1), n1(h2.0), n1(h2.1));
                }
                let _ = writeln!(o, "<path d=\"{d}\"{}/>", stroke_attrs(&color, &s.style));
            }
            Kind::Surface => {
                let Some(sf) = &s.surface else { return };
                let (nr, nc) = sf.z.dim();
                for i in 0..nr.saturating_sub(1) {
                    for j in 0..nc.saturating_sub(1) {
                        let cs = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)];
                        let p: Option<Vec<(f64, f64)>> = cs.iter().map(|&c| ax.pt(sf.x[c], sf.y[c])).collect();
                        let Some(p) = p else { continue };
                        let cv = cs.iter().map(|&c| sf.c[c]).sum::<f64>() / 4.0;
                        let col = map_color(&ctx.cmap, cv, ctx.clim.0, ctx.clim.1);
                        let faceted = self.shading == Shading::Faceted;
                        let (fill, stroke) = if sf.mesh {
                            ("none".to_string(), col)
                        } else if faceted {
                            (col, "#000000".to_string())
                        } else {
                            (col.clone(), col)
                        };
                        let ps: Vec<String> = p.iter().map(|(x, y)| format!("{},{}", n1(*x), n1(*y))).collect();
                        let sw = if faceted || sf.mesh { 0.5 } else { 0.3 };
                        let _ = writeln!(o, "<polygon points=\"{}\" fill=\"{fill}\" stroke=\"{stroke}\" stroke-width=\"{sw}\"/>", ps.join(" "));
                    }
                }
            }
            Kind::Patches => {
                for (poly, paint) in &s.polys {
                    let c = ctx.paint(paint);
                    let ps: Vec<String> = poly.iter().filter_map(|&(x, y)| ax.pt(x, y)).map(|(x, y)| format!("{},{}", n1(x), n1(y))).collect();
                    let _ = writeln!(o, "<polygon points=\"{}\" fill=\"{c}\" stroke=\"{c}\" stroke-width=\"1\" stroke-linejoin=\"round\"/>", ps.join(" "));
                }
            }
            Kind::Image => {
                let Some(im) = &s.image else { return };
                let (nr, nc) = im.c.dim();
                let dx = if nc > 1 { (im.x.1 - im.x.0) / (nc - 1) as f64 } else { 1.0 };
                let dy = if nr > 1 { (im.y.1 - im.y.0) / (nr - 1) as f64 } else { 1.0 };
                o.push_str("<g shape-rendering=\"crispEdges\">\n");
                for i in 0..nr {
                    for j in 0..nc {
                        let (cx, cy) = (im.x.0 + dx * j as f64, im.y.0 + dy * i as f64);
                        let (Some(a), Some(b)) = (ax.pt(cx - dx / 2.0, cy - dy / 2.0), ax.pt(cx + dx / 2.0, cy + dy / 2.0)) else { continue };
                        let v = im.c[[i, j]];
                        let c = if im.direct { direct_color(&ctx.cmap, v) } else { map_color(&ctx.cmap, v, ctx.clim.0, ctx.clim.1) };
                        let _ = writeln!(o, "<rect x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\" fill=\"{c}\"/>", n1(a.0.min(b.0)), n1(a.1.min(b.1)), n1((b.0 - a.0).abs() + 0.5), n1((b.1 - a.1).abs() + 0.5));
                    }
                }
                o.push_str("</g>\n");
            }
        }
    }
}
type Face = (f64, Vec<(f64, f64)>, String, String, f64);

impl Figure {
    fn render3d(&self, o: &mut String, ctx: &Ctx, w: f64, h: f64) {
        let (az, el) = self.view.unwrap_or((-37.5, 30.0));
        let (a, e) = (az.to_radians(), el.to_radians());
        let lim = self.limits();
        let cb = if self.colorbar { 70.0 } else { 0.0 };
        let (l, t, pw, ph) = (80.0, 45.0, w - 80.0 - 40.0 - cb, h - 45.0 - 60.0);
        let pn = |x: f64, y: f64, z: f64| -> (f64, f64, f64) {
            let u = a.cos() * x + a.sin() * y;
            let v = -e.sin() * a.sin() * x + e.sin() * a.cos() * y + e.cos() * z;
            let d = e.cos() * a.sin() * x - e.cos() * a.cos() * y + e.sin() * z;
            (u, v, d)
        };
        let half = |k: usize, bit: usize| if k & bit == 0 { -0.5 } else { 0.5 };
        let corners: Vec<(f64, f64, f64)> = (0..8).map(|k| pn(half(k, 1), half(k, 2), half(k, 4))).collect();
        let (umin, umax) = minmax(corners.iter().map(|c| c.0));
        let (vmin, vmax) = minmax(corners.iter().map(|c| c.1));
        let scale = (pw / (umax - umin).max(1e-9)).min(ph / (vmax - vmin).max(1e-9));
        let (uc, vc) = ((umin + umax) / 2.0, (vmin + vmax) / 2.0);
        let scr = |p: (f64, f64, f64)| -> (f64, f64) { (l + pw / 2.0 + (p.0 - uc) * scale, t + ph / 2.0 - (p.1 - vc) * scale) };
        let nz = |v: f64, lim: (f64, f64)| if lim.1 > lim.0 { (v - lim.0) / (lim.1 - lim.0) - 0.5 } else { 0.0 };
        let proj = |x: f64, y: f64, z: f64| -> Option<(f64, f64, f64)> {
            let p = pn(nz(x, lim.x), nz(y, lim.y), nz(z, lim.z));
            let s = scr(p);
            (s.0.is_finite() && s.1.is_finite()).then_some((s.0, s.1, p.2))
        };
        let vd = (e.cos() * a.sin(), -e.cos() * a.cos(), e.sin());
        let back = |c: f64| if c > 0.0 { -0.5 } else { 0.5 };
        let (xb, yb, zb) = (back(vd.0), back(vd.1), back(vd.2));
        let p2 = |x: f64, y: f64, z: f64| scr(pn(x, y, z));
        let pts_str = |ps: &[(f64, f64)]| ps.iter().map(|(x, y)| format!("{},{}", n1(*x), n1(*y))).collect::<Vec<_>>().join(" ");
        let norm_t = |ts: Vec<f64>, lim: (f64, f64)| -> Vec<(f64, f64)> { ts.into_iter().map(|v| (v, nz(v, lim))).filter(|(_, n)| n.abs() <= 0.5 + 1e-9).collect() };
        let (xtn, ytn, ztn) = (norm_t(self.ticks('x'), lim.x), norm_t(self.ticks('y'), lim.y), norm_t(self.ticks('z'), lim.z));
        if !self.axis_off {
            let panes = [
                [p2(-0.5, -0.5, zb), p2(0.5, -0.5, zb), p2(0.5, 0.5, zb), p2(-0.5, 0.5, zb)],
                [p2(xb, -0.5, -0.5), p2(xb, 0.5, -0.5), p2(xb, 0.5, 0.5), p2(xb, -0.5, 0.5)],
                [p2(-0.5, yb, -0.5), p2(0.5, yb, -0.5), p2(0.5, yb, 0.5), p2(-0.5, yb, 0.5)],
            ];
            for p in &panes {
                let _ = writeln!(o, "<polygon points=\"{}\" fill=\"#fafafa\" stroke=\"#808080\" stroke-width=\"0.6\"/>", pts_str(p));
            }
            if self.grid {
                let mut d = String::new();
                let mut seg = |a: (f64, f64), b: (f64, f64)| {
                    let _ = write!(d, "M{},{}L{},{}", n1(a.0), n1(a.1), n1(b.0), n1(b.1));
                };
                for &(_, x) in &xtn {
                    seg(p2(x, -0.5, zb), p2(x, 0.5, zb));
                    seg(p2(x, yb, -0.5), p2(x, yb, 0.5));
                }
                for &(_, y) in &ytn {
                    seg(p2(-0.5, y, zb), p2(0.5, y, zb));
                    seg(p2(xb, y, -0.5), p2(xb, y, 0.5));
                }
                for &(_, z) in &ztn {
                    seg(p2(xb, -0.5, z), p2(xb, 0.5, z));
                    seg(p2(-0.5, yb, z), p2(0.5, yb, z));
                }
                let _ = writeln!(o, "<path d=\"{d}\" stroke=\"#d0d0d0\" stroke-width=\"0.6\" fill=\"none\"/>");
            }
            for &(v, x) in &xtn {
                let p = p2(x, -yb * 1.3, zb);
                let _ = writeln!(o, "<text x=\"{}\" y=\"{}\" text-anchor=\"middle\" font-size=\"11\">{}</text>", n1(p.0), n1(p.1 + 8.0), tick_label(v, Scale::Linear));
            }
            for &(v, y) in &ytn {
                let p = p2(-xb * 1.3, y, zb);
                let _ = writeln!(o, "<text x=\"{}\" y=\"{}\" text-anchor=\"middle\" font-size=\"11\">{}</text>", n1(p.0), n1(p.1 + 8.0), tick_label(v, Scale::Linear));
            }
            let zc = [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)].into_iter().min_by(|a, b| p2(a.0, a.1, 0.0).0.total_cmp(&p2(b.0, b.1, 0.0).0)).unwrap();
            for &(v, z) in &ztn {
                let p = p2(zc.0, zc.1, z);
                let _ = writeln!(o, "<text x=\"{}\" y=\"{}\" text-anchor=\"end\" font-size=\"11\">{}</text>", n1(p.0 - 8.0), n1(p.1 + 4.0), tick_label(v, Scale::Linear));
            }
            if let Some(s) = &self.xlabel {
                let p = p2(0.0, -yb * 1.7, zb);
                text_el(o, p.0, p.1 + 12.0, " text-anchor=\"middle\" font-size=\"13\"", s);
            }
            if let Some(s) = &self.ylabel {
                let p = p2(-xb * 1.7, 0.0, zb);
                text_el(o, p.0, p.1 + 12.0, " text-anchor=\"middle\" font-size=\"13\"", s);
            }
            if let Some(s) = &self.zlabel {
                let p = p2(zc.0, zc.1, 0.0);
                let (x, y) = (p.0 - 45.0, p.1);
                let _ = writeln!(o, "<text x=\"{}\" y=\"{}\" text-anchor=\"middle\" font-size=\"13\" transform=\"rotate(-90 {} {})\">{}</text>", n1(x), n1(y), n1(x), n1(y), esc(s));
            }
        }
        // Faces are depth sorted so that nearer faces are painted last.
        let mut faces: Vec<Face> = Vec::new();
        for s in &self.series {
            match s.kind {
                Kind::Surface => {
                    let Some(sf) = &s.surface else { continue };
                    let (nr, nc) = sf.z.dim();
                    for i in 0..nr.saturating_sub(1) {
                        for j in 0..nc.saturating_sub(1) {
                            let cs = [(i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j)];
                            let p: Option<Vec<(f64, f64, f64)>> = cs.iter().map(|&c| proj(sf.x[c], sf.y[c], sf.z[c])).collect();
                            let Some(p) = p else { continue };
                            let depth = p.iter().map(|q| q.2).sum::<f64>() / 4.0;
                            let cv = cs.iter().map(|&c| sf.c[c]).sum::<f64>() / 4.0;
                            let col = map_color(&ctx.cmap, cv, ctx.clim.0, ctx.clim.1);
                            let (fill, stroke) = if sf.mesh {
                                ("#ffffff".to_string(), col)
                            } else if self.shading == Shading::Faceted {
                                (col, "#000000".to_string())
                            } else {
                                (col.clone(), col)
                            };
                            faces.push((depth, p.iter().map(|q| (q.0, q.1)).collect(), fill, stroke, if sf.mesh { 0.8 } else { 0.4 }));
                        }
                    }
                }
                Kind::Fill | Kind::Patches => {
                    let polys: Vec<(Vec<(f64, f64)>, String)> = if s.kind == Kind::Fill {
                        vec![(s.x.iter().copied().zip(s.y.iter().copied()).collect(), s.fill.as_ref().map(|p| ctx.paint(p)).unwrap_or_else(|| s.color.clone()))]
                    } else {
                        s.polys.iter().map(|(p, c)| (p.clone(), ctx.paint(c))).collect()
                    };
                    for (poly, c) in polys {
                        let p: Vec<(f64, f64, f64)> = poly.iter().filter_map(|&(x, y)| proj(x, y, lim.z.0)).collect();
                        let depth = p.iter().map(|q| q.2).sum::<f64>() / p.len().max(1) as f64;
                        faces.push((depth, p.iter().map(|q| (q.0, q.1)).collect(), c.clone(), c, 0.5));
                    }
                }
                _ => {}
            }
        }
        faces.sort_by(|a, b| a.0.total_cmp(&b.0));
        for (_, p, fill, stroke, sw) in &faces {
            let _ = writeln!(o, "<polygon points=\"{}\" fill=\"{fill}\" stroke=\"{stroke}\" stroke-width=\"{sw}\"/>", pts_str(p));
        }
        for s in &self.series {
            if !matches!(s.kind, Kind::Line | Kind::Scatter | Kind::Stem | Kind::ErrorBar | Kind::Quiver) {
                continue;
            }
            let color = ctx.series_color(s);
            let pts: Vec<Option<(f64, f64, f64)>> = (0..s.x.len().min(s.y.len())).map(|i| proj(s.x[i], s.y[i], s.z.get(i).copied().unwrap_or(lim.z.0))).collect();
            let flat: Vec<Option<(f64, f64)>> = pts.iter().map(|p| p.map(|q| (q.0, q.1))).collect();
            if s.kind != Kind::Scatter && s.style.line != LineStyle::None {
                polylines(o, &flat, &stroke_attrs(&color, &s.style));
            }
            if let Some(m) = s.style.marker {
                let fill = face_fill(&s.style, &color);
                let mut order: Vec<(usize, (f64, f64, f64))> = pts.iter().enumerate().filter_map(|(i, p)| p.map(|p| (i, p))).collect();
                order.sort_by(|a, b| a.1.2.total_cmp(&b.1.2));
                for (i, p) in order {
                    let r = s.sizes.get(i).copied().unwrap_or(s.style.marker_size / 2.0);
                    let c = s.paints.get(i).map(|p| ctx.paint(p)).unwrap_or_else(|| color.clone());
                    let f = if s.paints.is_empty() || fill == "none" { fill.clone() } else { c.clone() };
                    marker(o, m, p.0, p.1, r, &c, &f);
                }
            }
        }
        for tx in &self.texts {
            if let Some(p) = proj(tx.x, tx.y, tx.z.unwrap_or(lim.z.0)) {
                text_el(o, p.0, p.1, "", &tx.text);
            }
        }
        if let Some(s) = &self.title {
            text_el(o, l + pw / 2.0, t - 18.0, " text-anchor=\"middle\" font-size=\"14\" font-weight=\"bold\"", s);
        }
        self.draw_legend(o, ctx, l, t, pw, ph);
        if self.colorbar {
            draw_colorbar(o, ctx, l + pw + 25.0, t, ph);
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::{linspace, row};

    fn n(m: Matrix) -> PlotArg {
        PlotArg::Num(m)
    }
    fn s(v: &str) -> PlotArg {
        PlotArg::Str(v.to_string())
    }

    #[test]
    fn spec_parsing() {
        assert_eq!(parse_spec("r--", 0), ("#ff0000".to_string(), Kind::Line));
        assert_eq!(parse_spec("bo", 0).1, Kind::Scatter);
        let p = parse_line_spec("k-.s;Data;").unwrap();
        assert_eq!((p.color.as_deref(), p.line, p.marker, p.label.as_deref()), (Some("#000000"), Some(LineStyle::DashDot), Some('s'), Some("Data")));
        assert!(parse_line_spec("LineWidth").is_none());
    }

    #[test]
    fn svg_contains_series_and_labels() {
        reset();
        let x = linspace(0.0, 1.0, 5);
        plot(&x, &x.mapv(|v| v * v), "r").unwrap();
        title("T<1>");
        let svg = current_svg();
        assert!(svg.contains("<polyline") && svg.contains("#ff0000") && svg.contains("T&lt;1&gt;"));
        assert!(plot(&row(vec![1.0, 2.0]), &row(vec![1.0]), "").is_err());
        reset();
    }

    #[test]
    fn subplots_render_every_panel() {
        reset();
        let x = row(vec![1.0, 2.0, 3.0]);
        subplot(2, 1, 1).unwrap();
        plot(&x, &x, "r").unwrap();
        subplot(2, 1, 2).unwrap();
        plot(&x, &x, "b").unwrap();
        subplot(2, 1, 1).unwrap();
        assert_eq!(current().series.len(), 1);
        let svg = current_svg();
        assert_eq!(svg.matches("<polyline").count(), 2);
        assert!(svg.contains("#ff0000") && svg.contains("#0000ff"));
        assert!(subplot(2, 1, 3).is_err());
        finish_figure();
        assert!(!has_data());
        reset();
    }

    #[test]
    fn hold_semantics() {
        reset();
        let x = row(vec![1.0, 2.0]);
        plot(&x, &x, "").unwrap();
        plot(&x, &x, "").unwrap();
        assert_eq!(current().series.len(), 1, "plot replaces without hold");
        hold(true);
        plot(&x, &x, "").unwrap();
        assert_eq!(current().series.len(), 2);
        reset();
    }

    #[test]
    fn plot_groups_properties_and_legend() {
        reset();
        let x = row(vec![1.0, 2.0, 3.0]);
        let args = [n(x.clone()), n(x.clone()), s("r--o"), n(x.clone()), n(x.mapv(|v| v * 2.0)), s("LineWidth"), n(crate::scalar(3.0)), s("DisplayName"), s("two")];
        call("plot", &args, 0).unwrap().unwrap();
        let f = current();
        assert_eq!(f.series.len(), 2);
        assert_eq!(f.series[0].style.line, LineStyle::Dashed);
        assert_eq!(f.series[1].style.width, 4.0);
        assert_eq!(f.series[0].label.as_deref(), Some("two"), "trailing properties apply to every line");
        call("legend", &[s("show")], 0).unwrap();
        let svg = current_svg();
        assert_eq!(svg.matches("<polyline").count(), 2);
        assert_eq!(svg.matches(">two</text>").count(), 2);
        assert!(call("plot", &[n(x.clone()), s("q")], 0).is_err());
        reset();
    }

    #[test]
    fn log_axes_and_ticks() {
        assert_eq!(log_ticks(1.0, 1000.0), vec![1.0, 10.0, 100.0, 1000.0]);
        assert_eq!(log_ticks(1.0, 5.0), vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        assert_eq!(linear_ticks(0.0, 1.0), vec![0.0, 0.2, 0.4, 0.6000000000000001, 0.8, 1.0]);
        reset();
        call("loglog", &[n(row(vec![1.0, 10.0, 100.0])), n(row(vec![2.0, 20.0, 300.0]))], 0).unwrap();
        let f = current();
        assert_eq!((f.xscale, f.yscale), (Scale::Log, Scale::Log));
        assert_eq!(f.limits().y, (1.0, 1000.0));
        assert!(current_svg().contains("10<tspan"));
        reset();
    }

    #[test]
    fn hist_counts_and_centers() {
        let data = [1.0, 2.0, 2.0, 3.0, 3.0, 3.0];
        let c = hist_centers(&data, 3);
        assert!((c[0] - 4.0 / 3.0).abs() < 1e-12 && (c[2] - 8.0 / 3.0).abs() < 1e-12);
        assert_eq!(hist_counts(&data, &c), vec![1.0, 2.0, 3.0]);
        let out = call("hist", &[n(row(data.to_vec())), n(crate::scalar(3.0))], 2).unwrap().unwrap();
        assert_eq!(out[0], row(vec![1.0, 2.0, 3.0]));
        assert!(!has_data(), "hist with outputs does not plot");
    }

    #[test]
    fn contour_lines_marching_squares() {
        // Cone z = |x| + |y| on a 3x3 grid: level 0.5 forms a closed diamond.
        let xs: [f64; 3] = [-1.0, 0.0, 1.0];
        let z = Matrix::from_shape_fn((3, 3), |(i, j)| xs[i].abs() + xs[j].abs());
        let lines = contour_lines(&xs, &xs, &z, 0.5);
        assert_eq!(lines.len(), 1);
        let l = &lines[0];
        assert_eq!(l.first(), l.last(), "closed loop");
        assert!(l.iter().all(|(x, y)| (x.abs() + y.abs() - 0.5).abs() < 1e-12));
        assert!(contour_lines(&xs, &xs, &z, 5.0).is_empty());
        assert_eq!(contour_levels(0.0, 1.0, Some(3)), vec![0.25, 0.5, 0.75]);
    }

    #[test]
    fn colormaps() {
        let j = colormap_by_name("jet", 64).unwrap();
        assert_eq!(j.len(), 64);
        assert_eq!(j[0], [0.0, 0.0, 0.5]);
        let g = colormap_by_name("gray", 3).unwrap();
        assert_eq!(g, vec![[0.0; 3], [0.5; 3], [1.0; 3]]);
        let m = call("hot", &[n(crate::scalar(4.0))], 1).unwrap().unwrap();
        assert_eq!(m[0].dim(), (4, 3));
        assert!(colormap_by_name("nope", 4).is_none());
    }

    #[test]
    fn bars_surfaces_and_images_render() {
        reset();
        let y = Matrix::from_shape_vec((3, 2), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        call("bar", &[n(y.clone()), s("stacked")], 0).unwrap();
        let f = current();
        assert_eq!(f.series.len(), 2);
        assert_eq!(f.series[1].base, vec![1.0, 3.0, 5.0]);
        assert_eq!(current_svg().matches("<rect").count() - 3, 6, "six bars plus background, clip and box");
        let z = Matrix::from_shape_fn((4, 5), |(i, j)| (i * j) as f64);
        call("surf", &[n(z.clone())], 0).unwrap();
        assert!(current().view.is_some());
        assert_eq!(current_svg().matches("<polygon").count(), 3 + 12);
        call("contourf", &[n(z.clone()), n(crate::scalar(3.0))], 0).unwrap();
        call("colorbar", &[], 0).unwrap();
        let svg = current_svg();
        assert!(svg.contains("<polygon") && svg.contains("<polyline"));
        call("imagesc", &[n(z)], 0).unwrap();
        assert!(current().ydir_reverse);
        assert_eq!(current().limits().x, (0.5, 5.5));
        reset();
    }

    #[test]
    fn axis_queries_and_options() {
        reset();
        call("plot", &[n(row(vec![0.0, 3.0])), n(row(vec![0.0, 7.0]))], 0).unwrap();
        let a = call("axis", &[], 1).unwrap().unwrap();
        assert_eq!(a[0], row(vec![0.0, 3.0, 0.0, 7.0]));
        call("axis", &[n(row(vec![-1.0, 1.0, -2.0, 2.0]))], 0).unwrap();
        assert_eq!(call("xlim", &[], 1).unwrap().unwrap()[0], row(vec![-1.0, 1.0]));
        call("axis", &[s("equal")], 0).unwrap();
        assert!(call("axis", &[s("bogus")], 0).is_err());
        call("xticks", &[n(row(vec![0.5, -0.5]))], 0).unwrap();
        assert_eq!(call("xticks", &[], 1).unwrap().unwrap()[0], row(vec![-0.5, 0.5]));
        call("text", &[n(crate::scalar(0.0)), n(crate::scalar(0.0)), s("hi & bye")], 0).unwrap();
        assert!(current_svg().contains("hi &amp; bye"));
        reset();
    }

    #[test]
    fn print_rejects_other_formats() {
        reset();
        call("plot", &[n(row(vec![1.0, 2.0]))], 0).unwrap();
        let e = call("print", &[s("-dpng"), s("x.png")], 0).unwrap_err();
        assert!(e.to_string().contains("only SVG"));
        assert!(call("saveas", &[n(crate::scalar(1.0)), s("x.pdf")], 0).is_err());
        reset();
    }
}
