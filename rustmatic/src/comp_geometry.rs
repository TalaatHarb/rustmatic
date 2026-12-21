//! Two-dimensional computational geometry: convex hulls, Delaunay
//! triangulations, Voronoi diagrams, point location, nearest-point search,
//! scattered-data interpolation and point-in-polygon tests.
//!
//! All geometric decisions (orientation and in-circle tests) use adaptive
//! predicates: a fast floating-point evaluation with a forward error bound,
//! falling back to exact floating-point expansion arithmetic when the sign is
//! uncertain. Script-facing indices are 1-based; the `pub fn` APIs that take
//! or return `usize` indices are 0-based.

use std::collections::HashMap;

use crate::{Error, Matrix, Result};

/// A point in the plane as `[x, y]`.
pub type Point = [f64; 2];

// ---------------------------------------------------------------------------
// Exact arithmetic (Shewchuk-style floating-point expansions)
// ---------------------------------------------------------------------------

fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let x = a + b;
    let bv = x - a;
    let av = x - bv;
    (x, (a - av) + (b - bv))
}

fn two_product(a: f64, b: f64) -> (f64, f64) {
    let x = a * b;
    (x, a.mul_add(b, -x))
}

/// Adds `b` to the nonoverlapping expansion `e` (increasing magnitude, zero-free).
fn grow(e: &mut Vec<f64>, b: f64) {
    let mut q = b;
    let mut h = Vec::with_capacity(e.len() + 1);
    for &component in e.iter() {
        let (sum, err) = two_sum(q, component);
        q = sum;
        if err != 0.0 {
            h.push(err);
        }
    }
    if q != 0.0 {
        h.push(q);
    }
    *e = h;
}

fn exp_diff(a: f64, b: f64) -> Vec<f64> {
    let mut e = Vec::new();
    grow(&mut e, a);
    grow(&mut e, -b);
    e
}

fn exp_add(e: &[f64], f: &[f64]) -> Vec<f64> {
    let mut r = e.to_vec();
    for &x in f {
        grow(&mut r, x);
    }
    r
}

fn exp_sub(e: &[f64], f: &[f64]) -> Vec<f64> {
    let mut r = e.to_vec();
    for &x in f {
        grow(&mut r, -x);
    }
    r
}

fn exp_mul(e: &[f64], f: &[f64]) -> Vec<f64> {
    let mut r = Vec::new();
    for &a in e {
        for &b in f {
            let (x, y) = two_product(a, b);
            grow(&mut r, y);
            grow(&mut r, x);
        }
    }
    r
}

fn exp_sign(e: &[f64]) -> f64 {
    e.last().map_or(0.0, |v| v.signum())
}

const ORIENT_BOUND: f64 = 3.330_669_073_875_472e-16 * 2.0;
const INCIRCLE_BOUND: f64 = 1.110_223_024_625_157_7e-15 * 2.0;

/// Orientation of `c` relative to the directed line `a -> b`: positive when
/// `a, b, c` turn counter-clockwise, negative when clockwise, zero when the
/// three points are exactly collinear. Only the sign is meaningful.
pub fn orient2d(a: Point, b: Point, c: Point) -> f64 {
    let left = (a[0] - c[0]) * (b[1] - c[1]);
    let right = (a[1] - c[1]) * (b[0] - c[0]);
    let det = left - right;
    let bound = ORIENT_BOUND * (left.abs() + right.abs());
    if det.abs() > bound {
        return det;
    }
    let acx = exp_diff(a[0], c[0]);
    let bcy = exp_diff(b[1], c[1]);
    let acy = exp_diff(a[1], c[1]);
    let bcx = exp_diff(b[0], c[0]);
    exp_sign(&exp_sub(&exp_mul(&acx, &bcy), &exp_mul(&acy, &bcx)))
}

/// In-circle test: positive when `d` lies strictly inside the circle through
/// the counter-clockwise triangle `a, b, c`, negative when outside, zero when
/// the four points are exactly cocircular. Only the sign is meaningful.
pub fn incircle(a: Point, b: Point, c: Point, d: Point) -> f64 {
    let (adx, ady) = (a[0] - d[0], a[1] - d[1]);
    let (bdx, bdy) = (b[0] - d[0], b[1] - d[1]);
    let (cdx, cdy) = (c[0] - d[0], c[1] - d[1]);
    let alift = adx * adx + ady * ady;
    let blift = bdx * bdx + bdy * bdy;
    let clift = cdx * cdx + cdy * cdy;
    let det = alift * (bdx * cdy - cdx * bdy)
        + blift * (cdx * ady - adx * cdy)
        + clift * (adx * bdy - bdx * ady);
    let permanent = ((bdx * cdy).abs() + (cdx * bdy).abs()) * alift
        + ((cdx * ady).abs() + (adx * cdy).abs()) * blift
        + ((adx * bdy).abs() + (bdx * ady).abs()) * clift;
    if det.abs() > INCIRCLE_BOUND * permanent {
        return det;
    }
    let (adx, ady) = (exp_diff(a[0], d[0]), exp_diff(a[1], d[1]));
    let (bdx, bdy) = (exp_diff(b[0], d[0]), exp_diff(b[1], d[1]));
    let (cdx, cdy) = (exp_diff(c[0], d[0]), exp_diff(c[1], d[1]));
    let lift = |x: &[f64], y: &[f64]| exp_add(&exp_mul(x, x), &exp_mul(y, y));
    let cross = |x1: &[f64], y1: &[f64], x2: &[f64], y2: &[f64]| {
        exp_sub(&exp_mul(x1, y2), &exp_mul(x2, y1))
    };
    let ta = exp_mul(&lift(&adx, &ady), &cross(&bdx, &bdy, &cdx, &cdy));
    let tb = exp_mul(&lift(&bdx, &bdy), &cross(&cdx, &cdy, &adx, &ady));
    let tc = exp_mul(&lift(&cdx, &cdy), &cross(&adx, &ady, &bdx, &bdy));
    exp_sign(&exp_add(&exp_add(&ta, &tb), &tc))
}

/// Circumcenter of the triangle `a, b, c` (the point equidistant from all
/// three vertices). Non-finite for degenerate triangles.
pub fn circumcenter(a: Point, b: Point, c: Point) -> Point {
    let (bx, by) = (b[0] - a[0], b[1] - a[1]);
    let (cx, cy) = (c[0] - a[0], c[1] - a[1]);
    let d = 2.0 * (bx * cy - by * cx);
    let b2 = bx * bx + by * by;
    let c2 = cx * cx + cy * cy;
    [a[0] + (cy * b2 - by * c2) / d, a[1] + (bx * c2 - cx * b2) / d]
}

// ---------------------------------------------------------------------------
// Point handling helpers
// ---------------------------------------------------------------------------

/// Column-major flattening (Octave `x(:)`).
fn flat(m: &Matrix) -> Vec<f64> {
    m.t().iter().copied().collect()
}

fn column(values: Vec<f64>) -> Matrix {
    let n = values.len();
    Matrix::from_shape_vec((n, 1), values).expect("column shape")
}

fn shaped_like(shape: (usize, usize), values: Vec<f64>) -> Matrix {
    // values are column-major; build the transposed array then transpose.
    Matrix::from_shape_vec((shape.1, shape.0), values)
        .expect("shape")
        .reversed_axes()
        .as_standard_layout()
        .to_owned()
}

fn zip_points(name: &str, x: &Matrix, y: &Matrix) -> Result<Vec<Point>> {
    if x.len() != y.len() {
        return Err(Error::new(format!("{name}: X and Y must be the same size")));
    }
    Ok(flat(x).into_iter().zip(flat(y)).map(|(a, b)| [a, b]).collect())
}

fn matrix_points(name: &str, p: &Matrix) -> Result<Vec<Point>> {
    if p.ncols() != 2 {
        return Err(Error::new(format!(
            "{name}: only 2-D point sets (N x 2 matrices) are supported"
        )));
    }
    Ok(p.rows().into_iter().map(|r| [r[0], r[1]]).collect())
}

fn check_finite(name: &str, pts: &[Point]) -> Result<()> {
    if pts.iter().any(|p| !p[0].is_finite() || !p[1].is_finite()) {
        return Err(Error::new(format!("{name}: points must be finite")));
    }
    Ok(())
}

/// Lexicographically sorted indices with exact duplicates removed (the first
/// occurrence is kept), and the representative of every input index.
fn unique_sorted(pts: &[Point]) -> (Vec<usize>, Vec<usize>) {
    let mut order: Vec<usize> = (0..pts.len()).collect();
    order.sort_by(|&i, &j| {
        pts[i][0]
            .total_cmp(&pts[j][0])
            .then(pts[i][1].total_cmp(&pts[j][1]))
    });
    let mut unique = Vec::with_capacity(order.len());
    let mut rep = vec![0; pts.len()];
    for &i in &order {
        match unique.last() {
            Some(&u) if pts[u] == pts[i] => rep[i] = u,
            _ => {
                unique.push(i);
                rep[i] = i;
            }
        }
    }
    (unique, rep)
}

fn index_arg(name: &str, v: f64, n: usize) -> Result<usize> {
    if v.fract() != 0.0 || v < 1.0 || v > n as f64 {
        return Err(Error::new(format!("{name}: index {v} out of bound; value must be in 1..{n}")));
    }
    Ok(v as usize - 1)
}

fn triangles_arg(name: &str, tri: &Matrix, n: usize) -> Result<Vec<[usize; 3]>> {
    if tri.ncols() != 3 && !tri.is_empty() {
        return Err(Error::new(format!("{name}: TRI must be an M x 3 matrix")));
    }
    tri.rows()
        .into_iter()
        .map(|r| {
            Ok([
                index_arg(name, r[0], n)?,
                index_arg(name, r[1], n)?,
                index_arg(name, r[2], n)?,
            ])
        })
        .collect()
}

fn shoelace(pts: &[Point], ring: &[usize]) -> f64 {
    let mut s = 0.0;
    for w in ring.windows(2) {
        let (a, b) = (pts[w[0]], pts[w[1]]);
        s += a[0] * b[1] - b[0] * a[1];
    }
    s / 2.0
}

// ---------------------------------------------------------------------------
// Convex hull
// ---------------------------------------------------------------------------

/// Convex hull of a planar point set (Andrew's monotone chain with exact
/// orientation tests).
///
/// Returns 0-based indices of the hull vertices in counter-clockwise order,
/// starting at the lexicographically smallest point (minimum `x`, then
/// minimum `y`) and closed by repeating that first index at the end. Points
/// lying in the interior of hull edges are omitted, and duplicated points are
/// represented by their first occurrence. Errors when the points are all
/// collinear or fewer than three distinct points are given.
pub fn convex_hull(points: &[Point]) -> Result<Vec<usize>> {
    check_finite("convhull", points)?;
    let (u, _) = unique_sorted(points);
    let mut lower: Vec<usize> = Vec::new();
    for &i in &u {
        while lower.len() >= 2
            && orient2d(points[lower[lower.len() - 2]], points[lower[lower.len() - 1]], points[i]) <= 0.0
        {
            lower.pop();
        }
        lower.push(i);
    }
    let mut upper: Vec<usize> = Vec::new();
    for &i in u.iter().rev() {
        while upper.len() >= 2
            && orient2d(points[upper[upper.len() - 2]], points[upper[upper.len() - 1]], points[i]) <= 0.0
        {
            upper.pop();
        }
        upper.push(i);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    if lower.len() < 3 {
        return Err(Error::new(
            "convhull: unable to compute the hull of fewer than 3 non-collinear points",
        ));
    }
    lower.push(lower[0]);
    Ok(lower)
}

/// Octave `[H, V] = convhull(x, y)`: the closed counter-clockwise hull index
/// column vector `H` (1-based, first index repeated at the end) and the
/// enclosed area `V`. See [`convex_hull`].
pub fn convhull(x: &Matrix, y: &Matrix) -> Result<(Matrix, f64)> {
    let pts = zip_points("convhull", x, y)?;
    let hull = convex_hull(&pts)?;
    let area = shoelace(&pts, &hull);
    Ok((column(hull.iter().map(|&i| (i + 1) as f64).collect()), area))
}

/// Octave `[H, V] = convhulln(P)` for an `N x 2` point matrix: the hull facets
/// as a `K x 2` matrix of 1-based edge endpoints (each row an edge traversed
/// counter-clockwise) and the enclosed area `V`.
pub fn convhulln(p: &Matrix) -> Result<(Matrix, f64)> {
    let pts = matrix_points("convhulln", p)?;
    let hull = convex_hull(&pts)?;
    let area = shoelace(&pts, &hull);
    let k = hull.len() - 1;
    let mut facets = Matrix::zeros((k, 2));
    for e in 0..k {
        facets[[e, 0]] = (hull[e] + 1) as f64;
        facets[[e, 1]] = (hull[e + 1] + 1) as f64;
    }
    Ok((facets, area))
}

// ---------------------------------------------------------------------------
// Delaunay triangulation
// ---------------------------------------------------------------------------

/// A planar Delaunay triangulation.
///
/// Every triangle is counter-clockwise and its circumcircle contains no input
/// point strictly inside (the empty-circumcircle property). For cocircular
/// point configurations any of the valid Delaunay triangulations may be
/// returned. Exact duplicates are triangulated once, through their first
/// occurrence.
#[derive(Debug, Clone)]
pub struct Delaunay {
    /// The input points.
    pub points: Vec<Point>,
    /// Counter-clockwise triangles as 0-based indices into `points`.
    pub triangles: Vec<[usize; 3]>,
    /// For each input point, the index of the point that represents it in the
    /// triangulation (itself unless it duplicates an earlier point).
    pub representative: Vec<usize>,
}

impl Delaunay {
    /// Maps each directed edge `(u, v)` to the triangle containing it in
    /// counter-clockwise order.
    pub fn edge_map(&self) -> HashMap<(usize, usize), usize> {
        let mut edges = HashMap::with_capacity(self.triangles.len() * 3);
        for (t, tri) in self.triangles.iter().enumerate() {
            for k in 0..3 {
                edges.insert((tri[k], tri[(k + 1) % 3]), t);
            }
        }
        edges
    }
}

struct Builder<'a> {
    p: &'a [Point],
    tris: Vec<[usize; 3]>,
    edges: HashMap<(usize, usize), usize>,
}

impl Builder<'_> {
    fn add(&mut self, t: [usize; 3]) {
        let id = self.tris.len();
        self.tris.push(t);
        for k in 0..3 {
            self.edges.insert((t[k], t[(k + 1) % 3]), id);
        }
    }

    fn set(&mut self, id: usize, t: [usize; 3]) {
        let old = self.tris[id];
        for k in 0..3 {
            let key = (old[k], old[(k + 1) % 3]);
            if self.edges.get(&key) == Some(&id) {
                self.edges.remove(&key);
            }
        }
        self.tris[id] = t;
        for k in 0..3 {
            self.edges.insert((t[k], t[(k + 1) % 3]), id);
        }
    }

    fn third(t: [usize; 3], a: usize, b: usize) -> usize {
        (0..3)
            .find(|&k| t[k] == a && t[(k + 1) % 3] == b)
            .map(|k| t[(k + 2) % 3])
            .expect("edge belongs to triangle")
    }

    /// Lawson flips until every queued edge is locally Delaunay.
    fn legalize(&mut self, mut stack: Vec<(usize, usize)>) {
        while let Some((a, b)) = stack.pop() {
            let (Some(&t1), Some(&t2)) = (self.edges.get(&(a, b)), self.edges.get(&(b, a))) else {
                continue;
            };
            let c = Self::third(self.tris[t1], a, b);
            let d = Self::third(self.tris[t2], b, a);
            if incircle(self.p[a], self.p[b], self.p[c], self.p[d]) > 0.0 {
                self.set(t1, [a, d, c]);
                self.set(t2, [d, b, c]);
                stack.extend([(a, d), (d, b), (b, c), (c, a)]);
            }
        }
    }
}

/// Computes the Delaunay triangulation of a planar point set.
///
/// Points are inserted in lexicographic order, so each new point lies outside
/// the current convex hull and is joined to every hull edge visible from it;
/// Lawson edge flips then restore the empty-circumcircle property. Orientation
/// and in-circle decisions are exact, so nearly collinear or cocircular inputs
/// are handled robustly. Errors when fewer than three distinct points are given
/// or all points are collinear.
pub fn delaunay_triangulation(points: &[Point]) -> Result<Delaunay> {
    check_finite("delaunay", points)?;
    let (u, rep) = unique_sorted(points);
    let degenerate = || {
        Error::new("delaunay: unable to triangulate fewer than 3 non-collinear points")
    };
    if u.len() < 3 {
        return Err(degenerate());
    }
    let p = points;
    let mut k = 2;
    while k < u.len() && orient2d(p[u[0]], p[u[1]], p[u[k]]) == 0.0 {
        k += 1;
    }
    if k == u.len() {
        return Err(degenerate());
    }
    let mut b = Builder { p, tris: Vec::new(), edges: HashMap::new() };
    let q = u[k];
    let mut hull: Vec<usize>;
    let mut stack = Vec::new();
    if orient2d(p[u[0]], p[u[k - 1]], p[q]) > 0.0 {
        for i in 0..k - 1 {
            b.add([u[i], u[i + 1], q]);
            stack.push((u[i], u[i + 1]));
        }
        hull = u[..k].to_vec();
    } else {
        for i in 0..k - 1 {
            b.add([u[i + 1], u[i], q]);
            stack.push((u[i + 1], u[i]));
        }
        hull = u[..k].iter().rev().copied().collect();
    }
    hull.push(q);
    b.legalize(stack);

    for &q in &u[k + 1..] {
        let h = hull.len();
        let visible: Vec<bool> = (0..h)
            .map(|i| orient2d(p[hull[i]], p[hull[(i + 1) % h]], p[q]) < 0.0)
            .collect();
        let start = (0..h)
            .find(|&i| visible[i] && !visible[(i + h - 1) % h])
            .expect("a point outside the hull sees a hull edge");
        let mut count = 0;
        let mut stack = Vec::new();
        while visible[(start + count) % h] {
            let a = hull[(start + count) % h];
            let c = hull[(start + count + 1) % h];
            b.add([c, a, q]);
            stack.push((c, a));
            count += 1;
        }
        let rotated: Vec<usize> = hull[start..].iter().chain(&hull[..start]).copied().collect();
        let mut next = vec![rotated[0], q];
        next.extend_from_slice(&rotated[count..]);
        hull = next;
        b.legalize(stack);
    }
    Ok(Delaunay { points: points.to_vec(), triangles: b.tris, representative: rep })
}

fn triangles_matrix(tris: &[[usize; 3]]) -> Matrix {
    let mut m = Matrix::zeros((tris.len(), 3));
    for (r, t) in tris.iter().enumerate() {
        for c in 0..3 {
            m[[r, c]] = (t[c] + 1) as f64;
        }
    }
    m
}

/// Octave `T = delaunay(x, y)`: an `M x 3` matrix of 1-based point indices,
/// one counter-clockwise triangle per row, whose circumcircles contain no
/// other input point. See [`delaunay_triangulation`].
pub fn delaunay(x: &Matrix, y: &Matrix) -> Result<Matrix> {
    let pts = zip_points("delaunay", x, y)?;
    Ok(triangles_matrix(&delaunay_triangulation(&pts)?.triangles))
}

/// Octave `T = delaunayn(P)` for an `N x 2` point matrix; identical to
/// [`delaunay`] on the columns of `P`.
pub fn delaunayn(p: &Matrix) -> Result<Matrix> {
    let pts = matrix_points("delaunayn", p)?;
    Ok(triangles_matrix(&delaunay_triangulation(&pts)?.triangles))
}

// ---------------------------------------------------------------------------
// Voronoi diagrams
// ---------------------------------------------------------------------------

fn bounding_box(pts: &[Point]) -> (Point, Point) {
    let mut lo = [f64::INFINITY; 2];
    let mut hi = [f64::NEG_INFINITY; 2];
    for p in pts {
        for k in 0..2 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    (lo, hi)
}

/// Octave `[vx, vy] = voronoi(x, y)`: the edges of the Voronoi diagram, the
/// dual of the Delaunay triangulation. Each Voronoi vertex is the circumcenter
/// of a Delaunay triangle; every interior Delaunay edge yields the segment
/// joining its two triangles' circumcenters. Row 1 of `vx`/`vy` holds the
/// start and row 2 the end coordinates of each edge (`2 x E`).
///
/// Unbounded edges (dual to convex-hull edges) are truncated: they start at
/// the circumcenter and run perpendicular to the hull edge, outward, to a
/// point well outside the bounding box of the input (twice its diagonal plus
/// the circumcenter's distance from the box center). Zero-length edges from
/// cocircular points are dropped.
pub fn voronoi(x: &Matrix, y: &Matrix) -> Result<(Matrix, Matrix)> {
    let pts = zip_points("voronoi", x, y)?;
    let tri = delaunay_triangulation(&pts)?;
    let (lo, hi) = bounding_box(&pts);
    let center = [(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0];
    let diag = ((hi[0] - lo[0]).powi(2) + (hi[1] - lo[1]).powi(2)).sqrt();
    let tiny = 1e-12 * diag;
    let cc: Vec<Point> = tri
        .triangles
        .iter()
        .map(|t| circumcenter(pts[t[0]], pts[t[1]], pts[t[2]]))
        .collect();
    let edges = tri.edge_map();
    let mut segs: Vec<(Point, Point)> = Vec::new();
    for (t, tr) in tri.triangles.iter().enumerate() {
        for k in 0..3 {
            let (a, b) = (tr[k], tr[(k + 1) % 3]);
            match edges.get(&(b, a)) {
                Some(&t2) if t < t2 => {
                    let (p, q) = (cc[t], cc[t2]);
                    if ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2)).sqrt() > tiny {
                        segs.push((p, q));
                    }
                }
                Some(_) => {}
                None => {
                    let (dx, dy) = (pts[b][0] - pts[a][0], pts[b][1] - pts[a][1]);
                    let len = (dx * dx + dy * dy).sqrt();
                    let (nx, ny) = (dy / len, -dx / len);
                    let p = cc[t];
                    let reach =
                        ((p[0] - center[0]).powi(2) + (p[1] - center[1]).powi(2)).sqrt() + 2.0 * diag;
                    segs.push((p, [p[0] + nx * reach, p[1] + ny * reach]));
                }
            }
        }
    }
    let mut vx = Matrix::zeros((2, segs.len()));
    let mut vy = Matrix::zeros((2, segs.len()));
    for (e, (p, q)) in segs.iter().enumerate() {
        vx[[0, e]] = p[0];
        vx[[1, e]] = q[0];
        vy[[0, e]] = p[1];
        vy[[1, e]] = q[1];
    }
    Ok((vx, vy))
}

/// Voronoi cells in the style of Octave `[C, F] = voronoin(P)` for 2-D input.
///
/// Returns the Voronoi vertices and, for each input point, the 0-based
/// vertex indices of its cell in counter-clockwise order. Vertex 0 is
/// `[Inf, Inf]` and appears in every unbounded cell (sites on the convex hull),
/// as in Octave; the remaining vertices are the circumcenters of the Delaunay
/// triangles (vertex `t + 1` for triangle `t`; cocircular duplicates are not
/// merged). Duplicate input points share the cell of their first occurrence.
pub fn voronoin(points: &[Point]) -> Result<(Vec<Point>, Vec<Vec<usize>>)> {
    let tri = delaunay_triangulation(points)?;
    let mut vertices = vec![[f64::INFINITY, f64::INFINITY]];
    vertices.extend(
        tri.triangles
            .iter()
            .map(|t| circumcenter(points[t[0]], points[t[1]], points[t[2]])),
    );
    let edges = tri.edge_map();
    let mut incident = vec![None; points.len()];
    for (t, tr) in tri.triangles.iter().enumerate() {
        for &v in tr {
            incident[v].get_or_insert(t);
        }
    }
    let rotate = |t: usize, v: usize| -> (usize, usize) {
        let tr = tri.triangles[t];
        let k = (0..3).find(|&k| tr[k] == v).expect("vertex in triangle");
        (tr[(k + 1) % 3], tr[(k + 2) % 3])
    };
    let mut cells = vec![Vec::new(); points.len()];
    for v in 0..points.len() {
        let Some(t0) = incident[v] else { continue };
        // Walk clockwise to the first triangle (hull sites) or back to t0.
        let mut first = t0;
        let mut bounded = false;
        loop {
            let (a, _) = rotate(first, v);
            match edges.get(&(a, v)) {
                Some(&prev) if prev == t0 => {
                    bounded = true;
                    break;
                }
                Some(&prev) => first = prev,
                None => break,
            }
        }
        let mut cell = Vec::new();
        if !bounded {
            cell.push(0);
        }
        let mut t = first;
        loop {
            cell.push(t + 1);
            let (_, b) = rotate(t, v);
            match edges.get(&(v, b)) {
                Some(&next) if next != first => t = next,
                _ => break,
            }
        }
        cells[v] = cell;
    }
    for v in 0..points.len() {
        let r = tri.representative[v];
        if r != v {
            cells[v] = cells[r].clone();
        }
    }
    Ok((vertices, cells))
}

// ---------------------------------------------------------------------------
// Point location
// ---------------------------------------------------------------------------

const BARY_TOL: f64 = 1e-12;

fn barycentric(a: Point, b: Point, c: Point, p: Point) -> Option<[f64; 3]> {
    let (v0, v1, v2) = ([b[0] - a[0], b[1] - a[1]], [c[0] - a[0], c[1] - a[1]], [p[0] - a[0], p[1] - a[1]]);
    let det = v0[0] * v1[1] - v1[0] * v0[1];
    if det == 0.0 || !det.is_finite() {
        return None;
    }
    let l1 = (v2[0] * v1[1] - v1[0] * v2[1]) / det;
    let l2 = (v0[0] * v2[1] - v2[0] * v0[1]) / det;
    (l1 >= -BARY_TOL && l2 >= -BARY_TOL && l1 + l2 <= 1.0 + BARY_TOL).then(|| [1.0 - l1 - l2, l1, l2])
}

/// Bucket grid accelerating triangle lookup.
struct Locator<'a> {
    pts: &'a [Point],
    tris: &'a [[usize; 3]],
    lo: Point,
    hi: Point,
    width: Point,
    n: usize,
    buckets: Vec<Vec<usize>>,
}

impl<'a> Locator<'a> {
    fn new(pts: &'a [Point], tris: &'a [[usize; 3]]) -> Self {
        let used: Vec<Point> = tris.iter().flat_map(|t| t.iter().map(|&i| pts[i])).collect();
        let (mut lo, mut hi) = bounding_box(&used);
        let span = (hi[0] - lo[0]).abs() + (hi[1] - lo[1]).abs();
        let pad = 1e-9 * span + f64::MIN_POSITIVE;
        for k in 0..2 {
            lo[k] -= pad;
            hi[k] += pad;
        }
        let n = ((tris.len() as f64).sqrt().ceil() as usize).clamp(1, 512);
        let width = [(hi[0] - lo[0]) / n as f64, (hi[1] - lo[1]) / n as f64];
        let mut loc = Locator { pts, tris, lo, hi, width, n, buckets: vec![Vec::new(); n * n] };
        if tris.is_empty() || !span.is_finite() {
            loc.buckets.clear();
            return loc;
        }
        for (t, tr) in tris.iter().enumerate() {
            let (tlo, thi) = bounding_box(&[pts[tr[0]], pts[tr[1]], pts[tr[2]]]);
            let (i0, j0) = loc.cell([tlo[0] - pad, tlo[1] - pad]);
            let (i1, j1) = loc.cell([thi[0] + pad, thi[1] + pad]);
            for i in i0..=i1 {
                for j in j0..=j1 {
                    loc.buckets[i * n + j].push(t);
                }
            }
        }
        loc
    }

    fn cell(&self, p: Point) -> (usize, usize) {
        let f = |k: usize| {
            let v = ((p[k] - self.lo[k]) / self.width[k]).floor();
            if v.is_finite() { (v.max(0.0) as usize).min(self.n - 1) } else { 0 }
        };
        (f(0), f(1))
    }

    fn locate(&self, p: Point) -> Option<(usize, [f64; 3])> {
        if self.buckets.is_empty()
            || !(p[0] >= self.lo[0] && p[0] <= self.hi[0] && p[1] >= self.lo[1] && p[1] <= self.hi[1])
        {
            return None;
        }
        let (i, j) = self.cell(p);
        self.buckets[i * self.n + j].iter().find_map(|&t| {
            let tr = self.tris[t];
            barycentric(self.pts[tr[0]], self.pts[tr[1]], self.pts[tr[2]], p).map(|w| (t, w))
        })
    }
}

/// Locates query points in a triangulation.
///
/// For each query point returns the 0-based index of the first triangle (in
/// row order) that contains it, together with its barycentric coordinates
/// relative to that triangle's vertices, or `None` when the point lies
/// outside every triangle. Points on shared edges or within a relative
/// tolerance of `1e-12` in barycentric coordinates count as inside.
pub fn locate_points(
    points: &[Point],
    triangles: &[[usize; 3]],
    queries: &[Point],
) -> Vec<Option<(usize, [f64; 3])>> {
    let loc = Locator::new(points, triangles);
    queries.iter().map(|&q| loc.locate(q)).collect()
}

/// Octave `idx = tsearch(x, y, tri, xi, yi)`: the 1-based index of the
/// triangle of `tri` enclosing each query point (`NaN` outside), shaped like
/// `xi`. See [`locate_points`].
pub fn tsearch(x: &Matrix, y: &Matrix, tri: &Matrix, xi: &Matrix, yi: &Matrix) -> Result<Matrix> {
    let pts = zip_points("tsearch", x, y)?;
    let tris = triangles_arg("tsearch", tri, pts.len())?;
    let queries = zip_points("tsearch", xi, yi)?;
    let found = locate_points(&pts, &tris, &queries);
    let values = found.iter().map(|f| f.map_or(f64::NAN, |(t, _)| (t + 1) as f64)).collect();
    Ok(shaped_like(xi.dim(), values))
}

/// Octave `[idx, p] = tsearchn(x, tri, xi)` for 2-D points (`x` is `N x 2`,
/// `xi` is `Q x 2`): column vector of enclosing triangle indices (1-based,
/// `NaN` outside) and the `Q x 3` barycentric coordinates of each query point
/// with respect to the vertices of its triangle (`NaN` rows outside).
pub fn tsearchn(x: &Matrix, tri: &Matrix, xi: &Matrix) -> Result<(Matrix, Matrix)> {
    let pts = matrix_points("tsearchn", x)?;
    let tris = triangles_arg("tsearchn", tri, pts.len())?;
    let queries = matrix_points("tsearchn", xi)?;
    let found = locate_points(&pts, &tris, &queries);
    let mut idx = Matrix::from_elem((queries.len(), 1), f64::NAN);
    let mut bary = Matrix::from_elem((queries.len(), 3), f64::NAN);
    for (q, f) in found.iter().enumerate() {
        if let Some((t, w)) = f {
            idx[[q, 0]] = (t + 1) as f64;
            for k in 0..3 {
                bary[[q, k]] = w[k];
            }
        }
    }
    Ok((idx, bary))
}

// ---------------------------------------------------------------------------
// Nearest-point search
// ---------------------------------------------------------------------------

/// Nearest data point (Euclidean distance) to each query point, in any
/// dimension: rows of `x` are data points and rows of `xi` are queries.
/// Returns 0-based indices (the first point wins ties) and distances.
pub fn nearest_points(x: &Matrix, xi: &Matrix) -> Result<Vec<(usize, f64)>> {
    if x.ncols() != xi.ncols() {
        return Err(Error::new("dsearchn: dimensionality of X and XI must match"));
    }
    if x.nrows() == 0 {
        return Err(Error::new("dsearchn: X must contain at least one point"));
    }
    Ok(xi
        .rows()
        .into_iter()
        .map(|q| {
            let mut best = (0, f64::INFINITY);
            for (i, r) in x.rows().into_iter().enumerate() {
                let d: f64 = r.iter().zip(q.iter()).map(|(a, b)| (a - b) * (a - b)).sum();
                if d < best.1 {
                    best = (i, d);
                }
            }
            (best.0, best.1.sqrt())
        })
        .collect())
}

/// Octave `[idx, d] = dsearchn(x, [tri,] xi[, outval])`: column vectors of the
/// 1-based index of the data point nearest each query point and the distance
/// to it. `tri` is ignored unless `outval` is given, in which case 2-D query
/// points outside every triangle of `tri` get index `outval` (and distance
/// `outval`).
pub fn dsearchn(x: &Matrix, tri: Option<&Matrix>, xi: &Matrix, outval: Option<f64>) -> Result<(Matrix, Matrix)> {
    let near = nearest_points(x, xi)?;
    let mut idx: Vec<f64> = near.iter().map(|&(i, _)| (i + 1) as f64).collect();
    let mut dist: Vec<f64> = near.iter().map(|&(_, d)| d).collect();
    if let (Some(tri), Some(out)) = (tri, outval) {
        let pts = matrix_points("dsearchn", x)?;
        let tris = triangles_arg("dsearchn", tri, pts.len())?;
        let queries = matrix_points("dsearchn", xi)?;
        for (q, f) in locate_points(&pts, &tris, &queries).iter().enumerate() {
            if f.is_none() {
                idx[q] = out;
                dist[q] = out;
            }
        }
    }
    Ok((column(idx), column(dist)))
}

/// Octave `idx = dsearch(x, y, tri, xi, yi)`: 1-based index of the data point
/// `(x, y)` closest to each query point `(xi, yi)` as a column vector. `tri`
/// is accepted for compatibility and ignored.
pub fn dsearch(x: &Matrix, y: &Matrix, xi: &Matrix, yi: &Matrix) -> Result<Matrix> {
    let data = points_matrix(&zip_points("dsearch", x, y)?);
    let queries = points_matrix(&zip_points("dsearch", xi, yi)?);
    Ok(dsearchn(&data, None, &queries, None)?.0)
}

fn points_matrix(pts: &[Point]) -> Matrix {
    let mut m = Matrix::zeros((pts.len(), 2));
    for (i, p) in pts.iter().enumerate() {
        m[[i, 0]] = p[0];
        m[[i, 1]] = p[1];
    }
    m
}

// ---------------------------------------------------------------------------
// Scattered-data interpolation
// ---------------------------------------------------------------------------

/// Expands griddata query coordinates as Octave does: vectors `xi` and `yi`
/// of different shapes define a grid (`[XI, YI] = meshgrid(xi, yi)`);
/// otherwise they must have the same size.
pub fn griddata_queries(xi: &Matrix, yi: &Matrix) -> Result<(Matrix, Matrix)> {
    let is_vec = |m: &Matrix| m.nrows() == 1 || m.ncols() == 1;
    if xi.dim() == yi.dim() {
        return Ok((xi.clone(), yi.clone()));
    }
    if is_vec(xi) && is_vec(yi) {
        let (xs, ys) = (flat(xi), flat(yi));
        let gx = Matrix::from_shape_fn((ys.len(), xs.len()), |(_, j)| xs[j]);
        let gy = Matrix::from_shape_fn((ys.len(), xs.len()), |(i, _)| ys[i]);
        return Ok((gx, gy));
    }
    Err(Error::new("griddata: XI and YI must be vectors or matrices of same size"))
}

/// Interpolates scattered data `z = f(x, y)` at query points.
///
/// `method` is `"linear"` (piecewise-linear interpolation over the Delaunay
/// triangulation of the data, using barycentric weights; reproduces linear
/// functions exactly up to rounding) or `"nearest"` (value of the nearest
/// data point). Query points outside the convex hull of the data yield `NaN`
/// for both methods. Values at duplicated data points are averaged. Query
/// grids follow [`griddata_queries`]; the result is shaped like the expanded
/// `xi`.
pub fn griddata(x: &Matrix, y: &Matrix, z: &Matrix, xi: &Matrix, yi: &Matrix, method: &str) -> Result<Matrix> {
    let pts = zip_points("griddata", x, y)?;
    if z.len() != pts.len() {
        return Err(Error::new("griddata: X, Y, and Z must be vectors of the same length"));
    }
    let nearest = match method.to_ascii_lowercase().as_str() {
        "linear" => false,
        "nearest" => true,
        other => return Err(Error::new(format!("griddata: unknown interpolation METHOD: '{other}'"))),
    };
    let (gx, gy) = griddata_queries(xi, yi)?;
    let tri = delaunay_triangulation(&pts)?;
    let zs = flat(z);
    let mut sum = vec![0.0; pts.len()];
    let mut count = vec![0usize; pts.len()];
    for (i, &v) in zs.iter().enumerate() {
        sum[tri.representative[i]] += v;
        count[tri.representative[i]] += 1;
    }
    let value = |i: usize| sum[i] / count[i] as f64;
    let queries = zip_points("griddata", &gx, &gy)?;
    let found = locate_points(&pts, &tri.triangles, &queries);
    let data_ids: Vec<usize> = (0..pts.len()).filter(|&i| tri.representative[i] == i).collect();
    let out = queries
        .iter()
        .zip(found)
        .map(|(q, f)| match f {
            None => f64::NAN,
            Some((t, w)) if !nearest => {
                let tr = tri.triangles[t];
                w[0] * value(tr[0]) + w[1] * value(tr[1]) + w[2] * value(tr[2])
            }
            Some(_) => {
                let mut best = (data_ids[0], f64::INFINITY);
                for &i in &data_ids {
                    let d = (pts[i][0] - q[0]).powi(2) + (pts[i][1] - q[1]).powi(2);
                    if d < best.1 {
                        best = (i, d);
                    }
                }
                value(best.0)
            }
        })
        .collect();
    Ok(shaped_like(gx.dim(), out))
}

// ---------------------------------------------------------------------------
// Point in polygon
// ---------------------------------------------------------------------------

/// Octave `[in, on] = inpolygon(x, y, xv, yv)`: tests each point `(x, y)`
/// against the polygon with vertices `(xv, yv)` (implicitly closed, any
/// orientation, may be self-intersecting; even-odd rule). `in` is 1 for points
/// strictly inside or on the boundary, `on` is 1 for points exactly on an
/// edge (exact orientation test). Both outputs are shaped like `x`.
pub fn inpolygon(x: &Matrix, y: &Matrix, xv: &Matrix, yv: &Matrix) -> Result<(Matrix, Matrix)> {
    if x.dim() != y.dim() {
        return Err(Error::new("inpolygon: X and Y must be the same size"));
    }
    let poly = zip_points("inpolygon", xv, yv)?;
    let pts = zip_points("inpolygon", x, y)?;
    let n = poly.len();
    let mut ins = Vec::with_capacity(pts.len());
    let mut ons = Vec::with_capacity(pts.len());
    for &p in &pts {
        let mut inside = false;
        let mut on = false;
        for i in 0..n {
            let (a, b) = (poly[i], poly[(i + 1) % n]);
            let o = orient2d(a, b, p);
            if o == 0.0
                && p[0] >= a[0].min(b[0])
                && p[0] <= a[0].max(b[0])
                && p[1] >= a[1].min(b[1])
                && p[1] <= a[1].max(b[1])
            {
                on = true;
            }
            if (a[1] <= p[1] && p[1] < b[1] && o > 0.0) || (b[1] <= p[1] && p[1] < a[1] && o < 0.0) {
                inside = !inside;
            }
        }
        ins.push(f64::from(u8::from(inside || on)));
        ons.push(f64::from(u8::from(on)));
    }
    Ok((shaped_like(x.dim(), ins), shaped_like(x.dim(), ons)))
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

fn text_arg(m: &Matrix) -> Option<String> {
    flat(m)
        .into_iter()
        .map(|v| (v.fract() == 0.0 && v >= 0.0 && v <= u32::MAX as f64).then(|| char::from_u32(v as u32)).flatten())
        .collect()
}

/// Name-based dispatch for this module's builtins; `Ok(None)` when `name` is not handled.
pub fn dispatch(name: &str, args: &[Matrix], nargout: usize) -> Result<Option<Vec<Matrix>>> {
    let max_out = match name {
        "convhull" | "convhulln" | "voronoi" | "tsearchn" | "dsearchn" | "inpolygon" => 2,
        "griddata" => 3,
        "delaunay" | "delaunayn" | "tsearch" | "dsearch" => 1,
        _ => return Ok(None),
    };
    if nargout > max_out {
        return Err(Error::new(format!("{name}: function called with too many outputs")));
    }
    let invalid = || Error::new(format!("Invalid call to {name}"));
    let scalar = |v: f64| Matrix::from_elem((1, 1), v);
    let out = match (name, args) {
        ("convhull", [p]) => {
            let pts = matrix_points(name, p)?;
            let (x, y): (Vec<f64>, Vec<f64>) = pts.iter().map(|p| (p[0], p[1])).unzip();
            let (h, v) = convhull(&column(x), &column(y))?;
            vec![h, scalar(v)]
        }
        ("convhull", [x, y]) => {
            let (h, v) = convhull(x, y)?;
            vec![h, scalar(v)]
        }
        ("convhulln", [p]) => {
            let (h, v) = convhulln(p)?;
            vec![h, scalar(v)]
        }
        ("delaunay", [p]) => vec![delaunayn(p)?],
        ("delaunay", [x, y]) => vec![delaunay(x, y)?],
        ("delaunayn", [p]) => vec![delaunayn(p)?],
        ("voronoi", [x, y]) => {
            let (vx, vy) = voronoi(x, y)?;
            vec![vx, vy]
        }
        ("tsearch", [x, y, tri, xi, yi]) => vec![tsearch(x, y, tri, xi, yi)?],
        ("tsearchn", [x, tri, xi]) => {
            let (i, p) = tsearchn(x, tri, xi)?;
            vec![i, p]
        }
        ("dsearch", [x, y, _tri, xi, yi]) | ("dsearch", [x, y, _tri, xi, yi, _]) => {
            vec![dsearch(x, y, xi, yi)?]
        }
        ("dsearchn", [x, xi]) | ("dsearchn", [x, _, xi]) => {
            let (i, d) = dsearchn(x, None, xi, None)?;
            vec![i, d]
        }
        ("dsearchn", [x, tri, xi, outval]) => {
            let out = crate::as_scalar(outval)?;
            let (i, d) = dsearchn(x, Some(tri), xi, Some(out))?;
            vec![i, d]
        }
        ("griddata", [x, y, z, xi, yi, rest @ ..]) if rest.len() <= 1 => {
            let method = match rest.first() {
                Some(m) => text_arg(m).ok_or_else(|| Error::new("griddata: METHOD must be a string"))?,
                None => "linear".to_string(),
            };
            let zi = griddata(x, y, z, xi, yi, &method)?;
            if nargout >= 2 {
                let (gx, gy) = griddata_queries(xi, yi)?;
                vec![gx, gy, zi]
            } else {
                vec![zi]
            }
        }
        ("inpolygon", [x, y, xv, yv]) => {
            let (i, o) = inpolygon(x, y, xv, yv)?;
            vec![i, o]
        }
        _ => return Err(invalid()),
    };
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn m(rows: usize, cols: usize, v: &[f64]) -> Matrix {
        Matrix::from_shape_vec((rows, cols), v.to_vec()).unwrap()
    }

    fn row(v: &[f64]) -> Matrix {
        m(1, v.len(), v)
    }

    fn random_points(n: usize, seed: u64) -> Vec<Point> {
        let mut s = seed;
        let mut next = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        (0..n).map(|_| [next(), next()]).collect()
    }

    fn tri_area(p: &[Point], t: [usize; 3]) -> f64 {
        let (a, b, c) = (p[t[0]], p[t[1]], p[t[2]]);
        ((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])) / 2.0
    }

    #[test]
    fn unit_square_hull() {
        let x = row(&[0.0, 1.0, 1.0, 0.0, 0.5, 0.5]);
        let y = row(&[0.0, 0.0, 1.0, 1.0, 0.5, 0.0]);
        let out = dispatch("convhull", &[x, y], 2).unwrap().unwrap();
        assert_eq!(out[0], m(5, 1, &[1.0, 2.0, 3.0, 4.0, 1.0]));
        assert_eq!(out[1][[0, 0]], 1.0);
        let (facets, _) = convhulln(&m(4, 2, &[0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0])).unwrap();
        assert_eq!(facets.nrows(), 4);
        assert!(convhull(&row(&[0.0, 1.0, 2.0]), &row(&[0.0, 1.0, 2.0])).is_err());
    }

    #[test]
    fn delaunay_square_has_two_triangles() {
        let t = delaunay(&row(&[0.0, 1.0, 1.0, 0.0]), &row(&[0.0, 0.0, 1.0, 1.0])).unwrap();
        assert_eq!(t.dim(), (2, 3));
        let pts = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let area: f64 = t
            .rows()
            .into_iter()
            .map(|r| tri_area(&pts, [r[0] as usize - 1, r[1] as usize - 1, r[2] as usize - 1]))
            .sum();
        assert!((area - 1.0).abs() < 1e-15);
        assert!(delaunay(&row(&[0.0, 1.0, 2.0, 1.0]), &row(&[0.0, 1.0, 2.0, 1.0])).is_err());
    }

    #[test]
    fn delaunay_random_and_grid_points_are_delaunay() {
        let mut grid = Vec::new();
        for i in 0..6 {
            for j in 0..5 {
                grid.push([i as f64 * 0.1, j as f64 * 0.1]);
            }
        }
        grid.push([0.0, 0.0]);
        for pts in [random_points(300, 7), grid] {
            let d = delaunay_triangulation(&pts).unwrap();
            let hull = convex_hull(&pts).unwrap();
            let hull_area = shoelace(&pts, &hull);
            let mut area = 0.0;
            for &t in &d.triangles {
                let a = tri_area(&pts, t);
                assert!(a > 0.0);
                area += a;
                for (i, &p) in pts.iter().enumerate() {
                    if !t.contains(&d.representative[i]) {
                        assert!(incircle(pts[t[0]], pts[t[1]], pts[t[2]], p) <= 0.0);
                    }
                }
            }
            assert!((area - hull_area).abs() < 1e-12);
        }
    }

    #[test]
    fn locating_and_nearest_search() {
        let x = row(&[0.0, 1.0, 1.0, 0.0]);
        let y = row(&[0.0, 0.0, 1.0, 1.0]);
        let tri = m(2, 3, &[1.0, 2.0, 3.0, 1.0, 3.0, 4.0]);
        let idx = tsearch(&x, &y, &tri, &row(&[0.75, 0.25, 2.0]), &row(&[0.25, 0.75, 0.5])).unwrap();
        assert_eq!(idx[[0, 0]], 1.0);
        assert_eq!(idx[[0, 1]], 2.0);
        assert!(idx[[0, 2]].is_nan());
        let p = m(4, 2, &[0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0]);
        let (i, b) = tsearchn(&p, &tri, &m(1, 2, &[0.5, 0.25])).unwrap();
        assert_eq!(i[[0, 0]], 1.0);
        assert!((b[[0, 0]] - 0.5).abs() < 1e-15 && (b[[0, 1]] - 0.25).abs() < 1e-15);
        let near = dsearch(&x, &y, &row(&[0.9, 0.1]), &row(&[0.8, 1.2])).unwrap();
        assert_eq!(near, m(2, 1, &[3.0, 4.0]));
        let out = dispatch("dsearchn", &[p.clone(), m(1, 2, &[1.0, 2.0])], 2).unwrap().unwrap();
        assert_eq!(out[0][[0, 0]], 3.0);
        assert!((out[1][[0, 0]] - 1.0).abs() < 1e-15);
        let out = dispatch("dsearchn", &[p, tri, m(1, 2, &[1.0, 2.0]), m(1, 1, &[-1.0])], 1).unwrap().unwrap();
        assert_eq!(out[0][[0, 0]], -1.0);
    }

    #[test]
    fn griddata_reproduces_linear_function() {
        let pts = random_points(60, 3);
        let x = row(&pts.iter().map(|p| p[0]).collect::<Vec<_>>());
        let y = row(&pts.iter().map(|p| p[1]).collect::<Vec<_>>());
        let z = row(&pts.iter().map(|p| 2.0 * p[0] - 3.0 * p[1] + 1.0).collect::<Vec<_>>());
        let qs = random_points(50, 11);
        let xi = m(50, 1, &qs.iter().map(|p| p[0]).collect::<Vec<_>>());
        let yi = m(50, 1, &qs.iter().map(|p| p[1]).collect::<Vec<_>>());
        let zi = griddata(&x, &y, &z, &xi, &yi, "linear").unwrap();
        let tri = delaunay_triangulation(&pts).unwrap();
        let inside = locate_points(&pts, &tri.triangles, &qs);
        for (k, q) in qs.iter().enumerate() {
            if inside[k].is_some() {
                assert!((zi[[k, 0]] - (2.0 * q[0] - 3.0 * q[1] + 1.0)).abs() < 1e-12);
            } else {
                assert!(zi[[k, 0]].is_nan());
            }
        }
        let sq = (row(&[0.0, 1.0, 1.0, 0.0]), row(&[0.0, 0.0, 1.0, 1.0]), row(&[0.0, 1.0, 2.0, 1.0]));
        let grid = dispatch(
            "griddata",
            &[sq.0.clone(), sq.1.clone(), sq.2.clone(), row(&[0.0, 0.5, 2.0]), m(2, 1, &[0.0, 0.5])],
            1,
        )
        .unwrap()
        .unwrap();
        assert_eq!(grid[0].dim(), (2, 3));
        assert!((grid[0][[1, 1]] - 1.0).abs() < 1e-15);
        assert!(grid[0][[0, 2]].is_nan());
        let near = griddata(&sq.0, &sq.1, &sq.2, &row(&[0.9]), &row(&[0.1]), "nearest").unwrap();
        assert_eq!(near[[0, 0]], 1.0);
    }

    #[test]
    fn inpolygon_in_and_on() {
        let xv = row(&[0.0, 2.0, 2.0, 0.0]);
        let yv = row(&[0.0, 0.0, 2.0, 2.0]);
        let (i, o) = inpolygon(&row(&[1.0, 2.0, 3.0, 0.0]), &row(&[1.0, 1.0, 1.0, 2.0]), &xv, &yv).unwrap();
        assert_eq!(i, row(&[1.0, 1.0, 0.0, 1.0]));
        assert_eq!(o, row(&[0.0, 1.0, 0.0, 1.0]));
    }

    #[test]
    fn voronoi_edges_are_equidistant_bisectors() {
        let x = row(&[0.0, 1.0, 0.0, 1.0, 0.4]);
        let y = row(&[0.0, 0.0, 1.0, 1.0, 0.6]);
        let (vx, vy) = voronoi(&x, &y).unwrap();
        assert_eq!(vx.nrows(), 2);
        assert_eq!(vx.ncols(), 8);
        assert!(vy.iter().all(|v| v.is_finite()));
        let pts = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.4, 0.6]];
        let (verts, cells) = voronoin(&pts).unwrap();
        assert!(cells[4].iter().all(|&v| v != 0) && cells[4].len() == 4);
        assert!(cells[0].contains(&0));
        let c = verts[cells[4][0]];
        let d = |p: Point| ((p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2)).sqrt();
        let mut ds: Vec<f64> = pts.iter().map(|&p| d(p)).collect();
        ds.sort_by(f64::total_cmp);
        assert!((ds[0] - ds[2]).abs() < 1e-12);
    }

    #[test]
    fn dispatch_errors() {
        assert!(dispatch("nothing", &[], 1).unwrap().is_none());
        let e = dispatch("delaunay", &[row(&[1.0])], 2).unwrap_err();
        assert!(e.to_string().contains("too many outputs"));
        let e = dispatch("inpolygon", &[row(&[1.0])], 1).unwrap_err();
        assert!(e.to_string().contains("Invalid call to inpolygon"));
    }
}
