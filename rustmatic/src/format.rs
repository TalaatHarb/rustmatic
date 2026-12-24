//! Octave-style value display and C-style `printf` formatting.

use crate::Matrix;
use crate::complex::CMatrix;

/// Argument for [`sprintf`]: numbers and strings (strings feed `%s`/`%c` or are spread as char codes for `%d`).
#[derive(Debug, Clone, PartialEq)]
pub enum FmtArg {
    Num(f64),
    Str(String),
}

fn is_int(x: f64) -> bool {
    x.is_finite() && x.fract() == 0.0
}

fn special(x: f64) -> Option<&'static str> {
    if x.is_nan() { Some("NaN") } else if x.is_infinite() { Some(if x > 0.0 { "Inf" } else { "-Inf" }) } else { None }
}

fn exp_form(x: f64, prec: usize, upper: bool) -> String {
    let s = format!("{:.*e}", prec, x);
    let (mant, exp) = s.split_once('e').unwrap();
    let e: i32 = exp.parse().unwrap();
    let out = format!("{mant}e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs());
    if upper { out.to_uppercase() } else { out }
}

/// C `%g` formatting.
pub fn fmt_g(x: f64, prec: usize, upper: bool) -> String {
    if let Some(s) = special(x) { return s.to_string(); }
    if x == 0.0 { return "0".into(); }
    let p = prec.max(1);
    let rounded = format!("{:.*e}", p - 1, x);
    let e: i32 = rounded.split_once('e').unwrap().1.parse().unwrap();
    let strip = |s: String| if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s };
    if e < -4 || e >= p as i32 {
        let s = exp_form(x, p - 1, upper);
        let (m, ex) = s.split_at(s.find(['e', 'E']).unwrap());
        format!("{}{ex}", strip(m.to_string()))
    } else {
        strip(format!("{:.*}", (p as i32 - 1 - e).max(0) as usize, x))
    }
}

/// Processes backslash escapes (`\n`, `\t`, `\\`, `\"`, `\'`, `\a`, `\r`, `\0`).
pub fn unescape(s: &str) -> String {
    let mut out = String::new();
    let mut it = s.chars();
    while let Some(c) = it.next() {
        if c != '\\' { out.push(c); continue; }
        match it.next() {
            Some('n') => out.push('\n'),
            Some('t') => out.push('\t'),
            Some('r') => out.push('\r'),
            Some('a') => out.push('\x07'),
            Some('0') => out.push('\0'),
            Some('\\') => out.push('\\'),
            Some('"') => out.push('"'),
            Some('\'') => out.push('\''),
            Some(o) => { out.push('\\'); out.push(o); }
            None => out.push('\\'),
        }
    }
    out
}

enum Piece {
    Lit(String),
    Conv { flags: String, width: Option<usize>, prec: Option<usize>, conv: char },
}

fn parse_template(fmt: &str) -> Vec<Piece> {
    let chars: Vec<char> = fmt.chars().collect();
    let (mut pieces, mut lit, mut i) = (vec![], String::new(), 0);
    while i < chars.len() {
        if chars[i] != '%' { lit.push(chars[i]); i += 1; continue; }
        if chars.get(i + 1) == Some(&'%') { lit.push('%'); i += 2; continue; }
        let mut j = i + 1;
        let mut flags = String::new();
        while j < chars.len() && "-+ 0#".contains(chars[j]) { flags.push(chars[j]); j += 1; }
        let num = |j: &mut usize| {
            let s = *j;
            while *j < chars.len() && chars[*j].is_ascii_digit() { *j += 1; }
            chars[s..*j].iter().collect::<String>().parse::<usize>().ok()
        };
        let width = num(&mut j);
        let prec = if chars.get(j) == Some(&'.') { j += 1; Some(num(&mut j).unwrap_or(0)) } else { None };
        while j < chars.len() && "lh".contains(chars[j]) { j += 1; }
        match chars.get(j) {
            Some(&c) if "diufeEgGsScxXo".contains(c) => {
                if !lit.is_empty() { pieces.push(Piece::Lit(std::mem::take(&mut lit))); }
                pieces.push(Piece::Conv { flags, width, prec, conv: c });
                i = j + 1;
            }
            _ => { lit.push('%'); i += 1; }
        }
    }
    if !lit.is_empty() { pieces.push(Piece::Lit(lit)); }
    pieces
}

fn pad(s: String, flags: &str, width: Option<usize>, numeric: bool) -> String {
    let w = width.unwrap_or(0);
    let n = s.chars().count();
    if n >= w { return s; }
    let fill = w - n;
    if flags.contains('-') {
        format!("{s}{}", " ".repeat(fill))
    } else if flags.contains('0') && numeric && !s.contains(['N', 'I']) {
        let (sign, digits) = if s.starts_with(['-', '+', ' ']) { s.split_at(1) } else { ("", s.as_str()) };
        format!("{sign}{}{digits}", "0".repeat(fill))
    } else {
        format!("{}{s}", " ".repeat(fill))
    }
}

fn fmt_conv(flags: &str, width: Option<usize>, prec: Option<usize>, conv: char, arg: &FmtArg) -> String {
    let sign = |s: String, x: f64| {
        if x >= 0.0 && flags.contains('+') { format!("+{s}") } else if x >= 0.0 && flags.contains(' ') { format!(" {s}") } else { s }
    };
    match (conv, arg) {
        ('s' | 'S', FmtArg::Str(s)) => {
            let s = prec.map_or(s.clone(), |p| s.chars().take(p).collect());
            pad(s, flags, width, false)
        }
        ('c', FmtArg::Str(s)) => pad(s.clone(), flags, width, false),
        ('s' | 'S' | 'c', FmtArg::Num(x)) => {
            if conv == 'c' && is_int(*x) {
                return pad(char::from_u32(*x as u32).unwrap_or('?').to_string(), flags, width, false);
            }
            let s = if is_int(*x) { format!("{x}") } else { fmt_g(*x, prec.unwrap_or(5).max(1), false) };
            pad(s, flags, width, false)
        }
        (_, FmtArg::Str(s)) => pad(s.clone(), flags, width, false),
        (_, FmtArg::Num(x)) => {
            let x = *x;
            if let Some(s) = special(x) {
                return pad(sign(s.to_string(), x), flags, width, false);
            }
            let body = match conv {
                'd' | 'i' | 'u' if is_int(x) => format!("{}", x as i128),
                'd' | 'i' | 'u' => match prec {
                    Some(p) => format!("{:.*}", p, x),
                    None => {
                        let s = format!("{x}");
                        if s.len() > 12 { exp_form(x, 6, false) } else { s }
                    }
                },
                'x' => format!("{:x}", x as i128),
                'X' => format!("{:X}", x as i128),
                'o' => format!("{:o}", x as i128),
                'f' => format!("{:.*}", prec.unwrap_or(6), x),
                'e' => exp_form(x, prec.unwrap_or(6), false),
                'E' => exp_form(x, prec.unwrap_or(6), true),
                'g' => fmt_g(x, prec.unwrap_or(6), false),
                'G' => fmt_g(x, prec.unwrap_or(6), true),
                _ => format!("{x}"),
            };
            pad(sign(body, x), flags, width, true)
        }
    }
}

/// C-style `sprintf`; the template is reused while arguments remain (Octave semantics).
pub fn sprintf(fmt: &str, args: &[FmtArg]) -> String {
    let fmt = unescape(fmt);
    let pieces = parse_template(&fmt);
    let nconv = pieces.iter().filter(|p| matches!(p, Piece::Conv { .. })).count();
    let mut out = String::new();
    if nconv == 0 {
        for p in &pieces { if let Piece::Lit(s) = p { out.push_str(s); } }
        return out;
    }
    let mut next = 0;
    loop {
        for p in &pieces {
            match p {
                Piece::Lit(s) => out.push_str(s),
                Piece::Conv { flags, width, prec, conv } => {
                    if next >= args.len() {
                        if args.is_empty() {
                            // No data at all: conversions print as empty.
                            if matches!(conv, 's' | 'S' | 'c') { out.push_str(&pad(String::new(), flags, *width, false)); }
                            continue;
                        }
                        return out;
                    }
                    out.push_str(&fmt_conv(flags, *width, *prec, *conv, &args[next]));
                    next += 1;
                }
            }
        }
        if next >= args.len() { return out; }
    }
}

/// Flattens a matrix into printf arguments (column-major, like Octave).
pub fn matrix_args(m: &Matrix) -> Vec<FmtArg> {
    m.t().iter().map(|&x| FmtArg::Num(x)).collect()
}

fn scalar_text(x: f64) -> String {
    if let Some(s) = special(x) { return s.to_string(); }
    if is_int(x) && x.abs() < 1e10 { return format!("{}", x as i64); }
    let a = x.abs();
    let d = if a == 0.0 { 0 } else { a.log10().floor() as i32 + 1 };
    match d {
        1..=5 => format!("{:.*}", (5 - d) as usize, x),
        0 => format!("{x:.4}"),
        -1 => format!("{x:.6}"),
        _ => exp_form(x, 4, false),
    }
}

/// Text Octave prints after `name = ` for a numeric value (scalar inline, matrix as a block).
pub fn display_matrix(name: &str, m: &Matrix) -> String {
    if m.is_empty() {
        return format!("{name} = []({}x{})\n", m.nrows(), m.ncols());
    }
    if m.len() == 1 {
        return format!("{name} = {}\n", scalar_text(m[[0, 0]]));
    }
    format!("{name} =\n\n{}\n", matrix_body(m))
}

/// Matrix rows with Octave column alignment (used by `disp` and display).
pub fn matrix_body(m: &Matrix) -> String {
    let all_int = m.iter().all(|&x| is_int(x) || !x.is_finite());
    let finite_max = m.iter().filter(|x| x.is_finite()).fold(0.0_f64, |a, &b| a.max(b.abs()));
    let int_digits = if finite_max < 1.0 { 1 } else { finite_max.log10().floor() as usize + 1 };
    let any_nonfinite = m.iter().any(|x| !x.is_finite());
    let (cell, width): (Box<dyn Fn(f64) -> String>, usize) = if all_int {
        let w = int_digits.max(if any_nonfinite { 3 } else { 1 }) + 3;
        (Box::new(|x| special(x).map_or(format!("{}", x as i64), String::from)), w)
    } else if finite_max >= 1e5 {
        (Box::new(|x| special(x).map_or_else(|| exp_form(x, 4, false), String::from)), 14)
    } else {
        (Box::new(|x| if x == 0.0 { "0".to_string() } else { special(x).map_or(format!("{x:.4}"), String::from) }), int_digits + 4 + 1 + 3)
    };
    let mut out = String::new();
    for r in m.rows() {
        for &x in r.iter() {
            out.push_str(&format!("{:>width$}", cell(x)));
        }
        out.push('\n');
    }
    out
}

/// What `disp(x)` prints.
pub fn disp_matrix(m: &Matrix) -> String {
    if m.is_empty() { return format!("[]({}x{})\n", m.nrows(), m.ncols()); }
    if m.len() == 1 { return format!("{}\n", scalar_text(m[[0, 0]])); }
    matrix_body(m)
}

fn complex_text(re: f64, im: f64, decimals: Option<usize>) -> String {
    let part = |x: f64| match decimals {
        Some(d) if x.is_finite() => format!("{x:.d$}"),
        _ => special(x).map_or_else(|| format!("{}", x as i64), String::from),
    };
    let sign = if im.is_sign_negative() && !im.is_nan() { '-' } else { '+' };
    format!("{} {sign} {}i", part(re), part(im.abs()))
}

fn complex_decimals(c: &CMatrix) -> Option<usize> {
    let all_int = c.re.iter().chain(c.im.iter()).all(|&x| is_int(x) || !x.is_finite());
    (!all_int).then_some(4)
}

/// Text Octave prints after `name = ` for a complex value.
pub fn display_cmatrix(name: &str, c: &CMatrix) -> String {
    if c.re.len() == 1 {
        return format!("{name} = {}\n", disp_cmatrix(c).trim_end());
    }
    format!("{name} =\n\n{}\n", disp_cmatrix(c))
}

/// What `disp(z)` prints for a complex value.
pub fn disp_cmatrix(c: &CMatrix) -> String {
    let d = complex_decimals(c);
    if c.re.len() == 1 {
        return format!("{}\n", complex_text(c.re[[0, 0]], c.im[[0, 0]], d));
    }
    let cells: Vec<Vec<String>> = (0..c.re.nrows())
        .map(|i| (0..c.re.ncols()).map(|j| complex_text(c.re[[i, j]], c.im[[i, j]], d)).collect())
        .collect();
    let width = cells.iter().flatten().map(String::len).max().unwrap_or(0) + 3;
    cells.iter().map(|r| r.iter().map(|x| format!("{x:>width$}")).collect::<String>() + "\n").collect()
}

/// Flattens a complex matrix into printf arguments: real and imaginary part of each element, column-major.
pub fn cmatrix_args(c: &CMatrix) -> Vec<FmtArg> {
    c.re.t().iter().zip(c.im.t().iter()).flat_map(|(&r, &i)| [FmtArg::Num(r), FmtArg::Num(i)]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{array, row, scalar};
    use FmtArg::*;

    #[test]
    fn complex_display() {
        let z = CMatrix::scalar(3.0, -4.0);
        assert_eq!(display_cmatrix("z", &z), "z = 3 - 4i\n");
        assert_eq!(disp_cmatrix(&CMatrix::scalar(0.5, 1.0)), "0.5000 + 1.0000i\n");
        let m = CMatrix::new(array![[1.0, 2.0]], array![[2.0, -1.0]]).unwrap();
        assert_eq!(disp_cmatrix(&m), "   1 + 2i   2 - 1i\n");
    }

    #[test]
    fn display_scalars_and_matrices() {
        assert_eq!(display_matrix("x", &scalar(5.0)), "x = 5\n");
        assert_eq!(display_matrix("x", &scalar(3.14159265)), "x = 3.1416\n");
        assert_eq!(display_matrix("x", &scalar(0.05)), "x = 0.050000\n");
        assert_eq!(display_matrix("x", &array![[1.0, 2.0], [3.0, 40.0]]), "x =\n\n    1    2\n    3   40\n\n");
        assert_eq!(display_matrix("x", &row(vec![1.5, 2.5])), "x =\n\n   1.5000   2.5000\n\n");
        assert_eq!(display_matrix("x", &Matrix::zeros((0, 3))), "x = [](0x3)\n");
        assert_eq!(disp_matrix(&Matrix::zeros((0, 3))), "[](0x3)\n");
        assert_eq!(disp_matrix(&row(vec![-1.0, 2.0])), "  -1   2\n");
    }

    #[test]
    fn printf_conversions() {
        assert_eq!(sprintf("%d\n", &[Num(42.0)]), "42\n");
        assert_eq!(sprintf("%5.2f|%-5d|%05d", &[Num(3.14159), Num(7.0), Num(42.0)]), " 3.14|7    |00042");
        assert_eq!(sprintf("%s has %d", &[Str("x".into()), Num(3.0)]), "x has 3");
        assert_eq!(sprintf("%g %g %g", &[Num(0.0001), Num(1e10), Num(100.0)]), "0.0001 1e+10 100");
        assert_eq!(sprintf("%e", &[Num(12345.678)]), "1.234568e+04");
        assert_eq!(sprintf("%d, ", &[Num(1.0), Num(2.0), Num(3.0)]), "1, 2, 3, ");
        assert_eq!(sprintf("100%%\\n", &[]), "100%\n");
        assert_eq!(sprintf("%d", &[Num(1.5)]), "1.5");
        assert_eq!(sprintf("%d and %d", &[Num(1.0)]), "1 and ");
    }
}
