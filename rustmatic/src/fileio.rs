//! File and date helpers shared by the interpreter: delimited-text parsing and formatting
//! (dlmread/dlmwrite/csvread/csvwrite), Octave text-format save/load encoding, `scanf`/`textscan`
//! text scanning, binary precisions for `fread`/`fwrite`, and calendar arithmetic
//! (datenum/datevec/datestr/weekday/calendar/eomday/addtodate).

use crate::complex::CMatrix;
use crate::format::{self, FmtArg};
use crate::{Error, Matrix, Result};

// ---------------------------------------------------------------------------------------------
// Calendar arithmetic
// ---------------------------------------------------------------------------------------------

const MONTHS: [&str; 12] = [
    "January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December",
];
const DAYS: [&str; 7] = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];

/// Serial date number of 1970-01-01 00:00:00 (the Unix epoch).
pub const UNIX_EPOCH_DATENUM: f64 = 719529.0;

/// True for Gregorian leap years.
pub fn is_leap_year(y: f64) -> bool {
    let y = y as i64;
    (y % 4 == 0 && y % 100 != 0) || y % 400 == 0
}

/// Number of days in month `m` (1-12) of year `y`.
pub fn eomday(y: f64, m: f64) -> Result<f64> {
    const LEN: [f64; 12] = [31.0, 28.0, 31.0, 30.0, 31.0, 30.0, 31.0, 31.0, 30.0, 31.0, 30.0, 31.0];
    if !(1.0..=12.0).contains(&m) || m.fract() != 0.0 {
        return Err(Error::new("eomday: M must be an integer between 1 and 12"));
    }
    Ok(LEN[m as usize - 1] + if m == 2.0 && is_leap_year(y) { 1.0 } else { 0.0 })
}

/// Octave `datenum (y, mo, d, h, mi, s)`: days since year 0 (day 1 is 1-Jan-0000).
/// Months and days outside their usual ranges roll over; fractional months add the
/// corresponding fraction of that month's length.
pub fn datenum(y: f64, mo: f64, d: f64, h: f64, mi: f64, s: f64) -> f64 {
    const MONTHSTART: [f64; 12] = [306.0, 337.0, 0.0, 31.0, 61.0, 92.0, 122.0, 153.0, 184.0, 214.0, 245.0, 275.0];
    let (mut y, mut mo, mut d) = (y, mo, d);
    if mo.fract() != 0.0 && mo.is_finite() {
        let frac = mo - mo.floor();
        mo = mo.floor();
        let yy = y + ((mo - 1.0) / 12.0).floor();
        let mm = (mo - 1.0).rem_euclid(12.0) + 1.0;
        d += frac * eomday(yy, mm).unwrap_or(30.0);
    }
    y += ((mo - 14.0) / 12.0).ceil();
    d += MONTHSTART[(mo - 1.0).rem_euclid(12.0) as usize] + 60.0;
    d += 365.0 * y + (y / 4.0).floor() - (y / 100.0).floor() + (y / 400.0).floor();
    d + (h + (mi + s / 60.0) / 60.0) / 24.0
}

/// [`datenum`] of a 3- to 6-element date vector.
pub fn datenum_vec(v: &[f64]) -> f64 {
    let g = |i: usize| v.get(i).copied().unwrap_or(0.0);
    datenum(g(0), g(1), g(2), g(3), g(4), g(5))
}

/// Octave `datevec (datenum)`: `[year, month, day, hour, minute, second]`.
pub fn datevec(date: f64) -> [f64; 6] {
    let z = date.floor() - 60.0;
    let a = ((z - 0.25) / 36524.25).floor();
    let b = z - 0.25 + a - (a / 4.0).floor();
    let mut y = (b / 365.25).floor();
    let c = (b - (365.25 * y).floor()).trunc() + 1.0;
    let mut m = ((5.0 * c + 456.0) / 153.0).trunc();
    let d = c - ((153.0 * m - 457.0) / 5.0).trunc();
    if m > 12.0 {
        y += 1.0;
        m -= 12.0;
    }
    let fracd = date - date.floor();
    let mut tmps = (f64::EPSILON * 86400.0 * date).abs();
    if tmps == 0.0 {
        tmps = 1.0;
    }
    let srnd = 2f64.powf((-tmps.log2()).floor());
    let mut s = (86400.0 * fracd * srnd).round() / srnd;
    let h = (s / 3600.0).floor();
    s -= 3600.0 * h;
    let mi = (s / 60.0).floor();
    s -= 60.0 * mi;
    [y, m, d, h, mi, s]
}

/// Day of the week of a serial date number: 1 = Sunday ... 7 = Saturday.
pub fn weekday(date: f64) -> usize {
    ((date.floor() + 5.0).rem_euclid(7.0)) as usize + 1
}

/// Abbreviated (`Sun`) or full (`Sunday`) name of weekday `n` (1 = Sunday).
pub fn weekday_name(n: usize, long: bool) -> &'static str {
    let name = DAYS[(n + 6) % 7];
    if long { name } else { &name[..3] }
}

/// Current UTC time as a serial date number.
pub fn now() -> f64 {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64());
    UNIX_EPOCH_DATENUM + secs / 86400.0
}

/// Current UTC time as `[year, month, day, hour, minute, seconds]` (Octave `clock`).
pub fn clock() -> [f64; 6] {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64());
    let mut v = datevec(UNIX_EPOCH_DATENUM + secs.floor() / 86400.0);
    v[5] += secs.fract();
    v
}

/// Octave `addtodate (d, q, f)`: adds `q` units of `field` (`year`, `month`, `week`, `day`,
/// `hour`, `minute`, `second`, `millisecond`) to the serial date `d`.
pub fn addtodate(d: f64, q: f64, field: &str) -> Result<f64> {
    let f = field.to_ascii_lowercase();
    match f.as_str() {
        "year" | "month" => {
            let mut v = datevec(d);
            if f == "year" {
                v[0] += q;
            } else {
                v[1] += q;
                v[0] += ((v[1] - 1.0) / 12.0).floor();
                v[1] = (v[1] - 1.0).rem_euclid(12.0) + 1.0;
            }
            Ok(datenum_vec(&v))
        }
        _ => {
            let mult = match f.as_str() {
                "week" => 7.0,
                "day" => 1.0,
                "hour" => 1.0 / 24.0,
                "minute" => 1.0 / 1440.0,
                "second" => 1.0 / 86400.0,
                "millisecond" => 1.0 / 86_400_000.0,
                _ => return Err(Error::new(format!("addtodate: Invalid time unit: {field}"))),
            };
            Ok(d + q * mult)
        }
    }
}

/// Octave `calendar (y, m)`: a 6x7 matrix of day numbers, one row per week starting on Sunday.
pub fn calendar(y: f64, m: f64) -> Result<Matrix> {
    let ndays = eomday(y, m)? as usize;
    let first = weekday(datenum(y, m, 1.0, 0.0, 0.0, 0.0)) - 1;
    let mut c = Matrix::zeros((6, 7));
    for day in 0..ndays {
        let k = first + day;
        c[[k / 7, k % 7]] = (day + 1) as f64;
    }
    Ok(c)
}

/// Text printed by `calendar` with no outputs; `mark` puts an asterisk before that day.
pub fn calendar_text(y: f64, m: f64, mark: Option<f64>) -> Result<String> {
    let c = calendar(y, m)?;
    let mut s = format!("                    {} {}\n", &MONTHS[m as usize - 1][..3], y);
    s.push_str("     S     M    Tu     W    Th     F     S\n");
    for row in c.rows() {
        for &d in row {
            if d == 0.0 {
                s.push_str("      ");
            } else {
                let star = if mark == Some(d) { '*' } else { ' ' };
                s.push_str(&format!("   {star}{:>2}", d as i64));
            }
        }
        s.push('\n');
    }
    Ok(s)
}

/// The `datestr` format string for a numeric format code (0-31).
pub fn std_format(code: usize) -> Option<&'static str> {
    const F: [&str; 32] = [
        "dd-mmm-yyyy HH:MM:SS", "dd-mmm-yyyy", "mm/dd/yy", "mmm", "m", "mm", "mm/dd", "dd", "ddd", "d", "yyyy", "yy", "mmmyy",
        "HH:MM:SS", "HH:MM:SS PM", "HH:MM", "HH:MM PM", "QQ-YY", "QQ", "dd/mm", "dd/mm/yy", "mmm.dd,yyyy HH:MM:SS", "mmm.dd,yyyy",
        "mm/dd/yyyy", "dd/mm/yyyy", "yy/mm/dd", "yyyy/mm/dd", "QQ-YYYY", "mmmyyyy", "yyyy-mm-dd", "yyyymmddTHHMMSS",
        "yyyy-mm-dd HH:MM:SS",
    ];
    F.get(code).copied()
}

fn starts_ci(chars: &[char], i: usize, pat: &str) -> bool {
    let n = pat.chars().count();
    i + n <= chars.len() && chars[i..i + n].iter().zip(pat.chars()).all(|(a, b)| a.eq_ignore_ascii_case(&b))
}

fn starts_cs(chars: &[char], i: usize, pat: &str) -> bool {
    let n = pat.chars().count();
    i + n <= chars.len() && chars[i..i + n].iter().copied().eq(pat.chars())
}

/// Formats the date vector `v` with an Octave `datestr` format string (tokens `yyyy`, `yy`,
/// `mmmm`, `mmm`, `mm`, `m`, `dddd`, `ddd`, `dd`, `d`, `HH`, `MM`, `SS`, `FFF`, `AM`/`PM`, `QQ`).
pub fn datestr(v: [f64; 6], fmt: &str) -> String {
    let mut v = v;
    if v[5] - v[5].trunc() >= 0.9995 {
        v[5] = v[5].trunc() + 1.0;
        v = datevec(datenum_vec(&v));
    }
    let wday = weekday(datenum(v[0], v[1], v[2], 0.0, 0.0, 0.0));
    let month = MONTHS[((v[1] - 1.0).rem_euclid(12.0)) as usize];
    let day = DAYS[wday - 1];
    let pm = fmt.contains("AM") || fmt.contains("PM");
    let chars: Vec<char> = fmt.chars().collect();
    let mut out = String::new();
    let mut i = 0;
    while i < chars.len() {
        let (text, n) = if starts_ci(&chars, i, "yyyy") {
            (format!("{:04}", v[0] as i64), 4)
        } else if starts_ci(&chars, i, "yy") {
            (format!("{:02}", (v[0] as i64).rem_euclid(100)), 2)
        } else if starts_ci(&chars, i, "dddd") {
            (day.to_string(), 4)
        } else if starts_ci(&chars, i, "ddd") {
            (day[..3].to_string(), 3)
        } else if starts_ci(&chars, i, "dd") {
            (format!("{:02}", v[2] as i64), 2)
        } else if starts_ci(&chars, i, "d") {
            (day[..1].to_string(), 1)
        } else if starts_cs(&chars, i, "mmmm") {
            (month.to_string(), 4)
        } else if starts_cs(&chars, i, "mmm") {
            (month[..3].to_string(), 3)
        } else if starts_cs(&chars, i, "mm") {
            (format!("{:02}", v[1] as i64), 2)
        } else if starts_cs(&chars, i, "m") {
            (month[..1].to_string(), 1)
        } else if starts_cs(&chars, i, "HH") {
            let h = v[3] as i64;
            if pm {
                let h12 = if h % 12 == 0 { 12 } else { h % 12 };
                (format!("{h12:2}"), 2)
            } else {
                (format!("{h:02}"), 2)
            }
        } else if starts_cs(&chars, i, "MM") {
            (format!("{:02}", v[4] as i64), 2)
        } else if starts_cs(&chars, i, "SS") {
            (format!("{:02}", v[5].trunc() as i64), 2)
        } else if starts_cs(&chars, i, "FFF") {
            (format!("{:03}", ((v[5] - v[5].trunc()) * 1000.0).round() as i64), 3)
        } else if starts_cs(&chars, i, "AM") || starts_cs(&chars, i, "PM") {
            ((if v[3] >= 12.0 { "PM" } else { "AM" }).to_string(), 2)
        } else if starts_cs(&chars, i, "QQ") {
            (format!("Q{}", ((v[1] + 2.0) / 3.0).trunc() as i64), 2)
        } else {
            (chars[i].to_string(), 1)
        };
        out.push_str(&text);
        i += n;
    }
    out
}

/// Default `datestr` format: 0 (`dd-mmm-yyyy HH:MM:SS`) unless every time part is zero, then 1.
pub fn default_format(vs: &[[f64; 6]]) -> usize {
    if vs.iter().all(|v| v[3] == 0.0 && v[4] == 0.0 && v[5] == 0.0) { 1 } else { 0 }
}

/// Formats tried by [`parse_date`] when no explicit format is given.
const PARSE_FORMATS: &[&str] = &[
    "dd-mmm-yyyy HH:MM:SS", "dd-mmm-yyyy HH:MM", "dd-mmm-yyyy", "yyyy-mm-dd HH:MM:SS", "yyyy-mm-ddTHH:MM:SS", "yyyy-mm-dd HH:MM",
    "yyyy-mm-dd", "yyyy/mm/dd HH:MM:SS", "yyyy/mm/dd HH:MM", "yyyy/mm/dd", "mm/dd/yyyy HH:MM:SS", "mm/dd/yyyy HH:MM", "mm/dd/yyyy",
    "mm/dd/yy", "mm/dd", "mmm-dd-yyyy HH:MM:SS", "mmm-dd-yyyy", "dd mmm yyyy HH:MM:SS", "dd mmm yyyy", "mmm dd yyyy HH:MM:SS",
    "mmm dd yyyy", "dd.mmm.yyyy HH:MM:SS", "dd.mmm.yyyy", "mmm.dd.yyyy HH:MM:SS", "mmm.dd.yyyy", "mmm.dd,yyyy HH:MM:SS",
    "mmm.dd,yyyy", "yyyymmddTHHMMSS", "HH:MM:SS PM", "HH:MM:SS", "HH:MM PM", "HH:MM", "mmmyyyy", "mmmyy",
];

/// Parses a date string into a date vector, using `fmt` (datestr tokens) or, when `None`,
/// the common Octave formats. Missing year defaults to `current_year`; missing month/day to 1.
pub fn parse_date(s: &str, fmt: Option<&str>, current_year: f64) -> Option<[f64; 6]> {
    match fmt {
        Some(f) => parse_with(s.trim(), f, current_year),
        None => PARSE_FORMATS.iter().find_map(|f| parse_with(s.trim(), f, current_year)),
    }
}

fn parse_with(s: &str, fmt: &str, current_year: f64) -> Option<[f64; 6]> {
    let inp: Vec<char> = s.chars().collect();
    let f: Vec<char> = fmt.chars().collect();
    let (mut p, mut i) = (0usize, 0usize);
    let mut v = [f64::NAN, f64::NAN, f64::NAN, 0.0, 0.0, 0.0];
    let mut ampm: Option<bool> = None;
    let digits = |p: &mut usize, min: usize, max: usize| -> Option<f64> {
        let start = *p;
        while *p < inp.len() && *p - start < max && inp[*p].is_ascii_digit() {
            *p += 1;
        }
        if *p - start < min {
            return None;
        }
        inp[start..*p].iter().collect::<String>().parse().ok()
    };
    let word = |p: &mut usize| -> String {
        let start = *p;
        while *p < inp.len() && inp[*p].is_alphabetic() {
            *p += 1;
        }
        inp[start..*p].iter().collect()
    };
    let month_of = |w: &str, full: bool| -> Option<f64> {
        let w = w.to_ascii_lowercase();
        if w.len() < 3 {
            return None;
        }
        MONTHS.iter().position(|m| {
            let m = m.to_ascii_lowercase();
            if full { m == w || m[..3] == w } else { m[..3] == w }
        })
        .map(|k| (k + 1) as f64)
    };
    while i < f.len() {
        if starts_ci(&f, i, "yyyy") {
            v[0] = digits(&mut p, 4, 4)?;
            i += 4;
        } else if starts_ci(&f, i, "yy") {
            let yy = digits(&mut p, 2, 2)?;
            let pivot = current_year - 50.0;
            let mut y = (pivot / 100.0).floor() * 100.0 + yy;
            if y < pivot {
                y += 100.0;
            }
            v[0] = y;
            i += 2;
        } else if starts_ci(&f, i, "dddd") || starts_ci(&f, i, "ddd") {
            let w = word(&mut p);
            if w.len() < 3 {
                return None;
            }
            i += if starts_ci(&f, i, "dddd") { 4 } else { 3 };
        } else if starts_ci(&f, i, "dd") {
            v[2] = digits(&mut p, 1, 2)?;
            i += 2;
        } else if starts_cs(&f, i, "mmmm") {
            v[1] = month_of(&word(&mut p), true)?;
            i += 4;
        } else if starts_cs(&f, i, "mmm") {
            let start = p;
            while p < inp.len() && p - start < 3 && inp[p].is_alphabetic() {
                p += 1;
            }
            v[1] = month_of(&inp[start..p].iter().collect::<String>(), false)?;
            i += 3;
        } else if starts_cs(&f, i, "mm") {
            v[1] = digits(&mut p, 1, 2)?;
            i += 2;
        } else if starts_cs(&f, i, "HH") {
            v[3] = digits(&mut p, 1, 2)?;
            i += 2;
        } else if starts_cs(&f, i, "MM") {
            v[4] = digits(&mut p, 1, 2)?;
            i += 2;
        } else if starts_cs(&f, i, "SS") {
            let start = p;
            while p < inp.len() && (inp[p].is_ascii_digit() || (inp[p] == '.' && !starts_cs(&f, i + 2, "."))) {
                p += 1;
            }
            v[5] = inp[start..p].iter().collect::<String>().parse().ok()?;
            i += 2;
        } else if starts_cs(&f, i, "FFF") {
            v[5] += digits(&mut p, 1, 3)? / 1000.0;
            i += 3;
        } else if starts_cs(&f, i, "AM") || starts_cs(&f, i, "PM") {
            if starts_ci(&inp, p, "AM") {
                ampm = Some(false);
            } else if starts_ci(&inp, p, "PM") {
                ampm = Some(true);
            } else {
                return None;
            }
            p += 2;
            i += 2;
        } else if f[i].is_whitespace() {
            while p < inp.len() && inp[p].is_whitespace() {
                p += 1;
            }
            i += 1;
        } else {
            if p >= inp.len() || !inp[p].eq_ignore_ascii_case(&f[i]) {
                return None;
            }
            p += 1;
            i += 1;
        }
    }
    if p != inp.len() {
        return None;
    }
    if let Some(is_pm) = ampm {
        if !(1.0..=12.0).contains(&v[3]) {
            return None;
        }
        if is_pm && v[3] < 12.0 {
            v[3] += 12.0;
        } else if !is_pm && v[3] == 12.0 {
            v[3] = 0.0;
        }
    }
    if v[0].is_nan() {
        v[0] = current_year;
    }
    if v[1].is_nan() {
        v[1] = 1.0;
    }
    if v[2].is_nan() {
        v[2] = 1.0;
    }
    let ok = (1.0..=12.0).contains(&v[1]) && (1.0..=31.0).contains(&v[2]) && v[3] < 24.0 && v[4] < 60.0 && v[5] < 61.0;
    ok.then_some(v)
}

/// True when the rows of `m` look like date vectors (3 or 6 columns with in-range fields).
pub fn is_datevec(m: &Matrix) -> bool {
    let c = m.ncols();
    if (c != 3 && c != 6) || m.nrows() == 0 {
        return false;
    }
    m.rows().into_iter().all(|r| {
        let int = |x: f64| x.fract() == 0.0;
        int(r[0]) && int(r[1]) && int(r[2]) && (1.0..=12.0).contains(&r[1]) && (1.0..=31.0).contains(&r[2])
            && (c == 3 || ((0.0..24.0).contains(&r[3]) && (0.0..60.0).contains(&r[4]) && (0.0..60.0).contains(&r[5])))
    })
}

// ---------------------------------------------------------------------------------------------
// Delimited text
// ---------------------------------------------------------------------------------------------

/// Parses one numeric field (`Inf`, `NaN` and `NA` included). Empty or text fields give `None`.
pub fn parse_number(s: &str) -> Option<f64> {
    let t = s.trim();
    if t.is_empty() {
        return None;
    }
    if t.eq_ignore_ascii_case("na") {
        return Some(f64::NAN);
    }
    t.parse::<f64>().ok()
}

/// Separator detected in delimited text: `Some(',')`, `Some('\t')`, `Some(';')`, or `None` for
/// runs of whitespace.
pub fn detect_separator(text: &str) -> Option<char> {
    let line = text.lines().find(|l| !l.trim().is_empty()).unwrap_or("");
    [',', '\t', ';'].into_iter().find(|&c| line.contains(c))
}

/// Splits a line into fields; `None` (or a space separator) splits on runs of whitespace.
pub fn split_fields(line: &str, sep: Option<char>) -> Vec<&str> {
    match sep {
        None | Some(' ') => line.split_whitespace().collect(),
        Some(c) => line.split(c).collect(),
    }
}

/// Octave `dlmread` on text: reads the block of rows `r0..=r1` and columns `c0..=c1`
/// (0-based, `None` = to the end). Empty or non-numeric fields and short rows are filled with
/// `empty`. `sep = None` detects the separator.
pub fn dlmread_text(text: &str, sep: Option<char>, r0: usize, c0: usize, r1: Option<usize>, c1: Option<usize>, empty: f64) -> Matrix {
    let sep = sep.or_else(|| detect_separator(text));
    let rows: Vec<Vec<f64>> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| split_fields(l.trim_end_matches('\r'), sep).into_iter().map(|f| parse_number(f).unwrap_or(empty)).collect())
        .collect();
    let ncols = rows.iter().map(Vec::len).max().unwrap_or(0);
    let rend = r1.map_or(rows.len(), |r| (r + 1).min(rows.len()));
    let cend = c1.map_or(ncols, |c| (c + 1).min(ncols));
    if r0 >= rend || c0 >= cend {
        return Matrix::zeros((0, 0));
    }
    Matrix::from_shape_fn((rend - r0, cend - c0), |(i, j)| rows[r0 + i].get(c0 + j).copied().unwrap_or(empty))
}

/// Parses a spreadsheet range such as `"A2..C5"` or `"B3:D4"` into 0-based `(r0, c0, r1, c1)`.
pub fn parse_range(s: &str) -> Option<(usize, usize, usize, usize)> {
    let cell = |t: &str| -> Option<(usize, usize)> {
        let t = t.trim();
        let letters: String = t.chars().take_while(|c| c.is_ascii_alphabetic()).collect();
        let digits = &t[letters.len()..];
        if letters.is_empty() || digits.is_empty() {
            return None;
        }
        let col = letters.to_ascii_uppercase().bytes().fold(0usize, |acc, b| acc * 26 + (b - b'A' + 1) as usize) - 1;
        let row: usize = digits.parse().ok()?;
        Some((row.checked_sub(1)?, col))
    };
    let (a, b) = s.split_once("..").or_else(|| s.split_once(':'))?;
    let ((r0, c0), (r1, c1)) = (cell(a)?, cell(b)?);
    Some((r0, c0, r1, c1))
}

/// Octave `dlmwrite` text: each element formatted with the printf template `fmt`, joined by
/// `delim`, rows terminated by `newline`.
pub fn dlmwrite_text(m: &Matrix, delim: &str, fmt: &str, newline: &str) -> String {
    let mut s = String::new();
    for row in m.rows() {
        let cells: Vec<String> = row.iter().map(|&x| format::sprintf(fmt, &[FmtArg::Num(x)])).collect();
        s.push_str(&cells.join(delim));
        s.push_str(newline);
    }
    s
}

/// `save -ascii` text: `%.8e` (or `%.16e` with `double`) per element, space or tab separated.
pub fn ascii_text(m: &Matrix, double: bool, tabs: bool) -> String {
    let fmt = if double { "%.16e" } else { "%.8e" };
    let mut s = String::new();
    for row in m.rows() {
        let cells: Vec<String> = row.iter().map(|&x| format::sprintf(fmt, &[FmtArg::Num(x)])).collect();
        if tabs {
            s.push_str(&cells.join("\t"));
        } else {
            for c in cells {
                s.push(' ');
                s.push_str(&c);
            }
        }
        s.push('\n');
    }
    s
}

/// Parses a plain numeric text file (as loaded by `load`): whitespace/comma separated numbers,
/// `%`/`#` comments ignored. Every row must have the same number of columns.
pub fn parse_ascii(text: &str) -> Result<Matrix> {
    let mut rows: Vec<Vec<f64>> = vec![];
    for line in text.lines() {
        let line = line.split(['%', '#']).next().unwrap_or("");
        let fields: Vec<&str> = line.split(|c: char| c.is_whitespace() || c == ',' || c == ';').filter(|f| !f.is_empty()).collect();
        if fields.is_empty() {
            continue;
        }
        let row = fields.iter().map(|f| parse_number(f)).collect::<Option<Vec<f64>>>();
        let Some(row) = row else { return Err(Error::new("load: unable to determine file format")) };
        if rows.first().is_some_and(|r| r.len() != row.len()) {
            return Err(Error::new("load: unable to determine file format (rows have different lengths)"));
        }
        rows.push(row);
    }
    if rows.is_empty() {
        return Ok(Matrix::zeros((0, 0)));
    }
    crate::from_rows(rows)
}

// ---------------------------------------------------------------------------------------------
// Octave text format (save/load)
// ---------------------------------------------------------------------------------------------

/// A value in Octave's text save format.
#[derive(Debug, Clone, PartialEq)]
pub enum TextValue {
    Real(Matrix),
    Complex(CMatrix),
    /// Character matrix, one string per row.
    Text(Vec<String>),
    /// Cell array in column-major order.
    Cell { rows: usize, cols: usize, data: Vec<TextValue> },
    /// Struct array: each field holds one value per element (column-major).
    Struct { rows: usize, cols: usize, fields: Vec<(String, Vec<TextValue>)> },
}

/// Number text used in the Octave text format (round-trips exactly).
pub fn num_text(x: f64) -> String {
    if x.is_nan() {
        "NaN".into()
    } else if x.is_infinite() {
        (if x > 0.0 { "Inf" } else { "-Inf" }).into()
    } else if x != 0.0 && (x.abs() >= 1e15 || x.abs() < 1e-5) {
        format!("{x:e}")
    } else {
        format!("{x}")
    }
}

fn parse_num_strict(s: &str) -> Result<f64> {
    parse_number(s).ok_or_else(|| Error::new(format!("load: failed to read value '{s}'")))
}

/// Encodes one named variable in Octave's text format (as written by `save -text`).
pub fn encode_var(name: &str, v: &TextValue) -> String {
    let mut s = String::new();
    encode_into(&mut s, name, v);
    s.push_str("\n\n");
    s
}

fn encode_into(s: &mut String, name: &str, v: &TextValue) {
    s.push_str(&format!("# name: {name}\n"));
    match v {
        TextValue::Real(m) if m.len() == 1 => s.push_str(&format!("# type: scalar\n{}\n", num_text(m[[0, 0]]))),
        TextValue::Real(m) => {
            s.push_str(&format!("# type: matrix\n# rows: {}\n# columns: {}\n", m.nrows(), m.ncols()));
            for row in m.rows() {
                for &x in row {
                    s.push(' ');
                    s.push_str(&num_text(x));
                }
                s.push('\n');
            }
        }
        TextValue::Complex(c) if c.re.len() == 1 => {
            s.push_str(&format!("# type: complex scalar\n({},{})\n", num_text(c.re[[0, 0]]), num_text(c.im[[0, 0]])));
        }
        TextValue::Complex(c) => {
            s.push_str(&format!("# type: complex matrix\n# rows: {}\n# columns: {}\n", c.re.nrows(), c.re.ncols()));
            for (r, i) in c.re.rows().into_iter().zip(c.im.rows()) {
                for (a, b) in r.iter().zip(i.iter()) {
                    s.push_str(&format!(" ({},{})", num_text(*a), num_text(*b)));
                }
                s.push('\n');
            }
        }
        TextValue::Text(rows) => {
            s.push_str(&format!("# type: sq_string\n# elements: {}\n", rows.len()));
            for r in rows {
                s.push_str(&format!("# length: {}\n{r}\n", r.chars().count()));
            }
        }
        TextValue::Cell { rows, cols, data } => {
            s.push_str(&format!("# type: cell\n# rows: {rows}\n# columns: {cols}\n"));
            for d in data {
                encode_into(s, "<cell-element>", d);
                s.push('\n');
            }
        }
        TextValue::Struct { rows, cols, fields } if *rows == 1 && *cols == 1 => {
            s.push_str(&format!("# type: scalar struct\n# ndims: 2\n 1 1\n# length: {}\n", fields.len()));
            for (f, vals) in fields {
                encode_into(s, f, &vals[0]);
                s.push_str("\n\n");
            }
        }
        TextValue::Struct { rows, cols, fields } => {
            s.push_str(&format!("# type: struct\n# ndims: 2\n {rows} {cols}\n# length: {}\n", fields.len()));
            for (f, vals) in fields {
                encode_into(s, f, &TextValue::Cell { rows: *rows, cols: *cols, data: vals.clone() });
                s.push_str("\n\n");
            }
        }
    }
}

/// True when `text` looks like an Octave text-format file (has a `# name:` header).
pub fn is_octave_text(text: &str) -> bool {
    text.lines().any(|l| l.trim_start().starts_with("# name:"))
}

struct Reader<'a> {
    lines: Vec<&'a str>,
    pos: usize,
}

impl<'a> Reader<'a> {
    fn next_nonblank(&mut self) -> Option<&'a str> {
        while self.pos < self.lines.len() {
            let l = self.lines[self.pos];
            self.pos += 1;
            if !l.trim().is_empty() {
                return Some(l);
            }
        }
        None
    }

    fn header(&mut self, key: &str) -> Result<String> {
        let l = self.next_nonblank().ok_or_else(|| Error::new(format!("load: failed to find '{key}' in file")))?;
        let t = l.trim();
        let prefix = format!("# {key}:");
        t.strip_prefix(&prefix)
            .map(|v| v.trim().to_string())
            .ok_or_else(|| Error::new(format!("load: failed to extract keyword '{key}' (found '{t}')")))
    }

    fn usize_header(&mut self, key: &str) -> Result<usize> {
        self.header(key)?.parse().map_err(|_| Error::new(format!("load: invalid '{key}' value")))
    }

    fn data_line(&mut self) -> Result<&'a str> {
        self.next_nonblank().ok_or_else(|| Error::new("load: unexpected end of file"))
    }

    fn dims(&mut self) -> Result<(usize, usize)> {
        let nd = self.usize_header("ndims")?;
        let line = self.data_line()?;
        let d: Vec<usize> = line.split_whitespace().map(|x| x.parse().unwrap_or(0)).collect();
        if nd != 2 || d.len() != 2 {
            return Err(Error::new("load: only 2-D values are supported"));
        }
        Ok((d[0], d[1]))
    }

    fn value(&mut self) -> Result<TextValue> {
        let ty = self.header("type")?;
        let complex = |t: &str| -> Result<(f64, f64)> {
            let inner = t.trim().trim_start_matches('(').trim_end_matches(')');
            let (a, b) = inner.split_once(',').ok_or_else(|| Error::new("load: failed to read complex value"))?;
            Ok((parse_num_strict(a)?, parse_num_strict(b)?))
        };
        match ty.as_str() {
            "complex scalar" => {
                let (a, b) = complex(self.data_line()?)?;
                Ok(TextValue::Complex(CMatrix { re: crate::scalar(a), im: crate::scalar(b) }))
            }
            "complex matrix" => {
                let (r, c) = self.rows_cols()?;
                let mut re = Matrix::zeros((r, c));
                let mut im = Matrix::zeros((r, c));
                for i in 0..r {
                    let parts: Vec<&str> = self.data_line()?.split_whitespace().collect();
                    if parts.len() != c {
                        return Err(Error::new("load: failed to read complex matrix row"));
                    }
                    for (j, p) in parts.iter().enumerate() {
                        let (a, b) = complex(p)?;
                        re[[i, j]] = a;
                        im[[i, j]] = b;
                    }
                }
                Ok(TextValue::Complex(CMatrix { re, im }))
            }
            "string" | "sq_string" => {
                let n = self.usize_header("elements")?;
                let mut rows = vec![];
                for _ in 0..n {
                    let len = self.usize_header("length")?;
                    let mut text = String::new();
                    while len > 0 {
                        let Some(l) = self.lines.get(self.pos) else { break };
                        self.pos += 1;
                        text.push_str(l.trim_end_matches('\r'));
                        if text.chars().count() >= len {
                            break;
                        }
                        text.push('\n');
                    }
                    rows.push(text.chars().take(len).collect());
                }
                Ok(TextValue::Text(rows))
            }
            "range" => {
                let mut l = self.data_line()?;
                if l.trim_start().starts_with('#') {
                    l = self.data_line()?;
                }
                let v: Vec<f64> = l.split_whitespace().map(parse_num_strict).collect::<Result<_>>()?;
                if v.len() < 3 {
                    return Err(Error::new("load: failed to read range"));
                }
                Ok(TextValue::Real(crate::range(v[0], v[2], v[1])))
            }
            "cell" => {
                let (r, c) = self.rows_cols()?;
                let mut data = Vec::with_capacity(r * c);
                for _ in 0..r * c {
                    self.header("name")?;
                    data.push(self.value()?);
                }
                Ok(TextValue::Cell { rows: r, cols: c, data })
            }
            "scalar struct" | "struct" => {
                let (r, c) = self.dims()?;
                let n = self.usize_header("length")?;
                let mut fields = vec![];
                for _ in 0..n {
                    let name = self.header("name")?;
                    let v = self.value()?;
                    let vals = if ty == "struct" {
                        match v {
                            TextValue::Cell { data, .. } => data,
                            _ => return Err(Error::new("load: struct field must be a cell array")),
                        }
                    } else {
                        vec![v]
                    };
                    fields.push((name, vals));
                }
                Ok(TextValue::Struct { rows: r, cols: c, fields })
            }
            t if t.ends_with("matrix") => {
                let (r, c) = self.rows_cols()?;
                let mut m = Matrix::zeros((r, c));
                for i in 0..r {
                    let parts: Vec<&str> = self.data_line()?.split_whitespace().collect();
                    if parts.len() != c {
                        return Err(Error::new("load: failed to read matrix row"));
                    }
                    for (j, p) in parts.iter().enumerate() {
                        m[[i, j]] = parse_num_strict(p)?;
                    }
                }
                Ok(TextValue::Real(m))
            }
            t if t.ends_with("scalar") || t == "bool" => Ok(TextValue::Real(crate::scalar(parse_num_strict(self.data_line()?.trim())?))),
            t => Err(Error::new(format!("load: unsupported type '{t}'"))),
        }
    }

    fn rows_cols(&mut self) -> Result<(usize, usize)> {
        let save = self.pos;
        if let Ok(r) = self.usize_header("rows") {
            let c = self.usize_header("columns")?;
            return Ok((r, c));
        }
        self.pos = save;
        self.dims()
    }
}

/// Decodes every variable of an Octave text-format file, in file order.
pub fn decode_text(text: &str) -> Result<Vec<(String, TextValue)>> {
    let mut r = Reader { lines: text.lines().collect(), pos: 0 };
    let mut out = vec![];
    while r.pos < r.lines.len() {
        let l = r.lines[r.pos].trim();
        r.pos += 1;
        if let Some(name) = l.strip_prefix("# name:") {
            let v = r.value()?;
            out.push((name.trim().to_string(), v));
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// scanf / textscan
// ---------------------------------------------------------------------------------------------

/// Result of [`scanf`].
#[derive(Debug, Clone, PartialEq)]
pub struct ScanOutput {
    /// Converted values; `%s`/`%c` contribute one character code per character.
    pub values: Vec<f64>,
    /// Every assigning conversion was `%s`, `%c` or `%[...]` (the result is text).
    pub chars_only: bool,
    /// Number of successful assigning conversions.
    pub count: usize,
    /// Bytes of input consumed.
    pub consumed: usize,
    /// A conversion failed before the end of the input.
    pub mismatch: bool,
}

enum ScanItem {
    Space,
    Lit(char),
    Conv { suppress: bool, width: Option<usize>, kind: char, set: Option<(bool, Vec<char>)> },
}

fn scan_items(fmt: &str) -> Vec<ScanItem> {
    let f: Vec<char> = format::unescape(fmt).chars().collect();
    let mut items = vec![];
    let mut i = 0;
    while i < f.len() {
        let c = f[i];
        if c.is_whitespace() {
            while i < f.len() && f[i].is_whitespace() {
                i += 1;
            }
            items.push(ScanItem::Space);
            continue;
        }
        if c != '%' || i + 1 >= f.len() {
            items.push(ScanItem::Lit(c));
            i += 1;
            continue;
        }
        i += 1;
        if f[i] == '%' {
            items.push(ScanItem::Lit('%'));
            i += 1;
            continue;
        }
        let suppress = f[i] == '*';
        if suppress {
            i += 1;
        }
        let start = i;
        while i < f.len() && f[i].is_ascii_digit() {
            i += 1;
        }
        let width = f[start..i].iter().collect::<String>().parse().ok();
        while i < f.len() && matches!(f[i], 'l' | 'h' | 'L') {
            i += 1;
        }
        let Some(&kind) = f.get(i) else { break };
        i += 1;
        let mut set = None;
        if kind == '[' {
            let negate = f.get(i) == Some(&'^');
            if negate {
                i += 1;
            }
            let mut chars = vec![];
            if f.get(i) == Some(&']') {
                chars.push(']');
                i += 1;
            }
            while i < f.len() && f[i] != ']' {
                chars.push(f[i]);
                i += 1;
            }
            i += 1;
            set = Some((negate, chars));
        }
        items.push(ScanItem::Conv { suppress, width, kind, set });
    }
    items
}

fn scan_int(inp: &[char], p: &mut usize, width: usize, radix: u32) -> Option<f64> {
    let start = *p;
    let mut q = *p;
    let mut neg = false;
    if q < inp.len() && q - start < width && matches!(inp[q], '+' | '-') {
        neg = inp[q] == '-';
        q += 1;
    }
    if radix == 16 && q + 1 < inp.len() && q + 2 - start <= width && inp[q] == '0' && matches!(inp[q + 1], 'x' | 'X') {
        q += 2;
    }
    let ds = q;
    while q < inp.len() && q - start < width && inp[q].is_digit(radix) {
        q += 1;
    }
    if q == ds {
        return None;
    }
    let text: String = inp[ds..q].iter().collect();
    let v = i128::from_str_radix(&text, radix).map(|v| v as f64).unwrap_or(f64::INFINITY);
    *p = q;
    Some(if neg { -v } else { v })
}

fn scan_float(inp: &[char], p: &mut usize, width: usize) -> Option<f64> {
    let start = *p;
    let mut q = *p;
    let lim = |q: usize| q < inp.len() && q - start < width;
    if lim(q) && matches!(inp[q], '+' | '-') {
        q += 1;
    }
    for word in ["infinity", "inf", "nan", "na"] {
        let n = word.len();
        if q + n <= inp.len() && q + n - start <= width && inp[q..q + n].iter().collect::<String>().eq_ignore_ascii_case(word) {
            let neg = inp[start] == '-';
            *p = q + n;
            let v = if word.starts_with('i') { f64::INFINITY } else { f64::NAN };
            return Some(if neg { -v } else { v });
        }
    }
    let mut digits = 0;
    while lim(q) && inp[q].is_ascii_digit() {
        q += 1;
        digits += 1;
    }
    if lim(q) && inp[q] == '.' {
        q += 1;
        while lim(q) && inp[q].is_ascii_digit() {
            q += 1;
            digits += 1;
        }
    }
    if digits == 0 {
        return None;
    }
    if lim(q) && matches!(inp[q], 'e' | 'E' | 'd' | 'D') {
        let mut e = q + 1;
        if lim(e) && matches!(inp[e], '+' | '-') {
            e += 1;
        }
        if lim(e) && inp[e].is_ascii_digit() {
            while lim(e) && inp[e].is_ascii_digit() {
                e += 1;
            }
            q = e;
        }
    }
    let text: String = inp[start..q].iter().map(|&c| if matches!(c, 'd' | 'D') { 'e' } else { c }).collect();
    let v = text.parse().ok()?;
    *p = q;
    Some(v)
}

/// C-style `scanf` over `text` with Octave semantics: the template is reapplied while input
/// remains, `%d %i %u %o %x %f %e %g %s %c %[...]` (with `*` suppression and widths) are
/// supported, and reading stops after `max` values.
pub fn scanf(text: &str, fmt: &str, max: Option<usize>) -> ScanOutput {
    let items = scan_items(fmt);
    let inp: Vec<char> = text.chars().collect();
    let nconv = items.iter().filter(|i| matches!(i, ScanItem::Conv { .. })).count();
    let assigning: Vec<char> = items.iter().filter_map(|i| match i { ScanItem::Conv { suppress: false, kind, .. } => Some(*kind), _ => None }).collect();
    let chars_only = !assigning.is_empty() && assigning.iter().all(|k| matches!(k, 's' | 'c' | '['));
    let max = max.unwrap_or(usize::MAX);
    let (mut p, mut values, mut count, mut mismatch) = (0usize, vec![], 0usize, false);
    let skip_ws = |p: &mut usize| {
        while *p < inp.len() && inp[*p].is_whitespace() {
            *p += 1;
        }
    };
    'outer: loop {
        let pass_start = p;
        for item in &items {
            match item {
                ScanItem::Space => skip_ws(&mut p),
                ScanItem::Lit(c) => {
                    if p < inp.len() && inp[p] == *c {
                        p += 1;
                    } else {
                        mismatch = p < inp.len();
                        break 'outer;
                    }
                }
                ScanItem::Conv { suppress, width, kind, set } => {
                    if values.len() >= max {
                        break 'outer;
                    }
                    let w = width.unwrap_or(usize::MAX);
                    if !matches!(kind, 'c' | '[') {
                        skip_ws(&mut p);
                    }
                    let mut got: Vec<f64> = vec![];
                    let ok = match kind {
                        'd' | 'u' | 'i' => scan_int(&inp, &mut p, w, 10).map(|v| got.push(v)).is_some(),
                        'o' => scan_int(&inp, &mut p, w, 8).map(|v| got.push(v)).is_some(),
                        'x' | 'X' => scan_int(&inp, &mut p, w, 16).map(|v| got.push(v)).is_some(),
                        'f' | 'e' | 'g' | 'E' | 'G' | 'a' => scan_float(&inp, &mut p, w).map(|v| got.push(v)).is_some(),
                        's' => {
                            let start = p;
                            while p < inp.len() && p - start < w && !inp[p].is_whitespace() {
                                got.push(inp[p] as u32 as f64);
                                p += 1;
                            }
                            p > start
                        }
                        'c' => {
                            let n = width.unwrap_or(1);
                            let start = p;
                            while p < inp.len() && p - start < n {
                                got.push(inp[p] as u32 as f64);
                                p += 1;
                            }
                            p > start
                        }
                        '[' => {
                            let (negate, chars) = set.as_ref().unwrap();
                            let start = p;
                            while p < inp.len() && p - start < w && (chars.contains(&inp[p]) != *negate) {
                                got.push(inp[p] as u32 as f64);
                                p += 1;
                            }
                            p > start
                        }
                        _ => false,
                    };
                    if !ok {
                        mismatch = p < inp.len();
                        break 'outer;
                    }
                    if !suppress {
                        values.extend(got);
                        count += 1;
                    }
                }
            }
        }
        if nconv == 0 || p == pass_start || p >= inp.len() {
            break;
        }
    }
    values.truncate(max);
    let consumed = inp[..p].iter().map(|c| c.len_utf8()).sum();
    ScanOutput { values, chars_only, count, consumed, mismatch }
}

/// One column of a [`textscan`] result.
#[derive(Debug, Clone, PartialEq)]
pub enum ScanColumn {
    Num(Vec<f64>),
    Str(Vec<String>),
}

/// Options for [`textscan`].
#[derive(Debug, Clone, PartialEq)]
pub struct TextScanOptions {
    /// Field delimiters; empty means whitespace-separated fields.
    pub delimiter: Vec<String>,
    pub header_lines: usize,
    pub multiple_delims_as_one: bool,
    pub comment_style: Option<String>,
    /// Value for empty numeric fields.
    pub empty_value: f64,
    /// Number of times to apply the format (`None` = until the input ends).
    pub repeat: Option<usize>,
}

impl Default for TextScanOptions {
    fn default() -> Self {
        TextScanOptions { delimiter: vec![], header_lines: 0, multiple_delims_as_one: false, comment_style: None, empty_value: f64::NAN, repeat: None }
    }
}

enum TsItem {
    Lit(String),
    Conv { skip: bool, kind: char },
}

fn textscan_items(fmt: &str) -> Vec<TsItem> {
    let f: Vec<char> = format::unescape(fmt).chars().collect();
    let mut items = vec![];
    let mut i = 0;
    while i < f.len() {
        if f[i].is_whitespace() {
            i += 1;
            continue;
        }
        if f[i] == '%' && i + 1 < f.len() {
            i += 1;
            let skip = f[i] == '*';
            if skip {
                i += 1;
            }
            while i < f.len() && (f[i].is_ascii_digit() || f[i] == '.') {
                i += 1;
            }
            let Some(&kind) = f.get(i) else { break };
            i += 1;
            if kind == '[' {
                while i < f.len() && f[i] != ']' {
                    i += 1;
                }
                i += 1;
            }
            while i < f.len() && f[i].is_ascii_digit() {
                i += 1;
            }
            let kind = match kind {
                'd' | 'u' => 'd',
                'f' | 'n' => 'f',
                'q' => 'q',
                's' | 'c' | '[' => 's',
                other => other,
            };
            items.push(TsItem::Conv { skip, kind });
            continue;
        }
        let start = i;
        while i < f.len() && !f[i].is_whitespace() && f[i] != '%' {
            i += 1;
        }
        items.push(TsItem::Lit(f[start..i].iter().collect()));
    }
    items
}

/// Basic Octave `textscan`/`strread`: splits `text` into fields (by `delimiter`, else
/// whitespace) and assigns them cyclically to the `%f %d %u %n %s %q` conversions of `fmt`
/// (`%*...` skips a field, literal text is stripped from the field). Returns the columns and
/// the number of bytes consumed.
pub fn textscan(text: &str, fmt: &str, opts: &TextScanOptions) -> Result<(Vec<ScanColumn>, usize)> {
    let mut fields: Vec<(String, usize)> = vec![];
    let mut offset = 0;
    let mut skipped = 0;
    for raw in text.split_inclusive('\n') {
        offset += raw.len();
        if skipped < opts.header_lines {
            skipped += 1;
            continue;
        }
        let mut line = raw.trim_end_matches(['\n', '\r']);
        if let Some(cs) = &opts.comment_style {
            if let Some(k) = line.find(cs.as_str()) {
                line = &line[..k];
            }
        }
        if line.trim().is_empty() {
            continue;
        }
        if opts.delimiter.is_empty() {
            fields.extend(line.split_whitespace().map(|f| (f.to_string(), offset)));
        } else {
            let mut parts: Vec<String> = vec![line.to_string()];
            for d in &opts.delimiter {
                parts = parts.iter().flat_map(|p| p.split(d.as_str()).map(str::to_string).collect::<Vec<_>>()).collect();
            }
            let parts: Vec<String> = parts.into_iter().map(|p| p.trim().to_string()).collect();
            let n = parts.len();
            for (k, p) in parts.into_iter().enumerate() {
                if p.is_empty() && (opts.multiple_delims_as_one || k + 1 == n) {
                    continue;
                }
                fields.push((p, offset));
            }
        }
    }
    let mut items = textscan_items(fmt);
    if !items.iter().any(|i| matches!(i, TsItem::Conv { .. })) {
        let first_line_fields = fields.first().map_or(1, |(_, off)| fields.iter().filter(|(_, o)| o == off).count());
        items = (0..first_line_fields.max(1)).map(|_| TsItem::Conv { skip: false, kind: 'f' }).collect();
    }
    let mut cols: Vec<ScanColumn> = items
        .iter()
        .filter_map(|i| match i {
            TsItem::Conv { skip: false, kind } => Some(if matches!(kind, 's' | 'q') { ScanColumn::Str(vec![]) } else { ScanColumn::Num(vec![]) }),
            _ => None,
        })
        .collect();
    let mut k = 0;
    let mut consumed = 0;
    let mut cycles = 0;
    'outer: while k < fields.len() {
        if opts.repeat.is_some_and(|r| cycles >= r) {
            break;
        }
        let mut col = 0;
        for item in &items {
            match item {
                TsItem::Lit(lit) => {
                    if let Some((f, _)) = fields.get_mut(k) {
                        if f == lit {
                            k += 1;
                        } else if let Some(rest) = f.strip_prefix(lit.as_str()) {
                            *f = rest.to_string();
                        }
                    }
                }
                TsItem::Conv { skip, kind } => {
                    let Some((f, off)) = fields.get(k) else { break 'outer };
                    let num = if matches!(kind, 's' | 'q') {
                        None
                    } else if f.is_empty() {
                        Some(opts.empty_value)
                    } else {
                        match parse_number(f) {
                            Some(v) => Some(if *kind == 'd' { v.trunc() } else { v }),
                            None => break 'outer,
                        }
                    };
                    if !skip {
                        match (&mut cols[col], num) {
                            (ScanColumn::Num(v), Some(x)) => v.push(x),
                            (ScanColumn::Str(v), _) => {
                                let s = if *kind == 'q' { f.trim_matches('"').to_string() } else { f.clone() };
                                v.push(s);
                            }
                            _ => {}
                        }
                        col += 1;
                    }
                    consumed = *off;
                    k += 1;
                }
            }
        }
        cycles += 1;
    }
    if k >= fields.len() && opts.repeat.is_none() {
        consumed = text.len();
    }
    Ok((cols, consumed))
}

// ---------------------------------------------------------------------------------------------
// Binary precisions (fread / fwrite)
// ---------------------------------------------------------------------------------------------

/// Element type of binary file data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    U64,
    I64,
    F32,
    F64,
    Char,
}

impl Precision {
    /// Size of one element in bytes.
    pub fn size(self) -> usize {
        match self {
            Precision::U8 | Precision::I8 | Precision::Char => 1,
            Precision::U16 | Precision::I16 => 2,
            Precision::U32 | Precision::I32 | Precision::F32 => 4,
            Precision::U64 | Precision::I64 | Precision::F64 => 8,
        }
    }

    /// Parses an Octave precision name such as `uint8`, `int32`, `float64` or `char`.
    pub fn from_name(s: &str) -> Option<Precision> {
        Some(match s.trim() {
            "uint8" | "uchar" | "unsigned char" => Precision::U8,
            "int8" | "schar" | "signed char" | "integer*1" => Precision::I8,
            "uint16" | "ushort" | "unsigned short" => Precision::U16,
            "int16" | "short" | "integer*2" => Precision::I16,
            "uint32" | "uint" | "ulong" | "unsigned int" | "unsigned long" => Precision::U32,
            "int32" | "int" | "long" | "integer*4" => Precision::I32,
            "uint64" => Precision::U64,
            "int64" | "integer*8" => Precision::I64,
            "single" | "float32" | "float" | "real*4" => Precision::F32,
            "double" | "float64" | "real*8" => Precision::F64,
            "char" | "char*1" => Precision::Char,
            _ => return None,
        })
    }

    fn saturate(self, x: f64) -> f64 {
        let (lo, hi) = match self {
            Precision::U8 | Precision::Char => (0.0, 255.0),
            Precision::I8 => (-128.0, 127.0),
            Precision::U16 => (0.0, 65535.0),
            Precision::I16 => (-32768.0, 32767.0),
            Precision::U32 => (0.0, 4294967295.0),
            Precision::I32 => (-2147483648.0, 2147483647.0),
            Precision::U64 => (0.0, u64::MAX as f64),
            Precision::I64 => (i64::MIN as f64, i64::MAX as f64),
            Precision::F32 | Precision::F64 => return x,
        };
        if x.is_nan() { 0.0 } else { x.round().clamp(lo, hi) }
    }
}

/// Parsed `fread` precision: input element type, output type (`char` gives text) and the
/// `N*` block count.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrecisionSpec {
    pub input: Precision,
    pub output: Precision,
    pub block: usize,
}

/// Parses `"type"`, `"*type"`, `"in=>out"` and `"N*type"` precision strings.
pub fn parse_precision(s: &str) -> Result<PrecisionSpec> {
    let bad = || Error::new(format!("fread: invalid PRECISION specified: '{s}'"));
    let mut t = s.trim();
    let mut block = 1;
    if let Some((n, rest)) = t.split_once('*') {
        if let Ok(b) = n.trim().parse::<usize>() {
            block = b;
            t = rest;
        }
    }
    if let Some(rest) = t.strip_prefix('*') {
        let p = Precision::from_name(rest).ok_or_else(bad)?;
        return Ok(PrecisionSpec { input: p, output: p, block });
    }
    if let Some((a, b)) = t.split_once("=>") {
        let input = Precision::from_name(a).ok_or_else(bad)?;
        let output = Precision::from_name(b).ok_or_else(bad)?;
        return Ok(PrecisionSpec { input, output, block });
    }
    let input = Precision::from_name(t).ok_or_else(bad)?;
    Ok(PrecisionSpec { input, output: Precision::F64, block })
}

/// Decodes little-endian binary data; trailing bytes that do not fill an element are ignored.
pub fn decode_binary(bytes: &[u8], p: Precision) -> Vec<f64> {
    bytes
        .chunks_exact(p.size())
        .map(|b| match p {
            Precision::U8 | Precision::Char => b[0] as f64,
            Precision::I8 => b[0] as i8 as f64,
            Precision::U16 => u16::from_le_bytes([b[0], b[1]]) as f64,
            Precision::I16 => i16::from_le_bytes([b[0], b[1]]) as f64,
            Precision::U32 => u32::from_le_bytes(b.try_into().unwrap()) as f64,
            Precision::I32 => i32::from_le_bytes(b.try_into().unwrap()) as f64,
            Precision::U64 => u64::from_le_bytes(b.try_into().unwrap()) as f64,
            Precision::I64 => i64::from_le_bytes(b.try_into().unwrap()) as f64,
            Precision::F32 => f32::from_le_bytes(b.try_into().unwrap()) as f64,
            Precision::F64 => f64::from_le_bytes(b.try_into().unwrap()),
        })
        .collect()
}

/// Encodes values as little-endian binary data; integer types round and saturate (NaN -> 0).
pub fn encode_binary(values: &[f64], p: Precision) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * p.size());
    for &x in values {
        let x = p.saturate(x);
        match p {
            Precision::U8 | Precision::Char => out.push(x as u8),
            Precision::I8 => out.push(x as i8 as u8),
            Precision::U16 => out.extend((x as u16).to_le_bytes()),
            Precision::I16 => out.extend((x as i16).to_le_bytes()),
            Precision::U32 => out.extend((x as u32).to_le_bytes()),
            Precision::I32 => out.extend((x as i32).to_le_bytes()),
            Precision::U64 => out.extend((x as u64).to_le_bytes()),
            Precision::I64 => out.extend((x as i64).to_le_bytes()),
            Precision::F32 => out.extend((x as f32).to_le_bytes()),
            Precision::F64 => out.extend(x.to_le_bytes()),
        }
    }
    out
}

/// Shapes `fread`/`fscanf` data for a size argument: `rows = None` gives a column vector;
/// with `cols = None` (Inf) the last column is zero padded.
pub fn shape_read(values: &[f64], rows: Option<usize>, cols: Option<usize>) -> Matrix {
    match rows {
        None => Matrix::from_shape_vec((values.len(), 1), values.to_vec()).unwrap(),
        Some(0) => Matrix::zeros((0, cols.unwrap_or(0))),
        Some(r) => {
            let n = values.len();
            let c = match cols {
                Some(c) => c.min(n.div_ceil(r)),
                None => n.div_ceil(r),
            };
            if n == 0 {
                return Matrix::zeros((r.min(n), 0));
            }
            let (r, c) = if c == 1 && n < r && cols.is_none() { (n, 1) } else { (r, c) };
            Matrix::from_shape_fn((r, c), |(i, j)| values.get(j * r + i).copied().unwrap_or(0.0))
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------------------------

fn elementwise(name: &str, args: &[Matrix], f: impl Fn(&[f64]) -> Result<f64>) -> Result<Matrix> {
    let shape = args.iter().find(|a| a.len() != 1).map_or((1, 1), |a| a.dim());
    if args.iter().any(|a| a.len() != 1 && a.dim() != shape) {
        return Err(Error::new(format!("{name}: all inputs must be scalars or arrays of the same size")));
    }
    let mut out = Matrix::zeros(shape);
    let mut buf = vec![0.0; args.len()];
    for ((i, j), o) in out.indexed_iter_mut() {
        for (k, a) in args.iter().enumerate() {
            buf[k] = if a.len() == 1 { a[[0, 0]] } else { a[[i, j]] };
        }
        *o = f(&buf)?;
    }
    Ok(out)
}

fn vec_rows(vs: &[[f64; 6]]) -> Matrix {
    Matrix::from_shape_fn((vs.len(), 6), |(i, j)| vs[i][j])
}

fn column_major(m: &Matrix) -> Vec<f64> {
    m.t().iter().copied().collect()
}

/// Name-based dispatcher used by [crate::builtin::call] for the numeric date functions
/// (`datenum`, `datevec`, `weekday`, `eomday`, `is_leap_year`, `calendar`, `clock`, `now`,
/// `etime`). Returns Ok(None) for names this module does not implement.
pub fn dispatch(name: &str, args: &[Matrix], nargout: usize) -> Result<Option<Vec<Matrix>>> {
    let one = |m: Matrix| Ok(Some(vec![m]));
    match name {
        "datenum" => {
            if args.is_empty() {
                return Err(Error::new("Invalid call to datenum"));
            }
            let days = if args.len() == 1 {
                let m = &args[0];
                if !(3..=6).contains(&m.ncols()) {
                    return Err(Error::new("datenum: expected date vector containing [YEAR, MONTH, DAY, HOUR, MINUTE, SECOND]"));
                }
                let v: Vec<f64> = m.rows().into_iter().map(|r| datenum_vec(r.as_slice().unwrap_or(&r.to_vec()))).collect();
                Matrix::from_shape_vec((v.len(), 1), v).unwrap()
            } else {
                elementwise(name, args, |v| Ok(datenum_vec(v)))?
            };
            if nargout >= 2 {
                return Ok(Some(vec![days.clone(), days.mapv(|d| d * 86400.0)]));
            }
            one(days)
        }
        "datevec" => {
            let Some(m) = args.first() else { return Err(Error::new("Invalid call to datevec")) };
            let vs: Vec<[f64; 6]> = column_major(m).into_iter().map(datevec).collect();
            if nargout <= 1 {
                return one(vec_rows(&vs));
            }
            let parts = (0..nargout.min(6)).map(|k| Matrix::from_shape_vec((vs.len(), 1), vs.iter().map(|v| v[k]).collect()).unwrap()).collect();
            Ok(Some(parts))
        }
        "weekday" => {
            let Some(m) = args.first() else { return Err(Error::new("Invalid call to weekday")) };
            let n = m.mapv(|d| weekday(d) as f64);
            if nargout >= 2 {
                let long = args.get(1).is_some_and(|a| a.iter().copied().eq("long".chars().map(|c| c as u32 as f64)));
                let names: Vec<&str> = column_major(m).into_iter().map(|d| weekday_name(weekday(d), long)).collect();
                let width = names.iter().map(|s| s.len()).max().unwrap_or(0);
                let codes = Matrix::from_shape_fn((names.len(), width), |(i, j)| names[i].as_bytes().get(j).map_or(32.0, |&b| b as f64));
                return Ok(Some(vec![n, codes]));
            }
            one(n)
        }
        "eomday" => {
            if args.len() != 2 {
                return Err(Error::new("Invalid call to eomday"));
            }
            one(elementwise(name, args, |v| eomday(v[0], v[1]))?)
        }
        "is_leap_year" => {
            let y = match args.first() {
                Some(m) => m.clone(),
                None => crate::scalar(clock()[0]),
            };
            one(y.mapv(|y| if is_leap_year(y) { 1.0 } else { 0.0 }))
        }
        "calendar" => {
            let (y, m) = match args {
                [] => {
                    let c = clock();
                    (c[0], c[1])
                }
                [d] => {
                    let v = datevec(crate::as_scalar(d)?);
                    (v[0], v[1])
                }
                [y, m] => (crate::as_scalar(y)?, crate::as_scalar(m)?),
                _ => return Err(Error::new("Invalid call to calendar")),
            };
            one(calendar(y, m)?)
        }
        "clock" => {
            let c = clock();
            one(crate::row(c.to_vec()))
        }
        "now" if args.is_empty() => one(crate::scalar(now())),
        "etime" => {
            if args.len() != 2 || args.iter().any(|a| a.len() != 6) {
                return Err(Error::new("etime: T0 and T1 must be 6-element date vectors"));
            }
            let (t0, t1) = (column_major(&args[0]), column_major(&args[1]));
            let d1 = datenum(t1[0], t1[1], t1[2], 0.0, 0.0, 0.0) - datenum(t0[0], t0[1], t0[2], 0.0, 0.0, 0.0);
            let secs = d1 * 86400.0 + (t1[3] - t0[3]) * 3600.0 + (t1[4] - t0[4]) * 60.0 + (t1[5] - t0[5]);
            one(crate::scalar(secs))
        }
        _ => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn datenum_and_datevec_round_trip() {
        assert_eq!(datenum(2024.0, 1.0, 1.0, 0.0, 0.0, 0.0), 739252.0);
        assert_eq!(datenum(2000.0, 1.0, 1.0, 0.0, 0.0, 0.0), 730486.0);
        assert_eq!(datenum(1970.0, 1.0, 1.0, 0.0, 0.0, 0.0), UNIX_EPOCH_DATENUM);
        assert_eq!(datenum(2023.0, 13.0, 1.0, 0.0, 0.0, 0.0), 739252.0);
        assert_eq!(datenum(2024.0, 1.0, 1.0, 12.0, 0.0, 0.0), 739252.5);
        assert_eq!(datevec(739252.5), [2024.0, 1.0, 1.0, 12.0, 0.0, 0.0]);
        assert_eq!(datevec(datenum(2024.0, 2.0, 29.0, 13.0, 45.0, 30.0)), [2024.0, 2.0, 29.0, 13.0, 45.0, 30.0]);
        assert_eq!(datevec(datenum(1999.0, 12.0, 31.0, 23.0, 59.0, 59.0)), [1999.0, 12.0, 31.0, 23.0, 59.0, 59.0]);
    }

    #[test]
    fn calendar_helpers() {
        assert!(is_leap_year(2000.0) && is_leap_year(2024.0) && !is_leap_year(1900.0) && !is_leap_year(2023.0));
        assert_eq!(eomday(2024.0, 2.0).unwrap(), 29.0);
        assert_eq!(eomday(2023.0, 2.0).unwrap(), 28.0);
        assert!(eomday(2023.0, 13.0).is_err());
        assert_eq!(weekday(739252.0), 2);
        assert_eq!(weekday_name(2, false), "Mon");
        assert_eq!(weekday_name(1, true), "Sunday");
        let c = calendar(2000.0, 1.0).unwrap();
        assert_eq!(c[[0, 6]], 1.0);
        assert_eq!(c[[5, 1]], 31.0);
        let t = calendar_text(2000.0, 1.0, None).unwrap();
        assert!(t.starts_with("                    Jan 2000\n     S     M    Tu"));
        assert!(t.lines().nth(2).unwrap().ends_with("     1"));
        assert_eq!(addtodate(739252.0, 1.0, "month").unwrap(), datenum(2024.0, 2.0, 1.0, 0.0, 0.0, 0.0));
        assert_eq!(addtodate(739252.0, -1.0, "month").unwrap(), datenum(2023.0, 12.0, 1.0, 0.0, 0.0, 0.0));
        assert_eq!(addtodate(739252.0, 2.0, "week").unwrap(), 739266.0);
        assert!(addtodate(1.0, 1.0, "fortnight").is_err());
    }

    #[test]
    fn datestr_formats() {
        let v = [2024.0, 3.0, 5.0, 14.0, 7.0, 9.25];
        assert_eq!(datestr(v, std_format(0).unwrap()), "05-Mar-2024 14:07:09");
        assert_eq!(datestr(v, std_format(1).unwrap()), "05-Mar-2024");
        assert_eq!(datestr(v, std_format(2).unwrap()), "03/05/24");
        assert_eq!(datestr(v, std_format(14).unwrap()), " 2:07:09 PM");
        assert_eq!(datestr(v, std_format(29).unwrap()), "2024-03-05");
        assert_eq!(datestr(v, std_format(30).unwrap()), "20240305T140709");
        assert_eq!(datestr(v, "dddd mmmm dd, yyyy HH:MM:SS.FFF"), "Tuesday March 05, 2024 14:07:09.250");
        assert_eq!(datestr(v, "QQ-YYYY ddd m d"), "Q1-2024 Tue M T");
        assert_eq!(default_format(&[[2024.0, 1.0, 1.0, 0.0, 0.0, 0.0]]), 1);
    }

    #[test]
    fn date_parsing() {
        assert_eq!(parse_date("05-Mar-2024 14:07:09", None, 2026.0), Some([2024.0, 3.0, 5.0, 14.0, 7.0, 9.0]));
        assert_eq!(parse_date("2024-03-05", None, 2026.0), Some([2024.0, 3.0, 5.0, 0.0, 0.0, 0.0]));
        assert_eq!(parse_date("03/05/2024", None, 2026.0), Some([2024.0, 3.0, 5.0, 0.0, 0.0, 0.0]));
        assert_eq!(parse_date("03/05/24", None, 2026.0), Some([2024.0, 3.0, 5.0, 0.0, 0.0, 0.0]));
        assert_eq!(parse_date("10:30 PM", None, 2026.0), Some([2026.0, 1.0, 1.0, 22.0, 30.0, 0.0]));
        assert_eq!(parse_date("2024/12/25", Some("yyyy/mm/dd"), 2026.0), Some([2024.0, 12.0, 25.0, 0.0, 0.0, 0.0]));
        assert_eq!(parse_date("not a date", None, 2026.0), None);
        assert!(is_datevec(&crate::row(vec![2024.0, 1.0, 2.0])));
        assert!(!is_datevec(&crate::row(vec![739252.0, 5.0, 40.0])));
    }

    #[test]
    fn delimited_text() {
        let m = dlmread_text("1,2,3\n4,,6\n7,8\n", None, 0, 0, None, None, 0.0);
        assert_eq!(m, crate::from_rows(vec![vec![1.0, 2.0, 3.0], vec![4.0, 0.0, 6.0], vec![7.0, 8.0, 0.0]]).unwrap());
        let m = dlmread_text("a b c\n1 2 3\n4 5 6\n", Some(' '), 1, 1, None, None, 0.0);
        assert_eq!(m, crate::from_rows(vec![vec![2.0, 3.0], vec![5.0, 6.0]]).unwrap());
        assert_eq!(dlmread_text("1\t2\n3\t4\n", None, 0, 0, Some(0), Some(0), 0.0), crate::scalar(1.0));
        assert_eq!(parse_range("B2..C3"), Some((1, 1, 2, 2)));
        assert_eq!(parse_range("AA10:AB11"), Some((9, 26, 10, 27)));
        let m = crate::from_rows(vec![vec![1.0, 2.5], vec![-3.0, 1e10]]).unwrap();
        assert_eq!(dlmwrite_text(&m, ",", "%.16g", "\n"), "1,2.5\n-3,10000000000\n");
        assert_eq!(ascii_text(&crate::row(vec![1.0, -2.0]), false, false), " 1.00000000e+00 -2.00000000e+00\n");
        assert_eq!(parse_ascii("% comment\n1 2\n3, 4\n").unwrap(), crate::from_rows(vec![vec![1.0, 2.0], vec![3.0, 4.0]]).unwrap());
        assert!(parse_ascii("1 2\n3\n").is_err());
    }

    #[test]
    fn octave_text_round_trip() {
        let vars = vec![
            ("x".to_string(), TextValue::Real(crate::scalar(3.5))),
            ("m".to_string(), TextValue::Real(crate::from_rows(vec![vec![1.0, f64::INFINITY], vec![1e-9, -2.0]]).unwrap())),
            ("e".to_string(), TextValue::Real(Matrix::zeros((0, 3)))),
            ("s".to_string(), TextValue::Text(vec!["hello world".into()])),
            ("z".to_string(), TextValue::Complex(CMatrix { re: crate::row(vec![1.0, 2.0]), im: crate::row(vec![-1.0, 0.5]) })),
            (
                "c".to_string(),
                TextValue::Cell { rows: 1, cols: 2, data: vec![TextValue::Real(crate::scalar(1.0)), TextValue::Text(vec!["ab".into()])] },
            ),
            (
                "st".to_string(),
                TextValue::Struct { rows: 1, cols: 1, fields: vec![("a".into(), vec![TextValue::Real(crate::scalar(2.0))])] },
            ),
            (
                "sa".to_string(),
                TextValue::Struct {
                    rows: 1,
                    cols: 2,
                    fields: vec![("k".into(), vec![TextValue::Real(crate::scalar(1.0)), TextValue::Text(vec!["q".into()])])],
                },
            ),
        ];
        let text: String = vars.iter().map(|(n, v)| encode_var(n, v)).collect();
        assert!(text.contains("# name: x\n# type: scalar\n3.5\n"));
        assert!(text.contains("# type: matrix\n# rows: 2\n# columns: 2\n 1 Inf\n 1e-9 -2\n"));
        assert!(is_octave_text(&text));
        assert_eq!(decode_text(&text).unwrap(), vars);
        let octave = "# Created by Octave\n# name: r\n# type: range\n# base, limit, increment\n1 3 1\n\n\n# name: b\n# type: bool\n1\n";
        let d = decode_text(octave).unwrap();
        assert_eq!(d[0].1, TextValue::Real(crate::row(vec![1.0, 2.0, 3.0])));
        assert_eq!(d[1].1, TextValue::Real(crate::scalar(1.0)));
    }

    #[test]
    fn scanf_engine() {
        let r = scanf("1 2 3.5 abc", "%f", None);
        assert_eq!(r.values, vec![1.0, 2.0, 3.5]);
        assert_eq!(r.count, 3);
        assert!(r.mismatch);
        let r = scanf("x=10, y=20", "x=%d, y=%d", None);
        assert_eq!(r.values, vec![10.0, 20.0]);
        let r = scanf("hello world", "%s", None);
        assert!(r.chars_only);
        assert_eq!(r.values.len(), 10);
        let r = scanf("1,2,3,4,5", "%d,", Some(3));
        assert_eq!(r.values, vec![1.0, 2.0, 3.0]);
        assert_eq!(scanf("ff 0x10", "%x", None).values, vec![255.0, 16.0]);
        assert_eq!(scanf("12345", "%2d", None).values, vec![12.0, 34.0, 5.0]);
        assert_eq!(scanf("a1b2", "%*c%d", None).values, vec![1.0, 2.0]);
        assert_eq!(scanf("-Inf NaN", "%f", None).values[0], f64::NEG_INFINITY);
        let r = scanf("1 2\n3", "%d", None);
        assert_eq!(r.consumed, 5);
        assert!(!r.mismatch);
    }

    #[test]
    fn textscan_engine() {
        let opts = TextScanOptions { delimiter: vec![",".into()], header_lines: 1, ..Default::default() };
        let (cols, used) = textscan("name,a,b\nx,1,2\ny,3,\n", "%s %f %f", &opts).unwrap();
        assert_eq!(cols[0], ScanColumn::Str(vec!["x".into(), "y".into()]));
        assert_eq!(cols[1], ScanColumn::Num(vec![1.0, 3.0]));
        assert_eq!(cols[2], ScanColumn::Num(vec![2.0]));
        assert_eq!(used, 20);
        let (cols, _) = textscan("1 2 3\n4 5 6\n", "", &TextScanOptions::default()).unwrap();
        assert_eq!(cols.len(), 3);
        assert_eq!(cols[2], ScanColumn::Num(vec![3.0, 6.0]));
        let (cols, _) = textscan("a 1 b 2", "%*s %d", &TextScanOptions::default()).unwrap();
        assert_eq!(cols, vec![ScanColumn::Num(vec![1.0, 2.0])]);
    }

    #[test]
    fn binary_precisions() {
        let p = parse_precision("int16").unwrap();
        assert_eq!((p.input, p.output), (Precision::I16, Precision::F64));
        assert_eq!(parse_precision("*uint8").unwrap().output, Precision::U8);
        assert_eq!(parse_precision("uint8=>char").unwrap().output, Precision::Char);
        assert_eq!(parse_precision("4*float32").unwrap().block, 4);
        assert!(parse_precision("bogus").is_err());
        for p in [Precision::U8, Precision::I8, Precision::U16, Precision::I16, Precision::U32, Precision::I32, Precision::I64, Precision::F32, Precision::F64] {
            let vals = [0.0, 1.0, 100.0];
            assert_eq!(decode_binary(&encode_binary(&vals, p), p), vals.to_vec());
        }
        assert_eq!(decode_binary(&encode_binary(&[300.0, -5.0, 2.6], Precision::U8), Precision::U8), vec![255.0, 0.0, 3.0]);
        assert_eq!(decode_binary(&encode_binary(&[-1.0], Precision::I32), Precision::I32), vec![-1.0]);
        assert_eq!(shape_read(&[1.0, 2.0, 3.0], Some(2), None), crate::from_rows(vec![vec![1.0, 3.0], vec![2.0, 0.0]]).unwrap());
        assert_eq!(shape_read(&[1.0, 2.0, 3.0], None, None).dim(), (3, 1));
    }

    #[test]
    fn dispatch_numeric_dates() {
        let r = dispatch("datenum", &[crate::scalar(2024.0), crate::scalar(1.0), crate::row(vec![1.0, 2.0])], 1).unwrap().unwrap();
        assert_eq!(r[0], crate::row(vec![739252.0, 739253.0]));
        let r = dispatch("datevec", &[crate::scalar(739252.5)], 1).unwrap().unwrap();
        assert_eq!(r[0], crate::row(vec![2024.0, 1.0, 1.0, 12.0, 0.0, 0.0]));
        let r = dispatch("etime", &[crate::row(vec![2023.0, 12.0, 31.0, 23.0, 59.0, 0.0]), crate::row(vec![2024.0, 1.0, 1.0, 0.0, 1.0, 0.0])], 1);
        assert_eq!(r.unwrap().unwrap()[0], crate::scalar(120.0));
        assert!(dispatch("datenum", &[crate::scalar(5.0)], 1).is_err());
        assert!(dispatch("nonexistent", &[], 1).unwrap().is_none());
    }
}
