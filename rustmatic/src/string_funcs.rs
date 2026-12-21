//! Octave-style string functions as plain Rust APIs.
//!
//! Strings are handled as `&str`/`String` and indexed by Unicode scalar values (`char`), so
//! 1-based positions reported here count characters, not bytes. Octave "char matrices" are
//! represented as `Vec<String>` rows. Number conversions accept/return [`Matrix`] values and
//! iterate matrices in Octave's column-major order.
//!
//! Regular expressions are implemented on top of the `regex` crate. Octave/PCRE patterns are
//! translated (named groups, `\<`/`\>` word anchors, literal braces); PCRE-only constructs
//! that the `regex` crate cannot express (lookaround, backreferences, atomic groups,
//! possessive quantifiers, recursion, conditionals, branch reset) are rejected with an error.

use crate::{Error, Matrix, Result};
use regex::{Regex, RegexBuilder};

// ---------------------------------------------------------------------------------------------
// Base conversion
// ---------------------------------------------------------------------------------------------

const DEFAULT_SYMBOLS: &str = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";

/// The base argument of [`dec2base`]/[`base2dec`]: a numeric radix (2..=36, digits
/// `0-9A-Z`) or an explicit string of digit symbols (`"01"`, `"abc"`, ...).
#[derive(Debug, Clone, PartialEq)]
pub enum BaseSpec {
    Radix(u32),
    Symbols(String),
}

fn base_symbols(fname: &str, base: &BaseSpec) -> Result<Vec<char>> {
    match base {
        BaseSpec::Radix(b) => {
            if !(2..=36).contains(b) {
                return Err(Error::new(format!(
                    "{fname}: BASE must be between 2 and 36, or a string of symbols"
                )));
            }
            Ok(DEFAULT_SYMBOLS.chars().take(*b as usize).collect())
        }
        BaseSpec::Symbols(s) => {
            let syms: Vec<char> = s.chars().collect();
            if syms.len() < 2 {
                return Err(Error::new(format!(
                    "{fname}: symbols representing digits must contain at least two characters"
                )));
            }
            if syms.iter().any(|c| c.is_whitespace()) {
                return Err(Error::new(format!(
                    "{fname}: whitespace characters are not valid symbols"
                )));
            }
            for (i, c) in syms.iter().enumerate() {
                if syms[..i].contains(c) {
                    return Err(Error::new(format!(
                        "{fname}: symbols representing digits must be unique"
                    )));
                }
            }
            Ok(syms)
        }
    }
}

fn column_major(d: &Matrix) -> impl Iterator<Item = f64> + '_ {
    d.t().into_iter().copied()
}

fn to_digits(mut v: u128, syms: &[char]) -> String {
    let b = syms.len() as u128;
    if v == 0 {
        return syms[0].to_string();
    }
    let mut out = Vec::new();
    while v > 0 {
        out.push(syms[(v % b) as usize]);
        v /= b;
    }
    out.iter().rev().collect()
}

fn pad_left_rows(rows: Vec<String>, len: Option<usize>, pad: char) -> Vec<String> {
    let width = rows
        .iter()
        .map(|r| r.chars().count())
        .max()
        .unwrap_or(0)
        .max(len.unwrap_or(0));
    rows.into_iter()
        .map(|r| {
            let n = r.chars().count();
            let mut s: String = std::iter::repeat_n(pad, width - n).collect();
            s.push_str(&r);
            s
        })
        .collect()
}

fn nonneg_integer(fname: &str, x: f64) -> Result<u128> {
    if !x.is_finite() || x < 0.0 || x.fract() != 0.0 || x >= 2f64.powi(128) {
        return Err(Error::new(format!(
            "{fname}: input must be real non-negative integers"
        )));
    }
    Ok(x as u128)
}

/// Converts non-negative integers to strings in an arbitrary base.
///
/// Octave: `dec2base (123, 3)` ⇒ `"11120"`, `dec2base (123, "aei")` ⇒ `"eeeia"`.
/// Every element of `d` (column-major order) yields one row; rows are left-padded with the
/// zero symbol to a common width that is at least `len`. Errors for negative or non-integer
/// input, an invalid base, or duplicated/whitespace symbols.
pub fn dec2base(d: &Matrix, base: &BaseSpec, len: Option<usize>) -> Result<Vec<String>> {
    let syms = base_symbols("dec2base", base)?;
    let rows = column_major(d)
        .map(|x| nonneg_integer("dec2base", x).map(|v| to_digits(v, &syms)))
        .collect::<Result<Vec<_>>>()?;
    Ok(pad_left_rows(rows, len, syms[0]))
}

/// Shared by `dec2bin`/`dec2hex`: negative inputs use two's complement in the smallest of
/// 8/16/32/64 bits that holds every negative element (Octave 7+ behaviour).
fn dec2radix_signed(fname: &str, d: &Matrix, radix: u32, len: Option<usize>) -> Result<Vec<String>> {
    let vals: Vec<f64> = column_major(d).collect();
    for &x in &vals {
        if !x.is_finite() || x.fract() != 0.0 {
            return Err(Error::new(format!("{fname}: input must be integers")));
        }
    }
    let min = vals.iter().copied().fold(0.0f64, f64::min);
    let bits = if min >= -128.0 {
        8
    } else if min >= -32768.0 {
        16
    } else if min >= -2147483648.0 {
        32
    } else if min >= -9223372036854775808.0 {
        64
    } else {
        return Err(Error::new(format!(
            "{fname}: negative input is out of range for a 64-bit integer"
        )));
    };
    let syms: Vec<char> = DEFAULT_SYMBOLS.chars().take(radix as usize).collect();
    let rows = vals
        .iter()
        .map(|&x| {
            let v = if x < 0.0 {
                let n = x as i128;
                ((1i128 << bits) + n) as u128
            } else {
                nonneg_integer(fname, x)?
            };
            Ok(to_digits(v, &syms))
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(pad_left_rows(rows, len, '0'))
}

/// Converts integers to binary strings, one row per element, left-padded with `'0'` to a
/// common width of at least `len`.
///
/// Octave: `dec2bin (5)` ⇒ `"101"`, `dec2bin ([1 5])` ⇒ `["001"; "101"]`,
/// `dec2bin (5, 6)` ⇒ `"000101"`. Negative numbers are returned in two's complement using the
/// smallest of 8/16/32/64 bits that fits all negative elements: `dec2bin (-5)` ⇒
/// `"11111011"`. Non-integer input is an error.
pub fn dec2bin(d: &Matrix, len: Option<usize>) -> Result<Vec<String>> {
    dec2radix_signed("dec2bin", d, 2, len)
}

/// Converts integers to upper-case hexadecimal strings (same layout rules as [`dec2bin`]).
///
/// Octave: `dec2hex (255)` ⇒ `"FF"`, `dec2hex ([1 255])` ⇒ `["01"; "FF"]`,
/// `dec2hex (-1)` ⇒ `"FF"` (two's complement).
pub fn dec2hex(d: &Matrix, len: Option<usize>) -> Result<Vec<String>> {
    dec2radix_signed("dec2hex", d, 16, len)
}

/// Converts strings of digits in `base` to numbers, returning an `n x 1` column.
///
/// Octave: `base2dec ("11120", 3)` ⇒ `123`, `base2dec ("yyyzx", "xyz")` ⇒ `123`.
/// Spaces anywhere in a row are ignored; for a numeric radix letters are case-insensitive;
/// a row containing any other invalid character converts to `NaN`.
pub fn base2dec(rows: &[String], base: &BaseSpec) -> Result<Matrix> {
    base2dec_named("base2dec", rows, base)
}

fn base2dec_named(fname: &str, rows: &[String], base: &BaseSpec) -> Result<Matrix> {
    let syms = base_symbols(fname, base)?;
    let upper = matches!(base, BaseSpec::Radix(_));
    let b = syms.len() as f64;
    let vals: Vec<f64> = rows
        .iter()
        .map(|row| {
            let mut acc = 0.0;
            for c in row.chars().filter(|&c| c != ' ') {
                let c = if upper { c.to_ascii_uppercase() } else { c };
                match syms.iter().position(|&s| s == c) {
                    Some(p) => acc = acc * b + p as f64,
                    None => return f64::NAN,
                }
            }
            acc
        })
        .collect();
    Ok(Matrix::from_shape_vec((vals.len(), 1), vals).expect("column shape"))
}

/// Converts binary strings to numbers (column vector, one value per row).
///
/// Octave: `bin2dec ("1110")` ⇒ `14`, `bin2dec ("1000 0001")` ⇒ `129` (spaces ignored),
/// `bin2dec ("12")` ⇒ `NaN`.
pub fn bin2dec(rows: &[String]) -> Matrix {
    base2dec_named("bin2dec", rows, &BaseSpec::Radix(2)).expect("valid radix")
}

/// Converts hexadecimal strings (case-insensitive) to numbers (column vector).
///
/// Octave: `hex2dec ("FF")` ⇒ `255`, `hex2dec (["12B"; "12b"])` ⇒ `[299; 299]`.
pub fn hex2dec(rows: &[String]) -> Matrix {
    base2dec_named("hex2dec", rows, &BaseSpec::Radix(16)).expect("valid radix")
}

// ---------------------------------------------------------------------------------------------
// Escapes
// ---------------------------------------------------------------------------------------------

/// Processes backslash escape sequences as in Octave double-quoted strings.
///
/// Supports `\\ \" \' \0 \a \b \f \n \r \t \v`, octal `\NNN` (1-3 digits) and hex `\xHH`
/// (1-2 digits). Unrecognised sequences convert to the escaped character (Octave warns and
/// does the same). Octave: `do_string_escapes ('a\tb')` ⇒ `"a<TAB>b"`.
pub fn do_string_escapes(s: &str) -> String {
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c != '\\' || i + 1 >= chars.len() {
            out.push(c);
            i += 1;
            continue;
        }
        let n = chars[i + 1];
        i += 2;
        match n {
            'a' => out.push('\x07'),
            'b' => out.push('\x08'),
            'f' => out.push('\x0c'),
            'n' => out.push('\n'),
            'r' => out.push('\r'),
            't' => out.push('\t'),
            'v' => out.push('\x0b'),
            '0'..='7' => {
                let mut v = n.to_digit(8).unwrap();
                let mut k = 0;
                while k < 2 && i < chars.len() && chars[i].is_digit(8) {
                    v = v * 8 + chars[i].to_digit(8).unwrap();
                    i += 1;
                    k += 1;
                }
                out.push(char::from_u32(v).unwrap_or('\0'));
            }
            'x' => {
                let mut v = 0;
                let mut k = 0;
                while k < 2 && i < chars.len() && chars[i].is_ascii_hexdigit() {
                    v = v * 16 + chars[i].to_digit(16).unwrap();
                    i += 1;
                    k += 1;
                }
                if k == 0 {
                    out.push('x');
                } else {
                    out.push(char::from_u32(v).unwrap_or('\0'));
                }
            }
            other => out.push(other),
        }
    }
    out
}

/// Inverse of [`do_string_escapes`]: renders control characters, `\` and `"` as escape
/// sequences. Octave: `undo_string_escapes ("a\nb")` ⇒ `'a\nb'`.
pub fn undo_string_escapes(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '\0' => out.push_str("\\0"),
            '\x07' => out.push_str("\\a"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\x0b' => out.push_str("\\v"),
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            c => out.push(c),
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// Regular expressions
// ---------------------------------------------------------------------------------------------

/// Output selectors accepted by Octave's `regexp` (`'start'`, `'end'`, `'tokenExtents'`,
/// `'match'`, `'tokens'`, `'names'`, `'split'`). When given, they reorder the outputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegexpOutput {
    Start,
    End,
    TokenExtents,
    Match,
    Tokens,
    Names,
    Split,
}

impl RegexpOutput {
    /// Octave's default output order: `[s, e, te, match, tokens, names, split]`.
    pub const DEFAULT_ORDER: [RegexpOutput; 7] = [
        RegexpOutput::Start,
        RegexpOutput::End,
        RegexpOutput::TokenExtents,
        RegexpOutput::Match,
        RegexpOutput::Tokens,
        RegexpOutput::Names,
        RegexpOutput::Split,
    ];
}

/// Matching options for [`regexp`]/[`regexprep`]. Defaults follow Octave: case-sensitive,
/// `dotall`, `stringanchors`, `literalspacing`, `noemptymatch`, all matches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RegexpOptions {
    /// `'once'`: only the first match is returned/replaced.
    pub once: bool,
    /// `'ignorecase'` (true) vs `'matchcase'` (false).
    pub ignorecase: bool,
    /// `'dotall'` (true, default) vs `'dotexceptnewline'` (false).
    pub dotall: bool,
    /// `'lineanchors'` (true) vs `'stringanchors'` (false, default).
    pub lineanchors: bool,
    /// `'freespacing'` (true) vs `'literalspacing'` (false, default).
    pub freespacing: bool,
    /// `'emptymatch'` (true) vs `'noemptymatch'` (false, default): whether zero-length
    /// matches are reported/replaced.
    pub emptymatch: bool,
}

impl Default for RegexpOptions {
    fn default() -> Self {
        RegexpOptions {
            once: false,
            ignorecase: false,
            dotall: true,
            lineanchors: false,
            freespacing: false,
            emptymatch: false,
        }
    }
}

impl RegexpOptions {
    /// Parses Octave option strings (case-insensitive). `ignorecase_default` is `true` for
    /// `regexpi`. Returns the options and any output selectors in the order given (empty
    /// means [`RegexpOutput::DEFAULT_ORDER`]). Unknown options produce
    /// `"<fname>: unknown option \"...\""`.
    pub fn parse<S: AsRef<str>>(
        fname: &str,
        args: &[S],
        ignorecase_default: bool,
    ) -> Result<(RegexpOptions, Vec<RegexpOutput>)> {
        let mut o = RegexpOptions {
            ignorecase: ignorecase_default,
            ..RegexpOptions::default()
        };
        let mut outs = Vec::new();
        for a in args {
            let a = a.as_ref();
            match a.to_ascii_lowercase().as_str() {
                "once" => o.once = true,
                "matchcase" => o.ignorecase = false,
                "ignorecase" => o.ignorecase = true,
                "dotall" => o.dotall = true,
                "dotexceptnewline" => o.dotall = false,
                "stringanchors" => o.lineanchors = false,
                "lineanchors" => o.lineanchors = true,
                "literalspacing" => o.freespacing = false,
                "freespacing" => o.freespacing = true,
                "noemptymatch" => o.emptymatch = false,
                "emptymatch" => o.emptymatch = true,
                "start" => outs.push(RegexpOutput::Start),
                "end" => outs.push(RegexpOutput::End),
                "tokenextents" => outs.push(RegexpOutput::TokenExtents),
                "match" => outs.push(RegexpOutput::Match),
                "tokens" => outs.push(RegexpOutput::Tokens),
                "names" => outs.push(RegexpOutput::Names),
                "split" => outs.push(RegexpOutput::Split),
                _ => return Err(Error::new(format!("{fname}: unknown option \"{a}\""))),
            }
        }
        Ok((o, outs))
    }
}

/// All outputs of Octave's `regexp`.
///
/// Positions are 1-based character indices; `end` is inclusive (a zero-length match at
/// position `p` has `end == p - 1`). With `once`, every vector holds at most one entry and
/// the caller should unwrap them (Octave returns plain values instead of cells).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct RegexpMatch {
    /// Start index of each match.
    pub start: Vec<usize>,
    /// Inclusive end index of each match.
    pub end: Vec<usize>,
    /// Per match, the `(start, end)` extents of each token. If the pattern has no capture
    /// groups the single token is the whole match. Groups that did not participate are
    /// reported as `(0, 0)` with an empty token string (Octave reports `[0 -1]`).
    pub te: Vec<Vec<(usize, usize)>>,
    /// Text of each match.
    pub matches: Vec<String>,
    /// Per match, the text of each token (see `te`).
    pub tokens: Vec<Vec<String>>,
    /// Named tokens of the first match as `(name, text)` in pattern order. With no match
    /// every name maps to `""`. Octave returns a 1x1 struct whose fields are strings when
    /// there is one match and cell arrays (see `names_per_match`) when there are several.
    pub names: Vec<(String, String)>,
    /// Named tokens of every match.
    pub names_per_match: Vec<Vec<(String, String)>>,
    /// Text between matches (always `matches.len() + 1` pieces).
    pub split: Vec<String>,
}

fn unsupported(fname: &str, what: &str) -> Error {
    Error::new(format!("{fname}: unsupported regular expression construct: {what}"))
}

/// Length (in chars) of a valid `{n}`, `{n,}` or `{n,m}` repetition starting at `i`.
fn repetition_len(chars: &[char], i: usize) -> Option<usize> {
    let mut j = i + 1;
    let digits = |j: &mut usize| {
        let s = *j;
        while *j < chars.len() && chars[*j].is_ascii_digit() {
            *j += 1;
        }
        *j - s
    };
    if digits(&mut j) == 0 {
        return None;
    }
    if j < chars.len() && chars[j] == ',' {
        j += 1;
        digits(&mut j);
    }
    if j < chars.len() && chars[j] == '}' {
        Some(j + 1 - i)
    } else {
        None
    }
}

/// Translates an Octave/PCRE pattern into `regex` crate syntax.
fn translate_pattern(fname: &str, pat: &str) -> Result<String> {
    let chars: Vec<char> = pat.chars().collect();
    let n = chars.len();
    let mut out = String::with_capacity(pat.len() + 8);
    let mut i = 0;
    let mut in_class = false;
    let mut after_quant = false;
    while i < n {
        let c = chars[i];
        if c == '\\' {
            if i + 1 >= n {
                return Err(Error::new(format!("{fname}: \\ at end of pattern")));
            }
            let e = chars[i + 1];
            if !in_class {
                if e.is_ascii_digit() && e != '0' {
                    return Err(unsupported(fname, "backreference"));
                }
                match e {
                    '<' => out.push_str(r"\b{start}"),
                    '>' => out.push_str(r"\b{end}"),
                    'k' | 'g' => return Err(unsupported(fname, "backreference")),
                    'K' | 'G' => return Err(unsupported(fname, &format!("\\{e}"))),
                    _ => push_escaped(&mut out, e),
                }
            } else {
                push_escaped(&mut out, e);
            }
            after_quant = false;
            i += 2;
            continue;
        }
        if in_class {
            if c == '[' && chars.get(i + 1) == Some(&':') {
                // POSIX class such as [:alpha:]
                let mut j = i + 2;
                while j + 1 < n && !(chars[j] == ':' && chars[j + 1] == ']') {
                    j += 1;
                }
                if j + 1 < n {
                    out.extend(&chars[i..j + 2]);
                    i = j + 2;
                    continue;
                }
                out.push_str("\\[");
            } else if c == '[' {
                out.push_str("\\[");
            } else {
                if c == ']' {
                    in_class = false;
                }
                out.push(c);
            }
            i += 1;
            continue;
        }
        match c {
            '[' => {
                in_class = true;
                out.push('[');
                i += 1;
                if chars.get(i) == Some(&'^') {
                    out.push('^');
                    i += 1;
                }
                if chars.get(i) == Some(&']') {
                    out.push_str("\\]");
                    i += 1;
                }
                after_quant = false;
                continue;
            }
            '(' if chars.get(i + 1) == Some(&'?') => {
                let rest: String = chars[i + 2..n.min(i + 5)].iter().collect();
                if rest.starts_with('=') || rest.starts_with('!') {
                    return Err(unsupported(fname, "lookahead"));
                }
                if rest.starts_with("<=") || rest.starts_with("<!") {
                    return Err(unsupported(fname, "lookbehind"));
                }
                if rest.starts_with('>') {
                    return Err(unsupported(fname, "atomic group"));
                }
                if rest.starts_with('|') {
                    return Err(unsupported(fname, "branch reset group"));
                }
                if rest.starts_with('(') {
                    return Err(unsupported(fname, "conditional group"));
                }
                if rest.starts_with('R')
                    || rest.starts_with('&')
                    || rest.starts_with("P>")
                    || rest.starts_with("P=")
                    || rest.chars().next().is_some_and(|d| d.is_ascii_digit() || d == '+' || d == '-' && rest[1..].starts_with(|x: char| x.is_ascii_digit()))
                {
                    return Err(unsupported(fname, "recursion or subroutine call"));
                }
                if rest.starts_with('#') {
                    // PCRE comment group: drop it
                    let mut j = i + 2;
                    while j < n && chars[j] != ')' {
                        j += 1;
                    }
                    i = j + 1;
                    continue;
                }
                if rest.starts_with('<') || rest.starts_with('\'') {
                    let close = if rest.starts_with('<') { '>' } else { '\'' };
                    let mut j = i + 3;
                    while j < n && chars[j] != close {
                        j += 1;
                    }
                    if j >= n {
                        return Err(Error::new(format!("{fname}: unterminated group name")));
                    }
                    out.push_str("(?P<");
                    out.extend(&chars[i + 3..j]);
                    out.push('>');
                    i = j + 1;
                    after_quant = false;
                    continue;
                }
                out.push_str("(?");
                i += 2;
                after_quant = false;
                continue;
            }
            '{' => {
                if let Some(len) = repetition_len(&chars, i) {
                    out.extend(&chars[i..i + len]);
                    i += len;
                    after_quant = true;
                    continue;
                }
                out.push_str("\\{");
                after_quant = false;
            }
            '}' => {
                out.push_str("\\}");
                after_quant = false;
            }
            '+' if after_quant => return Err(unsupported(fname, "possessive quantifier")),
            '*' | '+' => {
                out.push(c);
                after_quant = true;
            }
            '?' => {
                out.push('?');
                // `??`, `*?` etc. are lazy quantifiers; a following '+' is then a new quantifier.
                after_quant = !after_quant;
            }
            _ => {
                out.push(c);
                after_quant = false;
            }
        }
        i += 1;
    }
    Ok(out)
}

fn push_escaped(out: &mut String, e: char) {
    if e.is_ascii() {
        out.push('\\');
        out.push(e);
    } else {
        out.push_str(&regex::escape(&e.to_string()));
    }
}

fn build_regex(fname: &str, pat: &str, o: &RegexpOptions) -> Result<Regex> {
    let translated = translate_pattern(fname, pat)?;
    RegexBuilder::new(&translated)
        .case_insensitive(o.ignorecase)
        .dot_matches_new_line(o.dotall)
        .multi_line(o.lineanchors)
        .ignore_whitespace(o.freespacing)
        .build()
        .map_err(|e| Error::new(format!("{fname}: {e}")))
}

/// Maps byte offsets of `s` to 1-based-compatible char counts (`map[byte] = chars before`).
fn byte_to_char_map(s: &str) -> Vec<usize> {
    let mut map = vec![0; s.len() + 1];
    let mut ci = 0;
    for (b, ch) in s.char_indices() {
        for k in 0..ch.len_utf8() {
            map[b + k] = ci;
        }
        ci += 1;
    }
    map[s.len()] = ci;
    map
}

/// Iterates the matches Octave would report: non-overlapping, skipping zero-length matches
/// unless `emptymatch`, stopping after the first with `once`.
fn octave_captures<'h>(
    re: &Regex,
    s: &'h str,
    o: &RegexpOptions,
) -> Vec<regex::Captures<'h>> {
    let mut caps = Vec::new();
    for c in re.captures_iter(s) {
        let m = c.get(0).expect("group 0");
        if m.is_empty() && !o.emptymatch {
            continue;
        }
        caps.push(c);
        if o.once {
            break;
        }
    }
    caps
}

/// Octave `regexp (str, pat, options...)`.
///
/// Returns every output at once (see [`RegexpMatch`]). Example (Octave):
/// `[tok, nm] = regexp ("short test string", '(?<w1>\w*t)\s*(?<w2>\w*t)', 'tokens', 'names')`
/// ⇒ `tok = {{"short", "test"}}`, `nm.w1 = "short"`, `nm.w2 = "test"`.
/// `regexp ("a1b22", '\d+', 'match')` ⇒ `{"1", "22"}`; split ⇒ `{"a", "b", ""}`.
///
/// Errors for invalid patterns and for unsupported PCRE constructs (lookaround,
/// backreferences, atomic groups, possessive quantifiers, recursion, conditionals).
pub fn regexp(s: &str, pat: &str, opts: &RegexpOptions) -> Result<RegexpMatch> {
    regexp_named("regexp", s, pat, opts)
}

/// Octave `regexpi`: [`regexp`] with `ignorecase` forced on. (To honour a later
/// `'matchcase'` option, parse options with [`RegexpOptions::parse`] using
/// `ignorecase_default = true` and call [`regexp`] instead.)
pub fn regexpi(s: &str, pat: &str, opts: &RegexpOptions) -> Result<RegexpMatch> {
    let o = RegexpOptions {
        ignorecase: true,
        ..*opts
    };
    regexp_named("regexpi", s, pat, &o)
}

fn regexp_named(fname: &str, s: &str, pat: &str, opts: &RegexpOptions) -> Result<RegexpMatch> {
    let re = build_regex(fname, pat, opts)?;
    let map = byte_to_char_map(s);
    let ngroups = re.captures_len() - 1;
    let group_names: Vec<(usize, String)> = re
        .capture_names()
        .enumerate()
        .filter_map(|(i, nm)| nm.map(|nm| (i, nm.to_string())))
        .collect();
    let mut r = RegexpMatch::default();
    let mut last = 0usize;
    for caps in octave_captures(&re, s, opts) {
        let m = caps.get(0).expect("group 0");
        let st = map[m.start()] + 1;
        let en = map[m.end()];
        r.start.push(st);
        r.end.push(en);
        r.matches.push(m.as_str().to_string());
        r.split.push(s[last..m.start()].to_string());
        last = m.end();
        let (mut toks, mut exts) = (Vec::new(), Vec::new());
        if ngroups == 0 {
            toks.push(m.as_str().to_string());
            exts.push((st, en));
        } else {
            for g in 1..=ngroups {
                match caps.get(g) {
                    Some(gm) => {
                        toks.push(gm.as_str().to_string());
                        exts.push((map[gm.start()] + 1, map[gm.end()]));
                    }
                    None => {
                        toks.push(String::new());
                        exts.push((0, 0));
                    }
                }
            }
        }
        r.tokens.push(toks);
        r.te.push(exts);
        r.names_per_match.push(
            group_names
                .iter()
                .map(|(g, nm)| {
                    let v = caps.get(*g).map(|x| x.as_str()).unwrap_or("");
                    (nm.clone(), v.to_string())
                })
                .collect(),
        );
    }
    r.split.push(s[last..].to_string());
    r.names = match r.names_per_match.first() {
        Some(first) => first.clone(),
        None => group_names
            .iter()
            .map(|(_, nm)| (nm.clone(), String::new()))
            .collect(),
    };
    Ok(r)
}

enum RepPart {
    Lit(String),
    Group(usize),
}

/// Parses an Octave replacement string: `$0`..`$9` are backreferences, escape sequences
/// (`\n`, `\t`, `\\`, `\$`, octal/hex, ...) are processed.
fn parse_replacement(rep: &str) -> Vec<RepPart> {
    let chars: Vec<char> = rep.chars().collect();
    let mut parts = Vec::new();
    let mut lit = String::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c == '$' && i + 1 < chars.len() && chars[i + 1].is_ascii_digit() {
            if !lit.is_empty() {
                parts.push(RepPart::Lit(std::mem::take(&mut lit)));
            }
            parts.push(RepPart::Group(chars[i + 1].to_digit(10).unwrap() as usize));
            i += 2;
        } else if c == '\\' && i + 1 < chars.len() {
            let e = chars[i + 1];
            if e == '$' {
                lit.push('$');
                i += 2;
            } else {
                // Find the extent of this escape and process it with the generic routine.
                let mut j = i + 2;
                if e.is_digit(8) {
                    while j < chars.len() && j < i + 4 && chars[j].is_digit(8) {
                        j += 1;
                    }
                } else if e == 'x' {
                    while j < chars.len() && j < i + 4 && chars[j].is_ascii_hexdigit() {
                        j += 1;
                    }
                }
                let seq: String = chars[i..j].iter().collect();
                lit.push_str(&do_string_escapes(&seq));
                i = j;
            }
        } else {
            lit.push(c);
            i += 1;
        }
    }
    if !lit.is_empty() {
        parts.push(RepPart::Lit(lit));
    }
    parts
}

/// Octave `regexprep (str, pat, rep, options...)`: replaces matches of `pat` with `rep`.
///
/// `$N` (single digit, `$0` = whole match) in `rep` inserts token `N` (empty if the group
/// does not exist or did not participate). Escape sequences in `rep` are processed (`\$`
/// gives a literal `$`); the pattern supports the same escapes natively. Options: `once`,
/// `ignorecase`, and the other [`RegexpOptions`] flags (zero-length matches are only
/// replaced with `emptymatch`).
///
/// Octave: `regexprep ("abc", '(.)b', '$1X')` ⇒ `"aXc"`;
/// `regexprep ("hello world", '(\w+) (\w+)', '$2 $1')` ⇒ `"world hello"`.
pub fn regexprep(s: &str, pat: &str, rep: &str, opts: &RegexpOptions) -> Result<String> {
    let re = build_regex("regexprep", pat, opts)?;
    let parts = parse_replacement(rep);
    let mut out = String::with_capacity(s.len());
    let mut last = 0;
    for caps in octave_captures(&re, s, opts) {
        let m = caps.get(0).expect("group 0");
        out.push_str(&s[last..m.start()]);
        for p in &parts {
            match p {
                RepPart::Lit(l) => out.push_str(l),
                RepPart::Group(g) => {
                    if let Some(gm) = caps.get(*g) {
                        out.push_str(gm.as_str());
                    }
                }
            }
        }
        last = m.end();
    }
    out.push_str(&s[last..]);
    Ok(out)
}

/// Octave `regexptranslate (op, s)`.
///
/// * `"escape"`: escapes regex metacharacters `[ ] ( ) { } . * + ? ^ $ | \` with a
///   backslash: `regexptranslate ("escape", "a.b")` ⇒ `'a\.b'`.
/// * `"wildcard"`: converts a shell wildcard to a regex (`.`→`\.`, `*`→`.*`, `?`→`.`):
///   `regexptranslate ("wildcard", "*.m")` ⇒ `'.*\.m'`.
///
/// `op` is case-insensitive; other values are an error.
pub fn regexptranslate(op: &str, s: &str) -> Result<String> {
    match op.to_ascii_lowercase().as_str() {
        "escape" => {
            let mut out = String::with_capacity(s.len());
            for c in s.chars() {
                if "[](){}.*+?^$|\\".contains(c) {
                    out.push('\\');
                }
                out.push(c);
            }
            Ok(out)
        }
        "wildcard" => Ok(s.replace('.', "\\.").replace('*', ".*").replace('?', ".")),
        _ => Err(Error::new(format!(
            "regexptranslate: unknown operation \"{op}\""
        ))),
    }
}

// ---------------------------------------------------------------------------------------------
// Splitting and joining
// ---------------------------------------------------------------------------------------------

const WHITESPACE_DELIMS: [&str; 6] = [" ", "\x0c", "\n", "\r", "\t", "\x0b"];

/// Result of [`strsplit_full`]/[`strsplit_regex`]: the pieces and the delimiter text matched
/// between consecutive pieces (`matches.len() == parts.len() - 1`).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct StrSplit {
    pub parts: Vec<String>,
    pub matches: Vec<String>,
}

/// Octave `[cstr, matches] = strsplit (s, del, "collapsedelimiters", collapse)` with the
/// default `"delimitertype", "simple"`.
///
/// Escape sequences in delimiters are processed (`'\t'` is a tab). An empty `delimiters`
/// slice means Octave's default whitespace set `{" ","\f","\n","\r","\t","\v"}`. When several
/// delimiters could match, the longest wins. With `collapse` (Octave's default) runs of
/// consecutive delimiters count as one; leading/trailing delimiters still produce empty
/// first/last pieces.
pub fn strsplit_full(s: &str, delimiters: &[String], collapse: bool) -> Result<StrSplit> {
    let mut dels: Vec<String> = if delimiters.is_empty() {
        WHITESPACE_DELIMS.iter().map(|d| d.to_string()).collect()
    } else {
        delimiters.iter().map(|d| do_string_escapes(d)).collect()
    };
    dels.sort_by_key(|d| std::cmp::Reverse(d.chars().count()));
    let alt = dels
        .iter()
        .map(|d| regex::escape(d))
        .collect::<Vec<_>>()
        .join("|");
    split_by_regex_source("strsplit", s, &alt, collapse)
}

/// Octave `strsplit (s, del, "collapsedelimiters", collapse)` (simple delimiters); returns
/// only the pieces. See [`strsplit_full`].
///
/// Octave: `strsplit ("a,b,,c", ",", "collapsedelimiters", false)` ⇒ `{"a","b","","c"}`;
/// `strsplit ("a  b c")` ⇒ `{"a","b","c"}`.
pub fn strsplit(s: &str, delimiters: &[String], collapse: bool) -> Result<Vec<String>> {
    Ok(strsplit_full(s, delimiters, collapse)?.parts)
}

/// Octave `strsplit (s, del, "delimitertype", "regularexpression", "collapsedelimiters", c)`:
/// each delimiter is a regular expression (alternatives are joined with `|`).
///
/// Octave: `strsplit ("a1b22c", '\d+', "delimitertype", "regularexpression")` ⇒
/// `{"a","b","c"}`.
pub fn strsplit_regex(s: &str, delimiters: &[String], collapse: bool) -> Result<StrSplit> {
    let dels: Vec<String> = if delimiters.is_empty() {
        WHITESPACE_DELIMS.iter().map(|d| regex::escape(d)).collect()
    } else {
        delimiters.to_vec()
    };
    split_by_regex_source("strsplit", s, &dels.join("|"), collapse)
}

fn split_by_regex_source(fname: &str, s: &str, alt: &str, collapse: bool) -> Result<StrSplit> {
    let pat = if collapse {
        format!("(?:{alt})+")
    } else {
        format!("(?:{alt})")
    };
    let r = regexp_named(fname, s, &pat, &RegexpOptions::default())?;
    Ok(StrSplit {
        parts: r.split,
        matches: r.matches,
    })
}

/// Octave `ostrsplit (s, sep, strip_empty)`: splits `s` at any of the characters in `sep`.
///
/// Octave: `ostrsplit ("a:b;c", ":;")` ⇒ `{"a","b","c"}`;
/// `ostrsplit ("a,,b", ",", true)` ⇒ `{"a","b"}` (empty pieces removed).
pub fn ostrsplit(s: &str, sep: &str, strip_empty: bool) -> Vec<String> {
    s.split(|c: char| sep.contains(c))
        .filter(|p| !strip_empty || !p.is_empty())
        .map(str::to_string)
        .collect()
}

/// Octave `strjoin (cstr, delimiter)`: concatenates `parts` separated by `delimiter`
/// (escape sequences in the delimiter are processed; Octave's default delimiter is `" "`).
///
/// Octave: `strjoin ({"Octave","Scilab"}, '\n')` ⇒ `"Octave<LF>Scilab"`.
pub fn strjoin<S: AsRef<str>>(parts: &[S], delimiter: &str) -> String {
    let d = do_string_escapes(delimiter);
    parts
        .iter()
        .map(|p| p.as_ref())
        .collect::<Vec<_>>()
        .join(&d)
}

/// Octave `[tok, rem] = strtok (s, delim)`.
///
/// Skips leading delimiter characters, returns the token up to the next delimiter and the
/// remainder starting at that delimiter. `delims = None` uses Octave's default
/// whitespace set `"\0\t\n\v\f\r "`.
///
/// Octave: `[t, r] = strtok ("this is the life")` ⇒ `t = "this"`, `r = " is the life"`.
pub fn strtok(s: &str, delims: Option<&str>) -> (String, String) {
    let delims = delims.unwrap_or("\0\t\n\x0b\x0c\r ");
    let is_delim = |c: char| delims.contains(c);
    let Some(start) = s.find(|c: char| !is_delim(c)) else {
        return (String::new(), String::new());
    };
    let rest = &s[start..];
    let end = rest.find(is_delim).unwrap_or(rest.len());
    (rest[..end].to_string(), rest[end..].to_string())
}

/// Octave `substr (s, offset, len)`.
///
/// Returns `len` characters starting at the 1-based `offset`. A negative `offset` counts
/// from the end (`-1` is the last character). `len = None` extends to the end; a negative
/// `len` stops that many characters before the end. Out-of-range values are an error.
///
/// Octave: `substr ("This is a sample string", 6, 9)` ⇒ `"is a samp"`.
pub fn substr(s: &str, offset: i64, len: Option<i64>) -> Result<String> {
    let chars: Vec<char> = s.chars().collect();
    let n = chars.len() as i64;
    let err = || Error::new("substr: OFFSET and LEN must be within the bounds of the string");
    let off = if offset > 0 {
        offset
    } else if offset < 0 {
        n + offset + 1
    } else {
        return Err(err());
    };
    if off < 1 || off > n + 1 {
        return Err(err());
    }
    let eos = match len {
        None => n,
        Some(l) if l >= 0 => off + l - 1,
        Some(l) => n + l,
    };
    if eos > n || eos < off - 1 {
        return Err(err());
    }
    Ok(chars[(off - 1) as usize..eos as usize].iter().collect())
}

// ---------------------------------------------------------------------------------------------
// Searching, padding, validation
// ---------------------------------------------------------------------------------------------

/// Octave `index (s, t, direction)`: 1-based character position of the first (or, with
/// `last = true`, the last) occurrence of `t` in `s`, or 0 if not found.
///
/// Octave: `index ("Teststring", "t")` ⇒ `4`; `index ("Teststring", "t", "last")` ⇒ `6`.
pub fn index(s: &str, t: &str, last: bool) -> usize {
    let found = if last { s.rfind(t) } else { s.find(t) };
    match found {
        Some(b) if !t.is_empty() => s[..b].chars().count() + 1,
        _ => 0,
    }
}

/// Octave `rindex (s, t)`: position of the last occurrence of `t` (0 if absent).
///
/// Octave: `rindex ("Teststring", "t")` ⇒ `6`.
pub fn rindex(s: &str, t: &str) -> usize {
    index(s, t, true)
}

/// Pads rows on the right with spaces to a common width, as Octave `char ("a", "bcd")`
/// does (empty rows are kept as blank rows).
pub fn char_rows<S: AsRef<str>>(rows: &[S]) -> Vec<String> {
    let width = rows
        .iter()
        .map(|r| r.as_ref().chars().count())
        .max()
        .unwrap_or(0);
    rows.iter()
        .map(|r| {
            let r = r.as_ref();
            let mut s = r.to_string();
            s.extend(std::iter::repeat_n(' ', width - r.chars().count()));
            s
        })
        .collect()
}

/// Octave `strvcat (...)`: like [`char_rows`] but empty strings are dropped.
///
/// Octave: `strvcat ("abc", "", "de")` ⇒ `["abc"; "de "]`.
pub fn strvcat<S: AsRef<str>>(rows: &[S]) -> Vec<String> {
    let kept: Vec<&str> = rows
        .iter()
        .map(|r| r.as_ref())
        .filter(|r| !r.is_empty())
        .collect();
    char_rows(&kept)
}

/// Octave `deblank (s)`: removes trailing whitespace and NUL characters.
///
/// Octave: `deblank ("  abc  ")` ⇒ `"  abc"`.
pub fn deblank(s: &str) -> String {
    s.trim_end_matches(|c: char| c.is_whitespace() || c == '\0')
        .to_string()
}

/// Octave `strjust (s, mode)` on a char matrix given as rows (rows are first padded to a
/// common width). `mode` is `"right"` (Octave default), `"left"` or `"center"`
/// (case-insensitive, prefixes accepted). Spaces and NULs count as blanks; output blanks are
/// spaces.
///
/// Octave: `strjust (["a  "; "bb "], "right")` ⇒ `["  a"; " bb"]`;
/// `strjust ("a   ", "center")` ⇒ `" a  "`.
pub fn strjust<S: AsRef<str>>(rows: &[S], mode: &str) -> Result<Vec<String>> {
    let m = mode.to_ascii_lowercase();
    let which = if !m.is_empty() && "right".starts_with(&m) {
        0
    } else if !m.is_empty() && "left".starts_with(&m) {
        1
    } else if !m.is_empty() && "center".starts_with(&m) {
        2
    } else {
        return Err(Error::new(format!("strjust: MODE \"{mode}\" not recognized")));
    };
    let padded = char_rows(rows);
    Ok(padded
        .iter()
        .map(|r| {
            let chars: Vec<char> = r.chars().collect();
            let nc = chars.len();
            let blank = |c: &char| *c == ' ' || *c == '\0';
            let Some(lo) = chars.iter().position(|c| !blank(c)) else {
                return " ".repeat(nc);
            };
            let hi = chars.iter().rposition(|c| !blank(c)).unwrap();
            let content: String = chars[lo..=hi]
                .iter()
                .map(|&c| if c == '\0' { ' ' } else { c })
                .collect();
            let width = hi - lo + 1;
            let lead = match which {
                0 => nc - width,
                1 => 0,
                _ => (nc - width) / 2,
            };
            format!("{}{}{}", " ".repeat(lead), content, " ".repeat(nc - width - lead))
        })
        .collect())
}

/// Octave `validatestring (str, strarray, funcname, varname, position)`.
///
/// Case-insensitive prefix match of `s` against `options`. A unique match returns that
/// option. If several match and the shortest is a prefix of all others, the shortest is
/// returned; otherwise an error lists the ambiguous matches. With no match the error lists
/// all valid strings, e.g. `validatestring: 'xyz' does not match any valid string:\napple\npear`.
/// `funcname`, `varname` and `position` customise the message as in Octave.
///
/// Octave: `validatestring ("app", {"apple", "pear"})` ⇒ `"apple"`.
pub fn validatestring(
    s: &str,
    options: &[String],
    funcname: Option<&str>,
    varname: Option<&str>,
    position: Option<usize>,
) -> Result<String> {
    let mut errstr = String::new();
    if let Some(f) = funcname.filter(|f| !f.is_empty()) {
        errstr.push_str(&format!("{f}: "));
    }
    match varname.filter(|v| !v.is_empty()) {
        Some(v) => errstr.push_str(&format!("{v} ")),
        None => errstr.push_str(&format!("'{s}' ")),
    }
    if let Some(p) = position.filter(|&p| p > 0) {
        errstr.push_str(&format!("(argument #{p}) "));
    }
    let lower = s.to_lowercase();
    let prefix_ci = |opt: &str, pre: &str| opt.to_lowercase().starts_with(pre);
    let matched: Vec<&String> = options.iter().filter(|o| prefix_ci(o, &lower)).collect();
    match matched.len() {
        0 => Err(Error::new(format!(
            "validatestring: {errstr}does not match any valid string:\n{}",
            options.join("\n")
        ))),
        1 => Ok(matched[0].clone()),
        _ => {
            let short = matched
                .iter()
                .min_by_key(|o| o.chars().count())
                .expect("non-empty");
            let short_l = short.to_lowercase();
            if matched.iter().all(|o| prefix_ci(o, &short_l)) {
                Ok((*short).clone())
            } else {
                Err(Error::new(format!(
                    "validatestring: {errstr}allows multiple unique matches:\n{}",
                    matched
                        .iter()
                        .map(|m| m.as_str())
                        .collect::<Vec<_>>()
                        .join("\n")
                )))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    fn v(xs: &[&str]) -> Vec<String> {
        xs.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn base_conversion() {
        assert_eq!(dec2bin(&array![[5.0]], None).unwrap(), v(&["101"]));
        assert_eq!(dec2bin(&array![[1.0, 5.0]], None).unwrap(), v(&["001", "101"]));
        assert_eq!(dec2bin(&array![[5.0]], Some(6)).unwrap(), v(&["000101"]));
        assert_eq!(dec2bin(&array![[-5.0]], None).unwrap(), v(&["11111011"]));
        assert_eq!(dec2bin(&array![[0.0]], None).unwrap(), v(&["0"]));
        assert_eq!(dec2hex(&array![[1.0], [255.0]], None).unwrap(), v(&["01", "FF"]));
        assert_eq!(dec2hex(&array![[-1.0]], None).unwrap(), v(&["FF"]));
        assert!(dec2bin(&array![[1.5]], None).is_err());
        assert_eq!(
            dec2base(&array![[123.0]], &BaseSpec::Symbols("aei".into()), None).unwrap(),
            v(&["eeeia"])
        );
        assert_eq!(dec2base(&array![[123.0]], &BaseSpec::Radix(3), None).unwrap(), v(&["11120"]));
        assert!(dec2base(&array![[-1.0]], &BaseSpec::Radix(3), None).is_err());
        assert!(dec2base(&array![[1.0]], &BaseSpec::Radix(37), None).is_err());
        assert!(dec2base(&array![[1.0]], &BaseSpec::Symbols("aa".into()), None).is_err());

        assert_eq!(hex2dec(&v(&["FF"]))[[0, 0]], 255.0);
        let h = hex2dec(&v(&["12B", "12b"]));
        assert_eq!(h.shape(), &[2, 1]);
        assert_eq!(h[[1, 0]], 299.0);
        assert_eq!(bin2dec(&v(&["1000 0001"]))[[0, 0]], 129.0);
        assert!(bin2dec(&v(&["12"]))[[0, 0]].is_nan());
        assert_eq!(
            base2dec(&v(&["yyyzx"]), &BaseSpec::Symbols("xyz".into())).unwrap()[[0, 0]],
            123.0
        );
    }

    #[test]
    fn escapes_roundtrip() {
        assert_eq!(do_string_escapes(r"a\tb\n\x41\101\\"), "a\tb\nAA\\");
        assert_eq!(undo_string_escapes("a\n\"\\"), r#"a\n\"\\"#);
    }

    #[test]
    fn splitting_and_joining() {
        assert_eq!(strsplit("a,b,,c", &v(&[","]), false).unwrap(), v(&["a", "b", "", "c"]));
        assert_eq!(strsplit("a,b,,c", &v(&[","]), true).unwrap(), v(&["a", "b", "c"]));
        assert_eq!(strsplit("a  b\tc", &[], true).unwrap(), v(&["a", "b", "c"]));
        assert_eq!(strsplit(",a,", &v(&[","]), true).unwrap(), v(&["", "a", ""]));
        assert_eq!(strsplit(r"a\tb", &v(&[r"\t"]), true).unwrap(), v(&[r"a\tb"]));
        assert_eq!(strsplit("a\tb", &v(&[r"\t"]), true).unwrap(), v(&["a", "b"]));
        assert_eq!(strsplit("a::b:c", &v(&[":", "::"]), false).unwrap(), v(&["a", "b", "c"]));
        let r = strsplit_regex("a1b22c", &v(&[r"\d+"]), false).unwrap();
        assert_eq!(r.parts, v(&["a", "b", "c"]));
        assert_eq!(r.matches, v(&["1", "22"]));
        assert_eq!(ostrsplit("a:b;c", ":;", false), v(&["a", "b", "c"]));
        assert_eq!(ostrsplit("a,,b", ",", true), v(&["a", "b"]));
        assert_eq!(strjoin(&["a", "b", "c"], ", "), "a, b, c");
        assert_eq!(strjoin(&["a", "b"], r"\n"), "a\nb");
    }

    #[test]
    fn strtok_and_substr() {
        assert_eq!(
            strtok("this is the life", None),
            ("this".to_string(), " is the life".to_string())
        );
        assert_eq!(strtok(",,a,b", Some(",")), ("a".to_string(), ",b".to_string()));
        assert_eq!(strtok("   ", None), (String::new(), String::new()));
        assert_eq!(substr("This is a sample string", 6, Some(9)).unwrap(), "is a samp");
        assert_eq!(substr("hello", 2, None).unwrap(), "ello");
        assert_eq!(substr("hello", -3, None).unwrap(), "llo");
        assert_eq!(substr("hello", 1, Some(-1)).unwrap(), "hell");
        assert!(substr("hello", 3, Some(10)).is_err());
    }

    #[test]
    fn regexp_outputs() {
        let o = RegexpOptions::default();
        let r = regexp("short test string", r"(?<w1>\w*t)\s*(?<w2>\w*t)", &o).unwrap();
        assert_eq!(r.tokens, vec![v(&["short", "test"])]);
        assert_eq!(
            r.names,
            vec![("w1".to_string(), "short".to_string()), ("w2".to_string(), "test".to_string())]
        );
        assert_eq!(r.start, vec![1]);
        assert_eq!(r.end, vec![10]);
        assert_eq!(r.te, vec![vec![(1, 5), (7, 10)]]);

        let r = regexp("a1b22", r"\d+", &o).unwrap();
        assert_eq!(r.matches, v(&["1", "22"]));
        assert_eq!(r.tokens, vec![v(&["1"]), v(&["22"])]);
        assert_eq!(r.split, v(&["a", "b", ""]));
        assert_eq!((r.start.clone(), r.end.clone()), (vec![2, 4], vec![2, 5]));

        let (once, outs) = RegexpOptions::parse("regexp", &["once", "match"], false).unwrap();
        assert_eq!(outs, vec![RegexpOutput::Match]);
        let r = regexp("a1b22", r"\d+", &once).unwrap();
        assert_eq!(r.matches, v(&["1"]));
        assert_eq!(r.split, v(&["a", "b22"]));

        assert!(regexp("abc", "x*", &o).unwrap().matches.is_empty());
        assert_eq!(regexpi("ABC", "b", &o).unwrap().start, vec![2]);
        assert!(RegexpOptions::parse("regexp", &["bogus"], false).is_err());

        let e = regexp("abc", "a(?=b)", &o).unwrap_err();
        assert!(e.0.contains("lookahead"), "{e}");
        assert!(regexp("aa", r"(a)\1", &o).is_err());
        assert_eq!(regexp("a{b", "a{b", &o).unwrap().matches, v(&["a{b"]));
        assert_eq!(regexp("one two", r"\<t\w+", &o).unwrap().matches, v(&["two"]));
        // Character positions, not bytes.
        assert_eq!(regexp("éa", "a", &o).unwrap().start, vec![2]);
    }

    #[test]
    fn regexprep_backrefs() {
        let o = RegexpOptions::default();
        assert_eq!(regexprep("abc", "(.)b", "$1X", &o).unwrap(), "aXc");
        assert_eq!(
            regexprep("hello world", r"(\w+) (\w+)", "$2 $1", &o).unwrap(),
            "world hello"
        );
        assert_eq!(regexprep("aaa", "a", "<$0>", &o).unwrap(), "<a><a><a>");
        let once = RegexpOptions { once: true, ..o };
        assert_eq!(regexprep("aaa", "a", "b", &once).unwrap(), "baa");
        let ic = RegexpOptions { ignorecase: true, ..o };
        assert_eq!(regexprep("AbA", "a", "x", &ic).unwrap(), "xbx");
        assert_eq!(regexprep("a b", " ", r"\n\$", &o).unwrap(), "a\n$b");
    }

    #[test]
    fn misc_helpers() {
        assert_eq!(index("Teststring", "t", false), 4);
        assert_eq!(index("Teststring", "t", true), 6);
        assert_eq!(rindex("Teststring", "t"), 6);
        assert_eq!(index("abc", "z", false), 0);
        assert_eq!(char_rows(&["a", "", "bcd"]), v(&["a  ", "   ", "bcd"]));
        assert_eq!(strvcat(&["abc", "", "de"]), v(&["abc", "de "]));
        assert_eq!(deblank("  abc \t\0"), "  abc");
        assert_eq!(strjust(&["a  ", "bb "], "right").unwrap(), v(&["  a", " bb"]));
        assert_eq!(strjust(&["  a"], "left").unwrap(), v(&["a  "]));
        assert_eq!(strjust(&["a   "], "center").unwrap(), v(&[" a  "]));
        assert_eq!(regexptranslate("escape", "a.b(c)").unwrap(), r"a\.b\(c\)");
        assert_eq!(regexptranslate("wildcard", "*.m?").unwrap(), r".*\.m.");

        let opts = v(&["apple", "pear", "applesauce"]);
        assert_eq!(validatestring("APP", &opts, None, None, None).unwrap(), "apple");
        assert_eq!(validatestring("pe", &opts, None, None, None).unwrap(), "pear");
        let e = validatestring("xyz", &opts, None, None, None).unwrap_err();
        assert!(e.0.starts_with("validatestring: 'xyz' does not match any valid string:\napple"));
        let amb = v(&["red", "green", "greenish", "grey"]);
        let e = validatestring("gr", &amb, Some("f"), Some("color"), Some(2)).unwrap_err();
        assert!(
            e.0.starts_with("validatestring: f: color (argument #2) allows multiple unique matches"),
            "{e}"
        );
    }
}
