//! Tokenizer for Octave/MATLAB source.

use crate::ScriptError;

#[derive(Debug, Clone, PartialEq)]
pub enum Tok {
    Num(f64),
    /// Imaginary literal such as `3i`.
    Imag(f64),
    Str(String),
    Ident(String),
    Op(&'static str),
    Newline,
    Semi,
    Comma,
    Eof,
}

#[derive(Debug, Clone)]
pub struct Token {
    pub tok: Tok,
    pub line: usize,
    /// Whitespace directly precedes the token (matters inside `[...]`).
    pub space_before: bool,
}

const OPS: &[&str] = &[
    "==", "~=", "!=", "<=", ">=", "&&", "||", ".*", "./", ".\\", ".^", ".'", "+=", "-=", "*=", "/=", "(", ")", "[", "]", "{", "}", "=", "<", ">",
    "+", "-", "*", "/", "\\", "^",
];
const SINGLE: &[&str] = &["&", "|", "!", "~", ":", "'", ".", "@"];

fn leak(s: &str) -> &'static str {
    OPS.iter().chain(SINGLE.iter()).find(|o| **o == s).copied().expect("known operator")
}

/// Lexes Octave/MATLAB source into tokens while preserving source lines and whitespace
/// needed to distinguish function calls from matrix literals.
pub fn tokenize(src: &str) -> Result<Vec<Token>, ScriptError> {
    let mut out: Vec<Token> = vec![];
    let mut brackets: Vec<char> = vec![];
    let mut block_depth = 0;
    for (ln, line) in src.lines().enumerate() {
        let line_no = ln + 1;
        let trimmed = line.trim();
        if trimmed == "%{" || trimmed == "#{" { block_depth += 1; continue; }
        if block_depth > 0 {
            if trimmed == "%}" || trimmed == "#}" { block_depth -= 1; }
            continue;
        }
        let chars: Vec<char> = line.chars().collect();
        let mut i = 0;
        let mut space = false;
        let mut continued = false;
        while i < chars.len() {
            let c = chars[i];
            if c == ' ' || c == '\t' || c == '\r' { i += 1; space = true; continue; }
            if c == '%' || c == '#' { break; }
            let push = |out: &mut Vec<Token>, tok: Tok, space: bool| out.push(Token { tok, line: line_no, space_before: space });
            let err = |m: String| ScriptError::parse(line_no, m);
            if line[char_byte(&chars, i)..].starts_with("...") {
                continued = true;
                break;
            }
            if c.is_ascii_digit() || (c == '.' && chars.get(i + 1).is_some_and(|d| d.is_ascii_digit())) {
                let start = i;
                while i < chars.len() && chars[i].is_ascii_digit() { i += 1; }
                if i < chars.len() && chars[i] == '.' && !matches!(chars.get(i + 1), Some('*' | '/' | '\\' | '^' | '\'')) {
                    i += 1;
                    while i < chars.len() && chars[i].is_ascii_digit() { i += 1; }
                }
                if i < chars.len() && matches!(chars[i], 'e' | 'E') {
                    let mut j = i + 1;
                    if matches!(chars.get(j), Some('+' | '-')) { j += 1; }
                    if chars.get(j).is_some_and(|d| d.is_ascii_digit()) {
                        while j < chars.len() && chars[j].is_ascii_digit() { j += 1; }
                        i = j;
                    }
                }
                let text: String = chars[start..i].iter().collect();
                let value: f64 = text.parse().map_err(|_| err(format!("invalid number '{text}'")))?;
                let imaginary = matches!(chars.get(i), Some('i' | 'j' | 'I' | 'J')) && !chars.get(i + 1).is_some_and(|c| c.is_alphanumeric() || *c == '_');
                if imaginary {
                    i += 1;
                }
                push(&mut out, if imaginary { Tok::Imag(value) } else { Tok::Num(value) }, space);
                space = false;
                continue;
            }
            if c.is_alphabetic() || c == '_' {
                let start = i;
                while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_') { i += 1; }
                push(&mut out, Tok::Ident(chars[start..i].iter().collect()), space);
                space = false;
                continue;
            }
            if c == '"' || (c == '\'' && !is_transpose(&out, space, &brackets)) {
                let mut s = String::new();
                i += 1;
                loop {
                    let Some(&d) = chars.get(i) else { return Err(err("unterminated character string constant".into())) };
                    if d == c {
                        if chars.get(i + 1) == Some(&c) { s.push(c); i += 2; continue; }
                        i += 1;
                        break;
                    }
                    if c == '"' && d == '\\' && i + 1 < chars.len() {
                        s.push('\\');
                        s.push(chars[i + 1]);
                        i += 2;
                        continue;
                    }
                    s.push(d);
                    i += 1;
                }
                let s = if c == '"' { rustmatic::format::unescape(&s) } else { s };
                push(&mut out, Tok::Str(s), space);
                space = false;
                continue;
            }
            match c {
                ';' => { push(&mut out, Tok::Semi, space); i += 1; space = false; continue; }
                ',' => { push(&mut out, Tok::Comma, space); i += 1; space = false; continue; }
                _ => {}
            }
            let rest: String = chars[i..chars.len().min(i + 3)].iter().collect();
            let op = OPS.iter().chain(SINGLE.iter()).find(|o| rest.starts_with(**o));
            let Some(op) = op else { return Err(err(format!("parse error: invalid character '{c}'"))) };
            match *op {
                "(" | "[" | "{" => brackets.push(op.chars().next().unwrap()),
                ")" | "]" | "}" => { brackets.pop(); }
                _ => {}
            }
            push(&mut out, Tok::Op(leak(op)), space);
            i += op.chars().count();
            space = false;
        }
        if !continued && brackets.last() != Some(&'(') {
            out.push(Token { tok: Tok::Newline, line: line_no, space_before: false });
        }
    }
    out.push(Token { tok: Tok::Eof, line: src.lines().count() + 1, space_before: false });
    Ok(out)
}

fn char_byte(chars: &[char], i: usize) -> usize {
    chars[..i].iter().map(|c| c.len_utf8()).sum()
}

/// A quote is a transpose when it follows a value without a separating space (or outside brackets).
fn is_transpose(out: &[Token], space: bool, brackets: &[char]) -> bool {
    let Some(prev) = out.last() else { return false };
    let value_like = match &prev.tok {
        Tok::Num(_) | Tok::Imag(_) | Tok::Str(_) => true,
        Tok::Ident(n) => !matches!(n.as_str(), "case" | "if" | "elseif" | "while" | "until" | "switch" | "return"),
        Tok::Op(o) => matches!(*o, ")" | "]" | "}" | "'" | ".'"),
        _ => false,
    };
    value_like && !(space && matches!(brackets.last(), Some('[' | '{')))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toks(s: &str) -> Vec<Tok> {
        tokenize(s).unwrap().into_iter().map(|t| t.tok).collect()
    }

    #[test]
    fn imaginary_literals() {
        assert_eq!(toks("3i 2.5j")[..2], [Tok::Imag(3.0), Tok::Imag(2.5)]);
        assert_eq!(toks("3if")[0], Tok::Num(3.0));
    }

    #[test]
    fn numbers_and_operators() {
        assert_eq!(toks("1.5e3 .5"), vec![Tok::Num(1500.0), Tok::Num(0.5), Tok::Newline, Tok::Eof]);
        assert_eq!(toks("1./x")[..3], [Tok::Num(1.0), Tok::Op("./"), Tok::Ident("x".into())]);
        assert_eq!(toks("a != b")[1], Tok::Op("!="));
    }

    #[test]
    fn quotes_transpose_vs_string() {
        assert_eq!(toks("a'")[1], Tok::Op("'"));
        assert_eq!(toks("x = 'hi''s'")[2], Tok::Str("hi's".into()));
        assert_eq!(toks("[a' b']")[2], Tok::Op("'"));
        assert_eq!(toks("[a 'b']")[2], Tok::Str("b".into()));
        assert_eq!(toks("\"a\\n\"")[0], Tok::Str("a\n".into()));
    }

    #[test]
    fn comments_and_continuation() {
        assert_eq!(toks("x = 1 % c\n# d\n").len(), 6);
        assert_eq!(toks("x = 1 + ...\n 2").iter().filter(|t| **t == Tok::Newline).count(), 1);
        assert_eq!(toks("%{\nblock\n%}\nx").len(), 3);
    }
}
