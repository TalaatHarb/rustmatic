//! Octave/MATLAB syntax highlighting: a line-oriented tokenizer whose only cross-line state
//! is the nesting depth of `%{ ... %}` / `#{ ... #}` block comments, plus helpers that turn
//! per-character styles into ratatui spans for a horizontally scrolled viewport.

use ratatui::style::{Color, Modifier, Style};
use ratatui::text::Span;
use std::ops::Range;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Plain,
    Keyword,
    Builtin,
    Constant,
    Comment,
    Str,
    Number,
    Operator,
    Bracket,
    Continuation,
}

impl Kind {
    pub fn style(self) -> Style {
        let s = Style::default();
        match self {
            Kind::Plain => s,
            Kind::Keyword => s.fg(Color::Magenta).add_modifier(Modifier::BOLD),
            Kind::Builtin => s.fg(Color::Cyan),
            Kind::Constant => s.fg(Color::LightYellow),
            Kind::Comment => s.fg(Color::DarkGray).add_modifier(Modifier::ITALIC),
            Kind::Str => s.fg(Color::Green),
            Kind::Number => s.fg(Color::Yellow),
            Kind::Operator => s.fg(Color::LightBlue),
            Kind::Bracket => s.fg(Color::Gray),
            Kind::Continuation => s.fg(Color::DarkGray).add_modifier(Modifier::BOLD),
        }
    }
}

const KEYWORDS: &[&str] = &[
    "if", "elseif", "else", "end", "endif", "while", "endwhile", "for", "endfor", "do", "until", "switch", "case", "otherwise",
    "endswitch", "function", "endfunction", "return", "break", "continue", "try", "catch", "end_try_catch", "unwind_protect",
    "unwind_protect_cleanup", "end_unwind_protect", "global", "persistent", "parfor", "endparfor",
];

const CONSTANTS: &[&str] = &["pi", "e", "Inf", "inf", "NaN", "nan", "NA", "eps", "true", "false", "realmax", "realmin", "intmax", "intmin"];

/// Common builtin functions (a static list: the interpreter exposes no cheap lookup).
const BUILTINS: &[&str] = &[
    "abs", "acos", "acosh", "acot", "all", "angle", "any", "asin", "asinh", "atan", "atan2", "atanh", "axis", "bar", "cat", "ceil",
    "chol", "circshift", "clc", "clear", "close", "columns", "conj", "conv", "cos", "cosh", "cov", "cross", "cummax", "cummin",
    "cumprod", "cumsum", "deconv", "det", "diag", "diff", "disp", "display", "dot", "double", "eig", "error", "exist", "exit", "exp",
    "expm1", "eye", "factorial", "fclose", "feof", "fft", "fft2", "fftshift", "fgetl", "figure", "filter", "find", "fix", "fliplr",
    "flipud", "floor", "fopen", "fprintf", "gamma", "gcd", "grid", "hist", "hold", "horzcat", "hypot", "ifft", "ifftshift", "imag",
    "input", "interp1", "intersect", "inv", "isempty", "isequal", "isfield", "isnan", "isinf", "isnumeric", "isreal", "isscalar",
    "ischar", "isvector", "kron", "lcm", "legend", "length", "linspace", "log", "log10", "log1p", "log2", "logical", "logspace", "lu",
    "magic", "max", "mean", "median", "meshgrid", "min", "mod", "mode", "nchoosek", "ndims", "nnz", "norm", "num2str", "numel",
    "ones", "pinv", "plot", "polyfit", "polyval", "power", "primes", "print", "printf", "prod", "qr", "rand", "randi", "randn",
    "randperm", "rank", "real", "rem", "repmat", "reshape", "round", "rows", "semilogx", "semilogy", "setdiff", "sign", "sin",
    "sinh", "size", "sort", "sprintf", "sqrt", "std", "str2num", "strcat", "strcmp", "strrep", "strsplit", "strtrim", "subplot",
    "sum", "svd", "tan", "tanh", "tic", "title", "toc", "trace", "trapz", "tril", "triu", "union", "unique", "var", "vertcat",
    "warning", "xlabel", "xor", "ylabel", "zeros",
];

/// Highlighter state carried from one line to the next.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct State {
    /// Nesting depth of block comments.
    pub block: usize,
}

/// `Some(true)` for a block-comment opener line (`%{`), `Some(false)` for a closer (`%}`).
fn block_marker(line: &str) -> Option<bool> {
    match line.trim() {
        "%{" | "#{" => Some(true),
        "%}" | "#}" => Some(false),
        _ => None,
    }
}

fn advance(state: &mut State, line: &str) -> bool {
    match block_marker(line) {
        Some(true) => {
            state.block += 1;
            true
        }
        Some(false) if state.block > 0 => {
            state.block -= 1;
            true
        }
        _ => state.block > 0,
    }
}

/// The state at the start of `lines[row]` (cheap: only block-comment markers matter).
pub fn state_at(lines: &[String], row: usize) -> State {
    let mut s = State::default();
    for l in &lines[..row.min(lines.len())] {
        advance(&mut s, l);
    }
    s
}

fn is_ident(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

/// Classifies every character of `line`, updating `state` for the next line.
pub fn line(text: &str, state: &mut State) -> Vec<Kind> {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut out = vec![Kind::Plain; n];
    if advance(state, text) {
        out.fill(Kind::Comment);
        return out;
    }
    let mut i = 0;
    while i < n {
        let c = chars[i];
        let start = i;
        let next = chars.get(i + 1).copied();
        let kind = match c {
            '%' | '#' => {
                i = n;
                Kind::Comment
            }
            '.' if next == Some('.') && chars.get(i + 2) == Some(&'.') => {
                out[i..i + 3].fill(Kind::Continuation);
                out[i + 3..].fill(Kind::Comment);
                break;
            }
            '"' => {
                i += 1;
                while i < n {
                    match chars[i] {
                        '\\' => i += 2,
                        '"' if chars.get(i + 1) == Some(&'"') => i += 2,
                        '"' => {
                            i += 1;
                            break;
                        }
                        _ => i += 1,
                    }
                }
                i = i.min(n);
                Kind::Str
            }
            '\'' => {
                let transpose = i > 0 && matches!(chars[i - 1], c if is_ident(c) || matches!(c, ')' | ']' | '}' | '.' | '\''));
                if transpose {
                    i += 1;
                    Kind::Operator
                } else {
                    i += 1;
                    while i < n {
                        if chars[i] == '\'' {
                            if chars.get(i + 1) == Some(&'\'') {
                                i += 2;
                                continue;
                            }
                            i += 1;
                            break;
                        }
                        i += 1;
                    }
                    Kind::Str
                }
            }
            c if c.is_ascii_digit() || (c == '.' && next.is_some_and(|d| d.is_ascii_digit()) && !(i > 0 && is_ident(chars[i - 1]))) => {
                i = number_end(&chars, i);
                Kind::Number
            }
            c if c.is_alphabetic() || c == '_' => {
                while i < n && is_ident(chars[i]) {
                    i += 1;
                }
                let word: String = chars[start..i].iter().collect();
                // A field access such as `s.end` is not a keyword.
                let field = start > 0 && chars[start - 1] == '.';
                if field {
                    Kind::Plain
                } else if KEYWORDS.contains(&word.as_str()) {
                    Kind::Keyword
                } else if CONSTANTS.contains(&word.as_str()) {
                    Kind::Constant
                } else if BUILTINS.contains(&word.as_str()) {
                    Kind::Builtin
                } else {
                    Kind::Plain
                }
            }
            '(' | ')' | '[' | ']' | '{' | '}' => {
                i += 1;
                Kind::Bracket
            }
            '+' | '-' | '*' | '/' | '\\' | '^' | '<' | '>' | '=' | '&' | '|' | '~' | '!' | ':' | ',' | ';' | '.' | '@' => {
                i += 1;
                Kind::Operator
            }
            _ => {
                i += 1;
                Kind::Plain
            }
        };
        out[start..i].fill(kind);
    }
    out
}

/// End (exclusive) of the number literal starting at `i`.
fn number_end(chars: &[char], mut i: usize) -> usize {
    let n = chars.len();
    let at = |k: usize| chars.get(k).copied();
    if at(i) == Some('0') && matches!(at(i + 1), Some('x' | 'X')) && at(i + 2).is_some_and(|c| c.is_ascii_hexdigit()) {
        i += 2;
        while i < n && chars[i].is_ascii_hexdigit() {
            i += 1;
        }
        return i;
    }
    while i < n && chars[i].is_ascii_digit() {
        i += 1;
    }
    // `3.^2` and `x.'` keep the dot as part of the operator.
    if at(i) == Some('.') && !matches!(at(i + 1), Some('*' | '/' | '\\' | '^' | '\'' | '.')) {
        i += 1;
        while i < n && chars[i].is_ascii_digit() {
            i += 1;
        }
    }
    if matches!(at(i), Some('e' | 'E' | 'd' | 'D')) {
        let mut k = i + 1;
        if matches!(at(k), Some('+' | '-')) {
            k += 1;
        }
        if at(k).is_some_and(|c| c.is_ascii_digit()) {
            i = k;
            while i < n && chars[i].is_ascii_digit() {
                i += 1;
            }
        }
    }
    if matches!(at(i), Some('i' | 'j' | 'I' | 'J')) && !at(i + 1).is_some_and(is_ident) {
        i += 1;
    }
    i
}

/// Per-character styles of one line of code.
pub fn styles(text: &str, state: &mut State) -> Vec<Style> {
    line(text, state).into_iter().map(Kind::style).collect()
}

/// Styles for a command-window line: `>> command` echoes are highlighted as code, errors
/// are red and warnings yellow.
pub fn console_styles(text: &str) -> Vec<Style> {
    let n = text.chars().count();
    if let Some(cmd) = text.strip_prefix(">> ") {
        let mut s = vec![Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD); 3];
        s.extend(styles(cmd, &mut State::default()));
        s
    } else if text.starts_with("error:") {
        vec![Style::default().fg(Color::LightRed); n]
    } else if text.starts_with("warning:") {
        vec![Style::default().fg(Color::Yellow); n]
    } else {
        vec![]
    }
}

/// The part of line `row` covered by the ordered selection `start..end` (end exclusive);
/// rows before the end line extend past their last char to include the line break.
pub fn line_selection(start: (usize, usize), end: (usize, usize), row: usize) -> Option<Range<usize>> {
    if row < start.0 || row > end.0 {
        return None;
    }
    let from = if row == start.0 { start.1 } else { 0 };
    let to = if row == end.0 { end.1 } else { usize::MAX };
    Some(from..to)
}

/// The style used for selected text.
pub fn selected(style: Style) -> Style {
    style.add_modifier(Modifier::REVERSED)
}

/// Builds the spans for columns `left..left + width` of `text`, merging runs of equal style.
/// Characters in `sel` are shown reversed; a selection reaching past the end of the text
/// (covering the line break) adds one reversed blank cell.
pub fn render(text: &str, styles: &[Style], left: usize, width: usize, sel: Option<Range<usize>>) -> Vec<Span<'static>> {
    let mut spans: Vec<Span<'static>> = vec![];
    let mut run = String::new();
    let mut run_style = Style::default();
    let push = |c: char, style: Style, spans: &mut Vec<Span<'static>>, run: &mut String, run_style: &mut Style| {
        if style != *run_style && !run.is_empty() {
            spans.push(Span::styled(std::mem::take(run), *run_style));
        }
        *run_style = style;
        run.push(c);
    };
    for (i, c) in text.chars().enumerate() {
        if i < left {
            continue;
        }
        if i >= left + width {
            break;
        }
        let c = if c.is_control() { ' ' } else { c };
        let mut style = styles.get(i).copied().unwrap_or_default();
        if sel.as_ref().is_some_and(|r| r.contains(&i)) {
            style = selected(style);
        }
        push(c, style, &mut spans, &mut run, &mut run_style);
    }
    let len = text.chars().count();
    if sel.as_ref().is_some_and(|r| r.end > len && r.start <= len) && len >= left && len < left + width {
        push(' ', selected(Style::default()), &mut spans, &mut run, &mut run_style);
    }
    if !run.is_empty() {
        spans.push(Span::styled(run, run_style));
    }
    spans
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(text: &str) -> Vec<Kind> {
        line(text, &mut State::default())
    }

    /// One letter per char: k=keyword b=builtin c=comment s=string n=number o=operator
    /// (b)r=bracket .=plain/space K=constant ~=continuation.
    fn code(text: &str) -> String {
        kinds(text)
            .into_iter()
            .map(|k| match k {
                Kind::Plain => '.',
                Kind::Keyword => 'k',
                Kind::Builtin => 'b',
                Kind::Constant => 'K',
                Kind::Comment => 'c',
                Kind::Str => 's',
                Kind::Number => 'n',
                Kind::Operator => 'o',
                Kind::Bracket => 'r',
                Kind::Continuation => '~',
            })
            .collect()
    }

    #[test]
    fn transpose_versus_string() {
        assert_eq!(code("a'"), ".o");
        assert_eq!(code("x = a' + 'b'"), "..o..o.o.sss");
        assert_eq!(code("[1 2]''"), "rn.nroo");
        assert_eq!(code("x.'"), ".oo");
        assert_eq!(code("a '"), "..s");
        assert_eq!(code("disp('it''s')"), "bbbbrsssssssr");
    }

    #[test]
    fn comments_and_strings() {
        assert_eq!(code("x = 1 % note"), "..o.n.cccccc");
        assert_eq!(code("s = '50%' # c"), "..o.sssss.ccc");
        assert_eq!(code(r#"t = "a\"%b" % c"#), "..o.sssssss.ccc");
        assert_eq!(code(r#""say ""hi""""#), "ssssssssssss");
        assert_eq!(code("x = [1, ... comment"), "..o.rno.~~~cccccccc");
    }

    #[test]
    fn block_comments_span_lines() {
        let lines: Vec<String> = ["x = 1", "%{", "if % not code", "  #{", "nested", "  #}", "still", "%}", "end"].map(String::from).to_vec();
        let mut s = State::default();
        let all: Vec<Vec<Kind>> = lines.iter().map(|l| line(l, &mut s)).collect();
        assert_eq!(all[0][0], Kind::Plain);
        for k in &all[1..8] {
            assert!(k.iter().all(|k| *k == Kind::Comment), "{k:?}");
        }
        assert_eq!(all[8], vec![Kind::Keyword; 3]);
        assert_eq!(state_at(&lines, 4).block, 2);
        assert_eq!(state_at(&lines, 8).block, 0);
        // An unmatched closer is just a comment line and does not underflow.
        assert_eq!(code("%}"), "cc");
    }

    #[test]
    fn numbers() {
        assert_eq!(code("12 3.5 .5 1e-3 2.5E+10 0x1F 3i 2.5j"), "nn.nnn.nn.nnnn.nnnnnnn.nnnn.nn.nnnn");
        assert_eq!(code("3.^2"), "noon");
        assert_eq!(code("x2 = 1:end"), "...o.nokkk");
        assert_eq!(code("1ex"), "n..");
    }

    #[test]
    fn keywords_builtins_and_fields() {
        assert_eq!(code("for k = 1:n"), "kkk...o.no.");
        assert_eq!(code("y = zeros(pi)"), "..o.bbbbbrKKr");
        assert_eq!(code("s.end"), ".o...");
    }

    #[test]
    fn render_slices_and_marks_selection() {
        let st = styles("if x", &mut State::default());
        let spans = render("if x", &st, 1, 10, Some(2..9));
        let text: Vec<&str> = spans.iter().map(|s| s.content.as_ref()).collect();
        assert_eq!(text, ["f", " x "]);
        assert_eq!(spans[0].style, Kind::Keyword.style());
        assert!(spans[1].style.add_modifier.contains(Modifier::REVERSED));
        assert_eq!(console_styles("error: boom")[0].fg, Some(Color::LightRed));
        assert_eq!(console_styles(">> if")[3], Kind::Keyword.style());
    }
}
