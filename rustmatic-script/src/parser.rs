//! Recursive-descent parser producing [`crate::ast`] nodes.

use crate::ScriptError;
use crate::ast::*;
use crate::lexer::{Tok, Token, tokenize};

const COMMANDS: [&str; 15] = ["hold", "close", "clear", "clc", "format", "more", "pkg", "grid", "axis", "type", "who", "whos", "exist", "which", "clearvars"];

/// File-system commands whose command-syntax arguments are raw words such as `data.txt`,
/// `-ascii` or `..` (`save data.txt x -ascii`, `cd ..`).
const WORD_COMMANDS: [&str; 15] =
    ["save", "load", "cd", "mkdir", "rmdir", "delete", "addpath", "rmpath", "ls", "dir", "copyfile", "movefile", "unlink", "run", "source"];

/// Parses source text into the shared [`ast`] representation used by the interpreter and
/// transpiler, returning a source-positioned [`ScriptError`] on syntax failure.
pub fn parse(src: &str) -> Result<Vec<Stmt>, ScriptError> {
    let mut p = Parser { toks: tokenize(src)?, pos: 0, index_depth: 0, matrix_depth: 0 };
    let stmts = p.block(&[])?;
    if !matches!(p.peek(), Tok::Eof) {
        return Err(p.err(format!("parse error near '{}'", p.describe())));
    }
    Ok(stmts)
}

struct Parser {
    toks: Vec<Token>,
    pos: usize,
    index_depth: usize,
    matrix_depth: usize,
}

type PResult<T> = Result<T, ScriptError>;

impl Parser {
    fn peek(&self) -> &Tok {
        &self.toks[self.pos].tok
    }
    fn peek_at(&self, n: usize) -> &Tok {
        &self.toks[(self.pos + n).min(self.toks.len() - 1)].tok
    }
    fn line(&self) -> usize {
        self.toks[self.pos].line
    }
    fn err(&self, msg: String) -> ScriptError {
        ScriptError::parse(self.line(), msg)
    }
    fn describe(&self) -> String {
        match self.peek() {
            Tok::Num(n) | Tok::Imag(n) => n.to_string(),
            Tok::Str(s) | Tok::Ident(s) => s.clone(),
            Tok::Op(o) => o.to_string(),
            Tok::Newline => "newline".into(),
            Tok::Semi => ";".into(),
            Tok::Comma => ",".into(),
            Tok::Eof => "end of input".into(),
        }
    }
    fn next(&mut self) -> Tok {
        let t = self.toks[self.pos].tok.clone();
        if self.pos < self.toks.len() - 1 { self.pos += 1; }
        t
    }
    fn is_op(&self, op: &str) -> bool {
        matches!(self.peek(), Tok::Op(o) if *o == op)
    }
    fn eat_op(&mut self, op: &str) -> bool {
        let hit = self.is_op(op);
        if hit { self.next(); }
        hit
    }
    fn expect_op(&mut self, op: &str) -> PResult<()> {
        if self.eat_op(op) { Ok(()) } else { Err(self.err(format!("parse error: expected '{op}' near '{}'", self.describe()))) }
    }
    fn is_kw(&self, kw: &str) -> bool {
        matches!(self.peek(), Tok::Ident(n) if n == kw)
    }
    fn ident(&mut self) -> PResult<String> {
        match self.next() {
            Tok::Ident(n) => Ok(n),
            _ => { self.pos -= 1; Err(self.err(format!("parse error: expected identifier near '{}'", self.describe()))) }
        }
    }
    fn skip_separators(&mut self) {
        while matches!(self.peek(), Tok::Newline | Tok::Semi | Tok::Comma) { self.next(); }
    }

    /// Parses statements until one of `terminators` (an identifier keyword) is next.
    fn block(&mut self, terminators: &[&str]) -> PResult<Vec<Stmt>> {
        let mut out = vec![];
        loop {
            self.skip_separators();
            match self.peek() {
                Tok::Eof => return Ok(out),
                Tok::Ident(n) if terminators.contains(&n.as_str()) => return Ok(out),
                _ => out.push(self.statement()?),
            }
        }
    }

    fn end_block(&mut self, names: &[&str]) -> PResult<()> {
        if let Tok::Ident(n) = self.peek() {
            if names.contains(&n.as_str()) { self.next(); return Ok(()); }
        }
        Err(self.err(format!("parse error: expected '{}' near '{}'", names[0], self.describe())))
    }

    /// Consumes the statement terminator, returning whether output should be printed.
    fn terminator(&mut self) -> PResult<bool> {
        match self.peek() {
            Tok::Semi => { self.next(); Ok(false) }
            Tok::Comma | Tok::Newline => { self.next(); Ok(true) }
            Tok::Eof => Ok(true),
            Tok::Ident(n) if matches!(n.as_str(), "end" | "endif" | "endfor" | "endwhile" | "endfunction" | "endswitch" | "else" | "elseif" | "case" | "otherwise" | "catch" | "end_try_catch" | "until") => Ok(true),
            _ => Err(self.err(format!("parse error near '{}'", self.describe()))),
        }
    }

    /// Whether the word after a [`WORD_COMMANDS`] name starts command syntax: it is on the
    /// same line, separated by whitespace, and is not an assignment or call (`save = 1`, `dir (x)`).
    fn word_command_follows(&self) -> bool {
        let Some(next) = self.toks.get(self.pos + 1) else { return false };
        if !next.space_before {
            return false;
        }
        match &next.tok {
            Tok::Ident(_) | Tok::Str(_) | Tok::Num(_) => !matches!(self.peek_at(2), Tok::Op("=")),
            Tok::Op(op) => !matches!(*op, "=" | "(" | "[" | "{") && self.toks.get(self.pos + 2).is_some_and(|t| !t.space_before && !matches!(t.tok, Tok::Newline | Tok::Semi | Tok::Comma | Tok::Eof)),
            _ => false,
        }
    }

    /// Collects whitespace-separated raw words up to the statement terminator.
    fn command_words(&mut self) -> PResult<Vec<String>> {
        let mut args: Vec<String> = vec![];
        loop {
            let t = &self.toks[self.pos];
            let text = match &t.tok {
                Tok::Ident(s) | Tok::Str(s) => s.clone(),
                Tok::Num(n) => format!("{n}"),
                Tok::Op(o) => o.to_string(),
                _ => break,
            };
            match args.last_mut() {
                Some(last) if !t.space_before => last.push_str(&text),
                _ => args.push(text),
            }
            self.next();
        }
        self.terminator()?;
        Ok(args)
    }

    fn statement(&mut self) -> PResult<Stmt> {
        if let Tok::Ident(name) = self.peek().clone() {
            match name.as_str() {
                "if" => return self.if_stmt(),
                "while" => {
                    self.next();
                    let cond = self.expr()?;
                    let body = self.block(&["end", "endwhile"])?;
                    self.end_block(&["end", "endwhile"])?;
                    return Ok(Stmt::While { cond, body });
                }
                "do" => {
                    self.next();
                    let body = self.block(&["until"])?;
                    self.end_block(&["until"])?;
                    let cond = self.expr()?;
                    return Ok(Stmt::DoUntil { body, cond });
                }
                "for" | "parfor" => return self.for_stmt(),
                "switch" => return self.switch_stmt(),
                "try" => return self.try_stmt(),
                "function" => return self.function(),
                "break" | "continue" | "return" => {
                    self.next();
                    self.terminator()?;
                    return Ok(match name.as_str() { "break" => Stmt::Break, "continue" => Stmt::Continue, _ => Stmt::Return });
                }
                n if COMMANDS.contains(&n) && matches!(self.peek_at(1), Tok::Ident(_)) => {
                    self.next();
                    let mut args = vec![];
                    while let Tok::Ident(a) = self.peek().clone() { args.push(a); self.next(); }
                    self.terminator()?;
                    return Ok(Stmt::Command { name, args });
                }
                n if WORD_COMMANDS.contains(&n) && self.word_command_follows() => {
                    self.next();
                    return Ok(Stmt::Command { name, args: self.command_words()? });
                }
                _ => {}
            }
        }
        self.simple_statement()
    }

    fn simple_statement(&mut self) -> PResult<Stmt> {
        if let (Tok::Ident(name), Tok::Op(a), Tok::Op(b)) = (self.peek().clone(), self.peek_at(1).clone(), self.peek_at(2).clone()) {
            if a == b && (a == "+" || a == "-") {
                self.next();
                self.next();
                self.next();
                let op = if a == "+" { BinOp::Add } else { BinOp::Sub };
                let value = Expr::Binary(op, Box::new(Expr::Ident(name.clone())), Box::new(Expr::Num(1.0)));
                let print = self.terminator()?;
                return Ok(Stmt::Assign { targets: vec![LValue::var(name)], value, print });
            }
        }
        let lhs = self.expr()?;
        let compound = [("+=", BinOp::Add), ("-=", BinOp::Sub), ("*=", BinOp::Mul), ("/=", BinOp::Div)]
            .into_iter()
            .find(|(s, _)| self.is_op(s));
        if let Some((_, op)) = compound {
            self.next();
            let rhs = self.expr()?;
            let target = self.to_lvalue(&lhs)?;
            let value = Expr::Binary(op, Box::new(lhs), Box::new(rhs));
            let print = self.terminator()?;
            return Ok(Stmt::Assign { targets: vec![target], value, print });
        }
        if self.eat_op("=") {
            let targets = match &lhs {
                Expr::Matrix(rows) if rows.len() == 1 => rows[0].iter().map(|e| self.to_lvalue(e)).collect::<PResult<Vec<_>>>()?,
                other => vec![self.to_lvalue(other)?],
            };
            let value = self.expr()?;
            let print = self.terminator()?;
            return Ok(Stmt::Assign { targets, value, print });
        }
        let print = self.terminator()?;
        Ok(Stmt::Expr { expr: lhs, print })
    }

    fn to_lvalue(&self, e: &Expr) -> PResult<LValue> {
        let mut chain = vec![];
        let mut cur = e;
        let name = loop {
            match cur {
                Expr::Ident(n) => break n.clone(),
                Expr::Index(base, args) => { chain.push(LIndex::Paren(args.clone())); cur = base; }
                Expr::CellIndex(base, args) => { chain.push(LIndex::Brace(args.clone())); cur = base; }
                Expr::Field(base, f) => { chain.push(LIndex::Field(f.clone())); cur = base; }
                Expr::DynField(base, f) => { chain.push(LIndex::DynField((**f).clone())); cur = base; }
                _ => return Err(self.err("invalid assignment target".into())),
            }
        };
        chain.reverse();
        if let [LIndex::Paren(args)] = chain.as_slice() {
            return Ok(LValue { name, indices: Some(args.clone()), chain: vec![] });
        }
        Ok(LValue { name, indices: None, chain })
    }

    fn if_stmt(&mut self) -> PResult<Stmt> {
        self.next();
        let mut branches = vec![];
        let cond = self.expr()?;
        branches.push((cond, self.block(&["elseif", "else", "end", "endif"])?));
        let mut otherwise = vec![];
        loop {
            if self.is_kw("elseif") {
                self.next();
                let cond = self.expr()?;
                branches.push((cond, self.block(&["elseif", "else", "end", "endif"])?));
            } else if self.is_kw("else") {
                self.next();
                otherwise = self.block(&["end", "endif"])?;
            } else {
                self.end_block(&["end", "endif"])?;
                return Ok(Stmt::If { branches, otherwise });
            }
        }
    }

    fn for_stmt(&mut self) -> PResult<Stmt> {
        self.next();
        let paren = self.eat_op("(");
        let name = self.ident()?;
        self.expect_op("=")?;
        let range = self.expr()?;
        if paren { self.expect_op(")")?; }
        let body = self.block(&["end", "endfor", "endparfor"])?;
        self.end_block(&["end", "endfor", "endparfor"])?;
        Ok(Stmt::For { var: LValue::var(name), range, body })
    }

    fn switch_stmt(&mut self) -> PResult<Stmt> {
        self.next();
        let subject = self.expr()?;
        self.skip_separators();
        let (mut cases, mut otherwise) = (vec![], vec![]);
        loop {
            self.skip_separators();
            if self.is_kw("case") {
                self.next();
                let labels = if self.is_op("{") {
                    self.next();
                    let mut v = vec![];
                    while !self.is_op("}") { v.push(self.expr()?); self.eat_comma(); }
                    self.next();
                    v
                } else {
                    vec![self.expr()?]
                };
                cases.push((labels, self.block(&["case", "otherwise", "end", "endswitch"])?));
            } else if self.is_kw("otherwise") {
                self.next();
                otherwise = self.block(&["case", "otherwise", "end", "endswitch"])?;
            } else {
                self.end_block(&["end", "endswitch"])?;
                return Ok(Stmt::Switch { subject, cases, otherwise });
            }
        }
    }

    fn eat_comma(&mut self) {
        if matches!(self.peek(), Tok::Comma) { self.next(); }
    }

    fn try_stmt(&mut self) -> PResult<Stmt> {
        self.next();
        self.eat_comma();
        let body = self.block(&["catch", "end", "end_try_catch"])?;
        let (mut var, mut handler) = (None, vec![]);
        if self.is_kw("catch") {
            let catch_line = self.line();
            self.next();
            if let Tok::Ident(n) = self.peek().clone() {
                if self.line() == catch_line && !matches!(self.peek_at(1), Tok::Op("=") | Tok::Op("(")) { var = Some(n); self.next(); }
            }
            handler = self.block(&["end", "end_try_catch"])?;
        }
        self.end_block(&["end", "end_try_catch"])?;
        Ok(Stmt::Try { body, var, handler })
    }

    fn function(&mut self) -> PResult<Stmt> {
        let first = self.line();
        self.next();
        let mut outputs = vec![];
        let name;
        if self.eat_op("[") {
            while !self.is_op("]") { outputs.push(self.ident()?); self.eat_comma(); }
            self.next();
            self.expect_op("=")?;
            name = self.ident()?;
        } else {
            let first = self.ident()?;
            if self.eat_op("=") { outputs.push(first); name = self.ident()?; } else { name = first; }
        }
        let mut params = vec![];
        if self.eat_op("(") {
            while !self.is_op(")") {
                if self.eat_op("~") { params.push("~".to_string()); } else { params.push(self.ident()?); }
                self.eat_comma();
            }
            self.next();
        }
        let body = self.block(&["end", "endfunction", "function"])?;
        if !self.is_kw("function") && !matches!(self.peek(), Tok::Eof) {
            self.end_block(&["end", "endfunction"])?;
        }
        let last = self.toks[self.pos.saturating_sub(1)].line.max(first);
        Ok(Stmt::Function(FuncDef { name, params, outputs, body, lines: (first, last) }))
    }

    /// Parses an expression at the current token position.
    pub fn expr(&mut self) -> PResult<Expr> {
        self.binary_level(0)
    }

    fn binary_level(&mut self, level: usize) -> PResult<Expr> {
        const LEVELS: [&[(&str, BinOp)]; 5] = [
            &[("||", BinOp::OrOr)],
            &[("&&", BinOp::AndAnd)],
            &[("|", BinOp::Or)],
            &[("&", BinOp::And)],
            &[("==", BinOp::Eq), ("~=", BinOp::Ne), ("!=", BinOp::Ne), ("<=", BinOp::Le), (">=", BinOp::Ge), ("<", BinOp::Lt), (">", BinOp::Gt)],
        ];
        if level == LEVELS.len() { return self.range(); }
        let mut lhs = self.binary_level(level + 1)?;
        while let Some((_, op)) = LEVELS[level].iter().find(|(s, _)| self.is_op(s)) {
            let op = *op;
            self.next();
            let rhs = self.binary_level(level + 1)?;
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn range(&mut self) -> PResult<Expr> {
        let first = self.additive()?;
        if !self.is_op(":") || self.colon_is_magic() { return Ok(first); }
        self.next();
        let second = self.additive()?;
        if self.is_op(":") && !self.colon_is_magic() {
            self.next();
            let third = self.additive()?;
            return Ok(Expr::Range(Box::new(first), Some(Box::new(second)), Box::new(third)));
        }
        Ok(Expr::Range(Box::new(first), None, Box::new(second)))
    }

    /// A `:` followed by `,` or `)` is the magic colon, never a range operator.
    fn colon_is_magic(&self) -> bool {
        matches!(self.peek_at(1), Tok::Comma | Tok::Op(")"))
    }

    /// Inside `[...]`, `a -b` starts a new element while `a - b` and `a-b` are subtraction.
    fn matrix_element_break(&self) -> bool {
        self.matrix_depth > 0
            && self.toks[self.pos].space_before
            && !self.toks[self.pos + 1].space_before
    }

    fn additive(&mut self) -> PResult<Expr> {
        let mut lhs = self.multiplicative()?;
        loop {
            let op = if self.is_op("+") { BinOp::Add } else if self.is_op("-") { BinOp::Sub } else { break };
            if self.matrix_element_break() { break; }
            self.next();
            let rhs = self.multiplicative()?;
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn multiplicative(&mut self) -> PResult<Expr> {
        let mut lhs = self.unary()?;
        loop {
            let op = [("*", BinOp::Mul), ("/", BinOp::Div), ("\\", BinOp::LDiv), (".*", BinOp::EMul), ("./", BinOp::EDiv), (".\\", BinOp::ELDiv)]
                .into_iter()
                .find(|(s, _)| self.is_op(s));
            let Some((_, op)) = op else { break };
            self.next();
            let rhs = self.unary()?;
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn unary(&mut self) -> PResult<Expr> {
        let op = if self.is_op("-") { Some(UnOp::Neg) } else if self.is_op("+") { Some(UnOp::Plus) } else if self.is_op("!") || self.is_op("~") { Some(UnOp::Not) } else { None };
        let Some(op) = op else { return self.power() };
        if op == UnOp::Not && matches!(self.peek_at(1), Tok::Comma | Tok::Op("]")) {
            self.next();
            return Ok(Expr::Ident("~".into()));
        }
        self.next();
        Ok(Expr::Unary(op, Box::new(self.unary()?)))
    }

    fn power(&mut self) -> PResult<Expr> {
        let mut base = self.postfix()?;
        loop {
            let op = if self.is_op("^") { BinOp::Pow } else if self.is_op(".^") { BinOp::EPow } else { break };
            self.next();
            let exp = self.power_operand()?;
            base = Expr::Binary(op, Box::new(base), Box::new(exp));
        }
        Ok(base)
    }

    fn power_operand(&mut self) -> PResult<Expr> {
        let op = if self.is_op("-") { Some(UnOp::Neg) } else if self.is_op("+") { Some(UnOp::Plus) } else if self.is_op("!") || self.is_op("~") { Some(UnOp::Not) } else { None };
        match op {
            Some(op) => { self.next(); Ok(Expr::Unary(op, Box::new(self.power_operand()?))) }
            None => self.postfix(),
        }
    }

    fn postfix(&mut self) -> PResult<Expr> {
        let mut e = self.primary()?;
        loop {
            if self.is_op("(") && !(self.matrix_depth > 0 && self.toks[self.pos].space_before) {
                self.next();
                let args = self.args(")")?;
                e = Expr::Index(Box::new(e), args);
            } else if self.is_op("{") && !(self.matrix_depth > 0 && self.toks[self.pos].space_before) {
                self.next();
                let args = self.args("}")?;
                e = Expr::CellIndex(Box::new(e), args);
            } else if self.is_op("'") || self.is_op(".'") {
                let conj = self.is_op("'");
                self.next();
                e = Expr::Transpose(Box::new(e), conj);
            } else if self.is_op(".") && matches!(self.peek_at(1), Tok::Ident(_)) {
                self.next();
                e = Expr::Field(Box::new(e), self.ident()?);
            } else if self.is_op(".") && matches!(self.peek_at(1), Tok::Op("(")) {
                self.next();
                self.next();
                let saved = (self.matrix_depth, self.index_depth);
                (self.matrix_depth, self.index_depth) = (0, 0);
                let name = self.expr();
                (self.matrix_depth, self.index_depth) = saved;
                let name = name?;
                self.expect_op(")")?;
                e = Expr::DynField(Box::new(e), Box::new(name));
            } else {
                return Ok(e);
            }
        }
    }

    fn args(&mut self, close: &str) -> PResult<Vec<Expr>> {
        self.index_depth += 1;
        let saved_matrix = std::mem::take(&mut self.matrix_depth);
        let mut args = vec![];
        while !self.is_op(close) {
            if self.is_op(":") && matches!(self.peek_at(1), Tok::Comma | Tok::Op(")") | Tok::Op("}")) {
                self.next();
                args.push(Expr::Colon);
            } else {
                args.push(self.expr()?);
            }
            if matches!(self.peek(), Tok::Comma) { self.next(); } else if !self.is_op(close) {
                return Err(self.err(format!("parse error: expected '{close}' near '{}'", self.describe())));
            }
        }
        self.next();
        self.matrix_depth = saved_matrix;
        self.index_depth -= 1;
        Ok(args)
    }

    fn primary(&mut self) -> PResult<Expr> {
        match self.next() {
            Tok::Num(n) => Ok(Expr::Num(n)),
            Tok::Imag(n) => Ok(Expr::Imag(n)),
            Tok::Str(s) => Ok(Expr::Str(s)),
            Tok::Ident(n) if n == "end" && self.index_depth > 0 => Ok(Expr::End),
            Tok::Ident(n) => Ok(Expr::Ident(n)),
            Tok::Op("(") => {
                let saved = (self.matrix_depth, self.index_depth);
                self.matrix_depth = 0;
                self.index_depth = saved.1;
                let e = self.expr()?;
                self.matrix_depth = saved.0;
                self.expect_op(")")?;
                Ok(e)
            }
            Tok::Op("[") => self.matrix("]"),
            Tok::Op("{") => self.matrix("}"),
            Tok::Op(":") => Ok(Expr::Colon),
            Tok::Op("@") => self.handle(),
            _ => {
                self.pos -= 1;
                Err(self.err(format!("parse error near '{}'", self.describe())))
            }
        }
    }

    /// Parses the remainder of `@name` or `@(params) body` after the `@`.
    fn handle(&mut self) -> PResult<Expr> {
        if let Tok::Ident(name) = self.peek().clone() {
            self.next();
            return Ok(Expr::FuncHandle(name));
        }
        if !self.eat_op("(") {
            return Err(self.err(format!("parse error near '@{}'", self.describe())));
        }
        let mut params = vec![];
        while !self.is_op(")") {
            if self.eat_op("~") || self.eat_op("!") {
                params.push("~".to_string());
            } else {
                params.push(self.ident()?);
            }
            if matches!(self.peek(), Tok::Comma) { self.next(); } else if !self.is_op(")") {
                return Err(self.err(format!("parse error: expected ')' near '{}'", self.describe())));
            }
        }
        self.next();
        let saved = (self.matrix_depth, self.index_depth);
        self.matrix_depth = 0;
        self.index_depth = 0;
        let body = self.expr();
        (self.matrix_depth, self.index_depth) = saved;
        Ok(Expr::AnonFn(params, Box::new(body?)))
    }

    fn matrix(&mut self, close: &'static str) -> PResult<Expr> {
        self.matrix_depth += 1;
        let mut rows: Vec<Vec<Expr>> = vec![];
        let mut cur: Vec<Expr> = vec![];
        loop {
            match self.peek() {
                Tok::Op(c) if *c == close => { self.next(); break; }
                Tok::Semi | Tok::Newline => { self.next(); if !cur.is_empty() { rows.push(std::mem::take(&mut cur)); } }
                Tok::Comma => { self.next(); }
                Tok::Eof => return Err(self.err(format!("parse error: unterminated {} literal", if close == "]" { "matrix" } else { "cell" }))),
                _ => cur.push(self.expr()?),
            }
        }
        if !cur.is_empty() { rows.push(cur); }
        self.matrix_depth -= 1;
        Ok(if close == "]" { Expr::Matrix(rows) } else { Expr::Cell(rows) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expr(src: &str) -> Expr {
        match parse(src).unwrap().remove(0) {
            Stmt::Expr { expr, .. } => expr,
            other => panic!("not an expression: {other:?}"),
        }
    }

    #[test]
    fn precedence() {
        // -2^2 is -(2^2)
        assert!(matches!(expr("-2^2"), Expr::Unary(UnOp::Neg, inner) if matches!(*inner, Expr::Binary(BinOp::Pow, ..))));
        assert!(matches!(expr("1+2*3"), Expr::Binary(BinOp::Add, _, rhs) if matches!(*rhs, Expr::Binary(BinOp::Mul, ..))));
        assert!(matches!(expr("2^-1"), Expr::Binary(BinOp::Pow, ..)));
        assert!(matches!(expr("1:2:10"), Expr::Range(_, Some(_), _)));
        assert!(matches!(expr("a < b && c"), Expr::Binary(BinOp::AndAnd, ..)));
    }

    #[test]
    fn matrix_whitespace_rules() {
        let Expr::Matrix(rows) = expr("[1 -2; 3 - 4, 5-6]") else { panic!() };
        assert_eq!(rows[0].len(), 2);
        assert_eq!(rows[1].len(), 2);
        let Expr::Matrix(rows) = expr("[a' b']") else { panic!() };
        assert_eq!(rows[0].len(), 2);
    }

    #[test]
    fn statements() {
        let s = parse("x = 1;\nif x > 0, y = 2; else y = 3; end\nfor i = 1:3\n disp(i)\nend\n[m, i] = max([1 2]);").unwrap();
        assert_eq!(s.len(), 4);
        assert!(matches!(&s[0], Stmt::Assign { print: false, .. }));
        assert!(matches!(&s[3], Stmt::Assign { targets, .. } if targets.len() == 2));
        assert!(matches!(&parse("x(end+1) = 5").unwrap()[0], Stmt::Assign { targets, .. } if targets[0].indices.is_some()));
    }

    #[test]
    fn functions_commands_and_errors() {
        let s = parse("function r = f(a, b)\n r = a + b;\nend\nhold on\nx += 1").unwrap();
        assert!(matches!(&s[0], Stmt::Function(f) if f.params.len() == 2 && f.outputs == vec!["r".to_string()]));
        assert!(matches!(&s[1], Stmt::Command { name, args } if name == "hold" && args == &vec!["on".to_string()]));
        assert!(parse("x = (1 + ").is_err());
        assert!(parse("if x\n y=1").is_err());
    }
}
