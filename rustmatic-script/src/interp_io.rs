//! File and system I/O: file handles (fopen/fclose/fgetl/fread/fwrite/fprintf to files/fscanf/...),
//! save/load, delimited text, file-system queries, the function search path (with lazy loading
//! of `name.m` files) and dates/times. Text algorithms live in `rustmatic::fileio`.

use super::cells::{CellArray, StructArray};
use super::*;
use rustmatic::fileio::{self as fio, ScanColumn, TextScanOptions, TextValue};
use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

/// Builtins handled (at least partly) by this module; used by `exist` and `which`-style queries.
pub(super) const IO_BUILTINS: &[&str] = &[
    "fopen", "fclose", "fgetl", "fgets", "fskipl", "feof", "frewind", "fseek", "ftell", "fflush", "fread", "fwrite", "fprintf",
    "fputs", "fdisp", "fscanf", "sscanf", "textscan", "textread", "strread", "fileread", "importdata", "freport", "SEEK_SET",
    "SEEK_CUR", "SEEK_END", "stdin", "save", "load", "dlmread", "dlmwrite", "csvread", "csvwrite", "exist", "isfile", "isfolder",
    "isdir", "is_absolute_filename", "make_absolute_filename", "dir", "ls", "pwd", "cd", "mkdir", "rmdir", "delete", "unlink",
    "copyfile", "movefile", "rename", "tempdir", "tempname", "fullfile", "fileparts", "filesep", "pathsep", "getenv", "setenv",
    "putenv", "unsetenv", "computer", "ispc", "isunix", "ismac", "nproc", "version", "OCTAVE_VERSION", "addpath", "rmpath",
    "path", "genpath", "glob", "run", "source", "getpid", "clock", "cputime", "date", "datenum", "datevec", "datestr", "weekday",
    "etime", "now", "calendar", "eomday", "is_leap_year", "addtodate",
];

/// Command-syntax words (`save data.txt x`, `cd ..`) that this module executes.
pub(super) const IO_COMMANDS: &[&str] = &[
    "save", "load", "cd", "mkdir", "rmdir", "delete", "addpath", "rmpath", "ls", "dir", "copyfile", "movefile", "unlink", "run",
    "source",
];

/// Version reported by `version` and `OCTAVE_VERSION` (scripts compare it against Octave releases).
const VERSION: &str = "9.2.0";

/// An open file handle.
pub(super) struct OpenFile {
    file: File,
    name: String,
    mode: String,
    eof: bool,
}

/// Interpreter state owned by this module: open files, the function search path and
/// environment variables set with `setenv`.
#[derive(Default)]
pub(super) struct IoState {
    files: BTreeMap<i32, OpenFile>,
    path: Vec<String>,
    env: HashMap<String, Option<String>>,
    /// Functions loaded lazily from `name.m` files (`exist` reports them as files, code 2).
    file_funcs: std::collections::HashSet<String>,
}

fn err<T>(msg: impl Into<String>) -> RResult<T> {
    Err(ScriptError::runtime(msg.into()))
}

fn str_at(args: &[Value], i: usize, fname: &str) -> RResult<String> {
    match args.get(i) {
        Some(Value::Str(s)) => Ok(s.clone()),
        Some(Value::Num(m)) if m.is_empty() => Ok(String::new()),
        Some(_) => err(format!("{fname}: argument {} must be a string", i + 1)),
        None => err(format!("Invalid call to {fname}")),
    }
}

fn num_at(args: &[Value], i: usize, fname: &str) -> RResult<f64> {
    match args.get(i) {
        Some(Value::Num(m)) if m.len() == 1 => Ok(m[[0, 0]]),
        Some(_) => err(format!("{fname}: argument {} must be a numeric scalar", i + 1)),
        None => err(format!("Invalid call to {fname}")),
    }
}

fn bool_val(b: bool) -> Value {
    Value::num(if b { 1.0 } else { 0.0 })
}

fn str_val(s: impl Into<String>) -> Value {
    Value::Str(s.into())
}

fn col_val(v: Vec<f64>) -> Value {
    Value::Num(Matrix::from_shape_vec((v.len(), 1), v).unwrap())
}

fn row_val(v: Vec<f64>) -> Value {
    Value::Num(Matrix::from_shape_vec((1, v.len()), v).unwrap())
}

/// One string, or a column cell array of strings (the stand-in for a char matrix).
fn strings_val(mut rows: Vec<String>) -> Value {
    if rows.len() == 1 { Value::Str(rows.remove(0)) } else { Value::Cell(CellArray::column(rows.into_iter().map(Value::Str).collect())) }
}

/// A string or each string of a cell array.
fn string_list(v: &Value, fname: &str) -> RResult<Vec<String>> {
    match v {
        Value::Str(s) => Ok(vec![s.clone()]),
        Value::Cell(c) => c.data.iter().map(|x| x.text()).collect(),
        _ => err(format!("{fname}: argument must be a string or cell array of strings")),
    }
}

/// Octave-style (strerror) text for an I/O error.
fn io_msg(e: &std::io::Error) -> String {
    use std::io::ErrorKind::*;
    match e.kind() {
        NotFound => "No such file or directory".into(),
        PermissionDenied => "Permission denied".into(),
        AlreadyExists => "File exists".into(),
        _ => {
            let s = e.to_string();
            s.split(" (os error").next().unwrap_or(&s).to_string()
        }
    }
}

fn filesep() -> char {
    std::path::MAIN_SEPARATOR
}

fn pathsep() -> &'static str {
    if cfg!(windows) { ";" } else { ":" }
}

fn is_sep(c: char) -> bool {
    c == '/' || (cfg!(windows) && c == '\\')
}

/// `*` / `?` wildcard match (case-insensitive on Windows).
fn wildcard(pat: &str, s: &str) -> bool {
    let norm = |t: &str| -> Vec<char> { if cfg!(windows) { t.to_lowercase().chars().collect() } else { t.chars().collect() } };
    let (p, s) = (norm(pat), norm(s));
    let (mut pi, mut si, mut star, mut mark) = (0, 0, None, 0);
    while si < s.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == s[si]) {
            pi += 1;
            si += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star = Some(pi);
            mark = si;
            pi += 1;
        } else if let Some(st) = star {
            pi = st + 1;
            mark += 1;
            si = mark;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

fn has_wildcard(s: &str) -> bool {
    s.contains(['*', '?'])
}

/// Expands a pattern whose last component may contain wildcards; sorted matches.
fn glob_paths(pattern: &str) -> Vec<PathBuf> {
    if !has_wildcard(pattern) {
        let p = PathBuf::from(pattern);
        return if p.exists() { vec![p] } else { vec![] };
    }
    let split = pattern.rfind(is_sep);
    let (dir, pat) = match split {
        Some(k) => (&pattern[..k.max(1)], &pattern[k + 1..]),
        None => ("", pattern),
    };
    let Ok(rd) = fs::read_dir(if dir.is_empty() { "." } else { dir }) else { return vec![] };
    let mut out: Vec<PathBuf> = rd
        .filter_map(|e| e.ok())
        .filter(|e| wildcard(pat, &e.file_name().to_string_lossy()))
        .map(|e| if dir.is_empty() { PathBuf::from(e.file_name()) } else { Path::new(dir).join(e.file_name()) })
        .collect();
    out.sort();
    out
}

/// Names laid out in columns (column-major) for an 80-character terminal, as `ls`/`dir` print.
fn list_columns(names: &[String]) -> String {
    if names.is_empty() {
        return String::new();
    }
    let w = names.iter().map(|n| n.chars().count()).max().unwrap_or(0) + 2;
    let ncols = (80 / w).max(1);
    let nrows = names.len().div_ceil(ncols);
    let mut s = String::new();
    for r in 0..nrows {
        let mut line = String::new();
        for c in 0..ncols {
            if let Some(n) = names.get(c * nrows + r) {
                line.push_str(&format!("{n:<w$}"));
            }
        }
        s.push_str(line.trim_end());
        s.push('\n');
    }
    s.push('\n');
    s
}

fn abs_path(p: &str) -> PathBuf {
    let path = Path::new(p);
    let joined = if path.is_absolute() { path.to_path_buf() } else { std::env::current_dir().unwrap_or_default().join(path) };
    let mut out = PathBuf::new();
    for c in joined.components() {
        match c {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                out.pop();
            }
            other => out.push(other),
        }
    }
    out
}

fn path_text(p: &Path) -> String {
    p.to_string_lossy().into_owned()
}

/// A variable name derived from a file name stem (`my-data.txt` -> `my_data`).
fn stem_varname(file: &str) -> String {
    let stem = Path::new(file).file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let mut v: String = stem.chars().map(|c| if c.is_alphanumeric() || c == '_' { c } else { '_' }).collect();
    if !v.chars().next().is_some_and(|c| c.is_alphabetic()) {
        v.insert(0, 'X');
    }
    v
}

fn to_text_value(v: &Value, name: &str) -> RResult<TextValue> {
    Ok(match v {
        Value::Num(m) => TextValue::Real(m.clone()),
        Value::Cx(c) => TextValue::Complex(c.clone()),
        Value::Str(s) => TextValue::Text(vec![s.clone()]),
        Value::Cell(c) => TextValue::Cell {
            rows: c.rows,
            cols: c.cols,
            data: c.data.iter().map(|x| to_text_value(x, name)).collect::<RResult<_>>()?,
        },
        Value::Struct(s) => TextValue::Struct {
            rows: s.rows,
            cols: s.cols,
            fields: s
                .fields
                .iter()
                .enumerate()
                .map(|(k, f)| Ok((f.clone(), s.elems.iter().map(|e| to_text_value(&e[k], name)).collect::<RResult<Vec<_>>>()?)))
                .collect::<RResult<_>>()?,
        },
        Value::Func(_) => return err(format!("save: error while writing '{name}': function handles are not supported")),
    })
}

fn from_text_value(t: TextValue) -> Value {
    match t {
        TextValue::Real(m) => Value::Num(m),
        TextValue::Complex(c) => Value::from_complex(c),
        TextValue::Text(rows) if rows.is_empty() => Value::Str(String::new()),
        TextValue::Text(rows) => strings_val(rows),
        TextValue::Cell { rows, cols, data } => Value::Cell(CellArray { rows, cols, data: data.into_iter().map(from_text_value).collect() }),
        TextValue::Struct { rows, cols, fields } => {
            let n = rows * cols;
            let names = fields.iter().map(|(f, _)| f.clone()).collect();
            let mut elems = vec![Vec::with_capacity(fields.len()); n];
            for (_, vals) in fields {
                for (k, v) in vals.into_iter().enumerate().take(n) {
                    elems[k].push(from_text_value(v));
                }
            }
            Value::Struct(StructArray { rows, cols, fields: names, elems })
        }
    }
}

/// `disp`-style text of a value.
fn disp_text(v: &Value) -> String {
    match v {
        Value::Str(s) => format!("{s}\n"),
        Value::Num(m) => format::disp_matrix(m),
        Value::Cx(c) => format::disp_cmatrix(c),
        Value::Func(h) => format!("{}\n", format_handle(h)),
        other => cells::disp_container(other).unwrap_or_default(),
    }
}

/// Size argument of fread/fscanf: `(max elements, rows, cols)`; `None` means unlimited.
fn size_arg(v: Option<&Value>, fname: &str) -> RResult<(Option<usize>, Option<usize>, Option<usize>)> {
    let Some(v) = v else { return Ok((None, None, None)) };
    let m = v.matrix();
    let fin = |x: f64| -> RResult<Option<usize>> {
        if x.is_infinite() && x > 0.0 {
            Ok(None)
        } else if x >= 0.0 && x.fract() == 0.0 {
            Ok(Some(x as usize))
        } else {
            err(format!("{fname}: invalid SIZE specification"))
        }
    };
    match m.len() {
        1 => {
            let n = fin(m[[0, 0]])?;
            Ok((n, None, None))
        }
        2 => {
            let vals: Vec<f64> = m.iter().copied().collect();
            let r = fin(vals[0])?.ok_or_else(|| ScriptError::runtime(format!("{fname}: invalid SIZE specification")))?;
            let c = fin(vals[1])?;
            Ok((c.map(|c| r * c), Some(r), c))
        }
        _ => err(format!("{fname}: invalid SIZE specification")),
    }
}

fn scan_shape(values: &[f64], rows: Option<usize>, cols: Option<usize>, sized: bool) -> Matrix {
    if values.is_empty() && !sized {
        return Matrix::zeros((0, 0));
    }
    fio::shape_read(values, rows, cols)
}

fn chars_text(values: &[f64]) -> String {
    values.iter().map(|&c| char::from_u32(c as u32).unwrap_or('?')).collect()
}

/// Parses textscan/strread/textread name-value options.
fn scan_options(opts: &[Value], fname: &str) -> RResult<TextScanOptions> {
    let mut o = TextScanOptions::default();
    let mut i = 0;
    while i < opts.len() {
        let key = opts[i].text()?.to_ascii_lowercase();
        let Some(val) = opts.get(i + 1) else { return err(format!("{fname}: missing value for option '{key}'")) };
        match key.as_str() {
            "delimiter" => {
                o.delimiter = match val {
                    Value::Cell(_) => string_list(val, fname)?.iter().map(|s| format::unescape(s)).collect(),
                    other => format::unescape(&other.text()?).chars().map(String::from).collect(),
                }
            }
            "headerlines" => o.header_lines = rustmatic::as_scalar(&val.matrix())? as usize,
            "multipledelimsasone" => o.multiple_delims_as_one = rustmatic::is_true(&val.matrix()),
            "commentstyle" => o.comment_style = Some(string_list(val, fname)?.into_iter().next().unwrap_or_default()),
            "emptyvalue" => o.empty_value = rustmatic::as_scalar(&val.matrix())?,
            "endofline" | "whitespace" | "collectoutput" | "returnonerror" | "treatasempty" | "bufsize" | "expchars" => {}
            _ => return err(format!("{fname}: unrecognized option '{key}'")),
        }
        i += 2;
    }
    Ok(o)
}

fn column_value(c: ScanColumn) -> Value {
    match c {
        ScanColumn::Num(v) => col_val(v),
        ScanColumn::Str(v) => Value::Cell(CellArray::column(v.into_iter().map(Value::Str).collect())),
    }
}

fn file_datenum(meta: &fs::Metadata) -> f64 {
    let secs = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0.0, |d| d.as_secs() as f64);
    fio::UNIX_EPOCH_DATENUM + secs / 86400.0
}

fn copy_recursive(src: &Path, dst: &Path) -> std::io::Result<()> {
    if src.is_dir() {
        fs::create_dir_all(dst)?;
        for e in fs::read_dir(src)? {
            let e = e?;
            copy_recursive(&e.path(), &dst.join(e.file_name()))?;
        }
        Ok(())
    } else {
        fs::copy(src, dst).map(|_| ())
    }
}

/// WASI has no process ids; std panics there.
fn process_id() -> u32 {
    #[cfg(target_os = "wasi")]
    return 1;
    #[cfg(not(target_os = "wasi"))]
    std::process::id()
}

/// `std::env::temp_dir` panics on WASI, so a conventional `/tmp` is used there.
fn temp_dir() -> PathBuf {
    #[cfg(target_os = "wasi")]
    return PathBuf::from("/tmp");
    #[cfg(not(target_os = "wasi"))]
    std::env::temp_dir()
}

fn random_suffix() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64);
    let mut x = nanos ^ ((process_id() as u64) << 32) ^ COUNTER.fetch_add(1, Ordering::Relaxed).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    const ALNUM: &[u8] = b"abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    (0..6)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ALNUM[(x % ALNUM.len() as u64) as usize] as char
        })
        .collect()
}

fn current_year() -> f64 {
    fio::clock()[0]
}

impl OpenFile {
    /// Reads one line including its newline (at most `limit` bytes); `None` at end of file.
    fn read_line(&mut self, limit: Option<usize>) -> std::io::Result<Option<Vec<u8>>> {
        let mut out = vec![];
        let mut buf = [0u8; 4096];
        loop {
            let want = limit.map_or(buf.len(), |l| (l - out.len()).min(buf.len()));
            if want == 0 {
                break;
            }
            let n = self.file.read(&mut buf[..want])?;
            if n == 0 {
                self.eof = true;
                break;
            }
            if let Some(k) = buf[..n].iter().position(|&b| b == b'\n') {
                out.extend_from_slice(&buf[..=k]);
                let back = (n - k - 1) as i64;
                if back > 0 {
                    self.file.seek(SeekFrom::Current(-back))?;
                }
                break;
            }
            out.extend_from_slice(&buf[..n]);
        }
        if out.is_empty() && self.eof {
            return Ok(None);
        }
        if !self.eof {
            let mut b = [0u8; 1];
            if self.file.read(&mut b)? == 0 {
                self.eof = true;
            } else {
                self.file.seek(SeekFrom::Current(-1))?;
            }
        }
        Ok(Some(out))
    }

    fn read_rest(&mut self) -> std::io::Result<Vec<u8>> {
        let mut v = vec![];
        self.file.read_to_end(&mut v)?;
        self.eof = true;
        Ok(v)
    }
}

impl Interpreter {
    /// Returns `Ok(None)` when `name` (or this argument form) is not handled here, so the
    /// remaining dispatch chain runs.
    pub(super) fn call_io(&mut self, name: &str, args: &[Value], nargout: usize) -> RResult<Option<Vec<Value>>> {
        if !IO_BUILTINS.contains(&name) {
            return Ok(None);
        }
        let r = match name {
            "fopen" | "fclose" | "fgetl" | "fgets" | "fskipl" | "feof" | "frewind" | "fseek" | "ftell" | "fflush" | "fread"
            | "fwrite" | "fprintf" | "fputs" | "fdisp" | "fscanf" | "freport" | "SEEK_SET" | "SEEK_CUR" | "SEEK_END" | "stdin" => {
                self.io_handles(name, args, nargout)?
            }
            "sscanf" | "textscan" | "textread" | "strread" | "fileread" | "importdata" => self.io_text(name, args, nargout)?,
            "save" => Some(self.io_save(args)?),
            "load" => Some(self.io_load(args, nargout)?),
            "dlmread" | "csvread" | "dlmwrite" | "csvwrite" => Some(self.io_delimited(name, args)?),
            "clock" | "cputime" | "date" | "datenum" | "datevec" | "datestr" | "weekday" | "etime" | "now" | "calendar" | "eomday"
            | "is_leap_year" | "addtodate" => self.io_time(name, args, nargout)?,
            "run" | "source" => {
                let file = str_at(args, 0, name)?;
                self.run_script_file(&file, name)?;
                Some(vec![])
            }
            _ => self.io_system(name, args, nargout)?,
        };
        Ok(r)
    }

    fn file_mut(&mut self, fid: i32, fname: &str) -> RResult<&mut OpenFile> {
        self.io.files.get_mut(&fid).ok_or_else(|| ScriptError::runtime(format!("{fname}: invalid stream number = {fid}")))
    }

    fn fid_at(args: &[Value], i: usize, fname: &str) -> RResult<i32> {
        let v = num_at(args, i, fname)?;
        if v.fract() != 0.0 {
            return err(format!("{fname}: invalid stream number = {v}"));
        }
        Ok(v as i32)
    }

    /// Resolves a file to read: as given, then along the search path.
    pub(super) fn find_file(&self, name: &str) -> Option<PathBuf> {
        let p = PathBuf::from(name);
        if p.exists() {
            return Some(p);
        }
        if p.is_absolute() {
            return None;
        }
        self.io.path.iter().map(|d| Path::new(d).join(name)).find(|q| q.exists())
    }

    fn read_text_file(&self, name: &str, fname: &str) -> RResult<String> {
        let p = self.find_file(name).filter(|p| p.is_file());
        let Some(p) = p else { return err(format!("{fname}: unable to open file '{name}'")) };
        let bytes = fs::read(&p).map_err(|e| ScriptError::runtime(format!("{fname}: unable to open file '{name}': {}", io_msg(&e))))?;
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    fn io_handles(&mut self, name: &str, args: &[Value], nargout: usize) -> RResult<Option<Vec<Value>>> {
        let one = |v: Value| Ok(Some(vec![v]));
        match name {
            "SEEK_SET" => one(Value::num(-1.0)),
            "SEEK_CUR" => one(Value::num(0.0)),
            "SEEK_END" => one(Value::num(1.0)),
            "stdin" => one(Value::num(0.0)),
            "fopen" => {
                let Some(first) = args.first() else { return err("Invalid call to fopen") };
                if let Value::Num(m) = first {
                    let fid = rustmatic::as_scalar(m)? as i32;
                    let (n, mode) = match fid {
                        0 => ("stdin".to_string(), "r".to_string()),
                        1 => ("stdout".to_string(), "w".to_string()),
                        2 => ("stderr".to_string(), "w".to_string()),
                        _ => match self.io.files.get(&fid) {
                            Some(f) => (f.name.clone(), f.mode.clone()),
                            None => return Ok(Some(vec![Value::num(-1.0), str_val(""), str_val("")])),
                        },
                    };
                    return Ok(Some(vec![str_val(n), str_val(mode), str_val("ieee-le")]));
                }
                let fname = first.text()?;
                if fname == "all" && args.len() == 1 {
                    return one(row_val(self.io.files.keys().map(|&k| k as f64).collect()));
                }
                let mode = if args.len() > 1 { str_at(args, 1, name)? } else { "r".into() };
                let base: String = mode.chars().filter(|c| !matches!(c, 'b' | 't')).collect();
                let mut oo = OpenOptions::new();
                match base.as_str() {
                    "r" => oo.read(true),
                    "w" => oo.write(true).create(true).truncate(true),
                    "a" => oo.append(true).create(true),
                    "r+" => oo.read(true).write(true),
                    "w+" => oo.read(true).write(true).create(true).truncate(true),
                    "a+" => oo.read(true).append(true).create(true),
                    _ => return err(format!("fopen: invalid mode specified: '{mode}'")),
                };
                let target = if base == "r" { self.find_file(&fname).unwrap_or_else(|| PathBuf::from(&fname)) } else { PathBuf::from(&fname) };
                match oo.open(&target) {
                    Ok(file) if !target.is_dir() => {
                        let fid = (3..).find(|k| !self.io.files.contains_key(k)).unwrap();
                        self.io.files.insert(fid, OpenFile { file, name: fname, mode: base, eof: false });
                        Ok(Some(vec![Value::num(fid as f64), str_val("")]))
                    }
                    Ok(_) => Ok(Some(vec![Value::num(-1.0), str_val("Is a directory")])),
                    Err(e) => Ok(Some(vec![Value::num(-1.0), str_val(io_msg(&e))])),
                }
            }
            "fclose" => {
                let all = matches!(args.first(), Some(Value::Str(s)) if s == "all");
                if all {
                    self.io.files.clear();
                    return one(Value::num(0.0));
                }
                let fid = Self::fid_at(args, 0, name)?;
                if (0..=2).contains(&fid) {
                    return one(Value::num(0.0));
                }
                if self.io.files.remove(&fid).is_none() {
                    return err(format!("fclose: invalid stream number = {fid}"));
                }
                one(Value::num(0.0))
            }
            "fflush" => {
                let fid = if args.is_empty() { 1 } else { Self::fid_at(args, 0, name)? };
                if fid >= 3 {
                    use std::io::Write as _;
                    let f = self.file_mut(fid, name)?;
                    f.file.flush().ok();
                } else {
                    self.out.flush().ok();
                }
                if nargout > 0 { one(Value::num(0.0)) } else { Ok(Some(vec![])) }
            }
            "fgetl" | "fgets" => {
                let fid = Self::fid_at(args, 0, name)?;
                let limit = match args.get(1) {
                    Some(v) => Some(rustmatic::as_scalar(&v.matrix())? as usize),
                    None => None,
                };
                let line = if fid == 0 {
                    let mut s = String::new();
                    let n = self.input.read_line(&mut s).map_err(|e| ScriptError::runtime(e.to_string()))?;
                    if n == 0 { None } else { Some(s.into_bytes()) }
                } else {
                    let f = self.file_mut(fid, name)?;
                    f.read_line(limit).map_err(|e| ScriptError::runtime(format!("{name}: {}", io_msg(&e))))?
                };
                let Some(bytes) = line else { return Ok(Some(vec![Value::num(-1.0), Value::num(0.0)])) };
                let mut s = String::from_utf8_lossy(&bytes).into_owned();
                if name == "fgetl" {
                    if s.ends_with('\n') {
                        s.pop();
                    }
                    if s.ends_with('\r') {
                        s.pop();
                    }
                }
                let n = s.chars().count();
                Ok(Some(vec![str_val(s), Value::num(n as f64)]))
            }
            "fskipl" => {
                let fid = Self::fid_at(args, 0, name)?;
                let n = match args.get(1) {
                    Some(v) => rustmatic::as_scalar(&v.matrix())?,
                    None => 1.0,
                };
                let f = self.file_mut(fid, name)?;
                let mut count = 0.0;
                while count < n {
                    match f.read_line(None).map_err(|e| ScriptError::runtime(io_msg(&e)))? {
                        Some(l) if l.ends_with(b"\n") => count += 1.0,
                        _ => break,
                    }
                }
                one(Value::num(count))
            }
            "feof" => {
                let fid = Self::fid_at(args, 0, name)?;
                if fid < 3 {
                    return one(bool_val(false));
                }
                let f = self.file_mut(fid, name)?;
                one(bool_val(f.eof))
            }
            "frewind" | "fseek" | "ftell" => {
                let fid = Self::fid_at(args, 0, name)?;
                let target = match name {
                    "frewind" => Some(SeekFrom::Start(0)),
                    "fseek" => {
                        let off = match args.get(1) {
                            Some(v) => rustmatic::as_scalar(&v.matrix())? as i64,
                            None => return err("Invalid call to fseek"),
                        };
                        let origin = match args.get(2) {
                            None => -1,
                            Some(Value::Str(s)) => match s.as_str() {
                                "bof" => -1,
                                "cof" => 0,
                                "eof" => 1,
                                _ => return err(format!("fseek: invalid value for origin: '{s}'")),
                            },
                            Some(v) => rustmatic::as_scalar(&v.matrix())? as i32,
                        };
                        Some(match origin {
                            -1 => SeekFrom::Start(off.max(-1) as u64),
                            0 => SeekFrom::Current(off),
                            1 => SeekFrom::End(off),
                            _ => return err("fseek: invalid value for origin"),
                        })
                        .filter(|_| !(origin == -1 && off < 0))
                    }
                    _ => None,
                };
                let f = self.file_mut(fid, name)?;
                match name {
                    "ftell" => {
                        let p = f.file.stream_position().map_err(|e| ScriptError::runtime(io_msg(&e)))?;
                        one(Value::num(p as f64))
                    }
                    _ => {
                        let ok = match target {
                            Some(t) => {
                                let before = f.file.stream_position().unwrap_or(0);
                                match f.file.seek(t) {
                                    Ok(_) => true,
                                    Err(_) => {
                                        f.file.seek(SeekFrom::Start(before)).ok();
                                        false
                                    }
                                }
                            }
                            None => false,
                        };
                        if ok {
                            f.eof = false;
                        }
                        if name == "frewind" && nargout == 0 {
                            return Ok(Some(vec![]));
                        }
                        one(Value::num(if ok { 0.0 } else { -1.0 }))
                    }
                }
            }
            "fread" => {
                let fid = Self::fid_at(args, 0, name)?;
                let mut rest = &args[1..];
                let mut size = None;
                if let Some(v @ Value::Num(_)) = rest.first() {
                    size = Some(v.clone());
                    rest = &rest[1..];
                }
                let spec = match rest.first() {
                    Some(v) => fio::parse_precision(&v.text()?)?,
                    None => fio::parse_precision("uint8")?,
                };
                let skip = match rest.get(1) {
                    Some(v) => rustmatic::as_scalar(&v.matrix())? as usize,
                    None => 0,
                };
                let (max, rows, cols) = size_arg(size.as_ref(), name)?;
                let esize = spec.input.size();
                let f = self.file_mut(fid, name)?;
                let mut values = vec![];
                let mut buf = vec![0u8; esize];
                loop {
                    if max.is_some_and(|m| values.len() >= m) {
                        break;
                    }
                    let mut got = 0;
                    while got < esize {
                        let n = f.file.read(&mut buf[got..]).map_err(|e| ScriptError::runtime(io_msg(&e)))?;
                        if n == 0 {
                            break;
                        }
                        got += n;
                    }
                    if got < esize {
                        f.eof = true;
                        break;
                    }
                    values.extend(fio::decode_binary(&buf, spec.input));
                    if skip > 0 && values.len() % spec.block.max(1) == 0 {
                        f.file.seek(SeekFrom::Current(skip as i64)).ok();
                    }
                }
                let count = values.len() as f64;
                let m = fio::shape_read(&values, rows, cols);
                let v = if spec.output == fio::Precision::Char && (m.ncols() == 1 || m.nrows() == 1) {
                    str_val(chars_text(&values))
                } else {
                    Value::Num(m)
                };
                Ok(Some(vec![v, Value::num(count)]))
            }
            "fwrite" => {
                let fid = Self::fid_at(args, 0, name)?;
                let data = args.get(1).ok_or_else(|| ScriptError::runtime("Invalid call to fwrite"))?;
                let prec = match args.get(2) {
                    Some(v) => fio::parse_precision(&v.text()?)?.input,
                    None => fio::Precision::U8,
                };
                let vals: Vec<f64> = data.matrix().t().iter().copied().collect();
                let bytes = fio::encode_binary(&vals, prec);
                self.write_fid(fid, &bytes, name)?;
                one(Value::num(vals.len() as f64))
            }
            "fprintf" | "fputs" | "fdisp" => {
                let is_fid = args.len() >= 2 && matches!(&args[0], Value::Num(m) if m.len() == 1 && m[[0, 0]] >= 3.0 && m[[0, 0]].fract() == 0.0);
                if !is_fid {
                    return Ok(None);
                }
                let fid = Self::fid_at(args, 0, name)?;
                let rest = &args[1..];
                let text = match name {
                    "fdisp" => disp_text(&rest[0]),
                    "fputs" => rest[0].text()?,
                    _ => match &rest[0] {
                        Value::Str(f) => format::sprintf(f, &fmt_args(&rest[1..])),
                        Value::Num(m) => format::sprintf("%g\n", &format::matrix_args(m)),
                        Value::Cx(c) => format::sprintf("%g\n", &format::cmatrix_args(c)),
                        _ => return err(format!("{name}: format TEMPLATE must be a string")),
                    },
                };
                self.write_fid(fid, text.as_bytes(), name)?;
                if name == "fprintf" && nargout > 0 {
                    return one(Value::num(text.len() as f64));
                }
                if name == "fputs" && nargout > 0 {
                    return one(Value::num(0.0));
                }
                Ok(Some(vec![]))
            }
            "fscanf" => {
                let fid = Self::fid_at(args, 0, name)?;
                let fmt = str_at(args, 1, name)?;
                let (max, rows, cols) = size_arg(args.get(2), name)?;
                let f = self.file_mut(fid, name)?;
                let start = f.file.stream_position().unwrap_or(0);
                let bytes = f.read_rest().map_err(|e| ScriptError::runtime(io_msg(&e)))?;
                let text = String::from_utf8_lossy(&bytes).into_owned();
                let r = fio::scanf(&text, &fmt, max);
                if r.consumed < text.len() {
                    f.file.seek(SeekFrom::Start(start + r.consumed as u64)).ok();
                    f.eof = false;
                }
                Ok(Some(self.scan_result(r, rows, cols, args.len() > 2, name)))
            }
            "freport" => {
                let mut s = String::from("\n  number  mode  arch       name\n  ------  ----  ----       ----\n");
                s.push_str("     0     r    ieee-le    stdin\n     1     w    ieee-le    stdout\n     2     w    ieee-le    stderr\n");
                for (fid, f) in &self.io.files {
                    s.push_str(&format!("  {fid:>4}     {:<4} ieee-le    {}\n", f.mode, f.name));
                }
                s.push('\n');
                self.write(&s)?;
                Ok(Some(vec![]))
            }
            _ => Ok(None),
        }
    }

    fn write_fid(&mut self, fid: i32, bytes: &[u8], fname: &str) -> RResult<()> {
        use std::io::Write as _;
        match fid {
            1 => self.write(&String::from_utf8_lossy(bytes)),
            2 => {
                eprint!("{}", String::from_utf8_lossy(bytes));
                Ok(())
            }
            _ => {
                let f = self.file_mut(fid, fname)?;
                f.file.write_all(bytes).map_err(|e| ScriptError::runtime(format!("{fname}: {}", io_msg(&e))))
            }
        }
    }

    fn scan_result(&self, r: fio::ScanOutput, rows: Option<usize>, cols: Option<usize>, sized: bool, fname: &str) -> Vec<Value> {
        let errmsg = if r.mismatch { format!("{fname}: format failed to match") } else { String::new() };
        let v = if r.chars_only && !sized { str_val(chars_text(&r.values)) } else { Value::Num(scan_shape(&r.values, rows, cols, sized)) };
        vec![v, Value::num(r.count as f64), str_val(errmsg)]
    }

    fn io_text(&mut self, name: &str, args: &[Value], nargout: usize) -> RResult<Option<Vec<Value>>> {
        match name {
            "sscanf" => {
                let text = args.first().ok_or_else(|| ScriptError::runtime("Invalid call to sscanf"))?.text()?;
                let fmt = str_at(args, 1, name)?;
                let (max, rows, cols) = size_arg(args.get(2), name)?;
                let r = fio::scanf(&text, &fmt, max);
                let mut out = self.scan_result(r.clone(), rows, cols, args.len() > 2, name);
                out.push(Value::num((text[..r.consumed].chars().count() + 1) as f64));
                Ok(Some(out))
            }
            "textscan" => {
                let Some(src) = args.first() else { return err("Invalid call to textscan") };
                let mut rest = &args[1..];
                let fmt = match rest.first() {
                    Some(Value::Str(s)) if !matches!(s.to_ascii_lowercase().as_str(), "delimiter" | "headerlines" | "commentstyle" | "multipledelimsasone" | "emptyvalue") => {
                        rest = &rest[1..];
                        s.clone()
                    }
                    _ => "%f".to_string(),
                };
                let mut repeat = None;
                if let Some(Value::Num(m)) = rest.first() {
                    let n = rustmatic::as_scalar(m)?;
                    if n.is_finite() && n >= 0.0 {
                        repeat = Some(n as usize);
                    }
                    rest = &rest[1..];
                }
                let mut opts = scan_options(rest, name)?;
                opts.repeat = repeat;
                let (cols, pos) = match src {
                    Value::Str(s) => {
                        let (c, used) = fio::textscan(s, &fmt, &opts)?;
                        (c, used as f64)
                    }
                    _ => {
                        let fid = Self::fid_at(args, 0, name)?;
                        let f = self.file_mut(fid, name)?;
                        let start = f.file.stream_position().unwrap_or(0);
                        let bytes = f.read_rest().map_err(|e| ScriptError::runtime(io_msg(&e)))?;
                        let text = String::from_utf8_lossy(&bytes).into_owned();
                        let (c, used) = fio::textscan(&text, &fmt, &opts)?;
                        if used < text.len() {
                            f.file.seek(SeekFrom::Start(start + used as u64)).ok();
                            f.eof = false;
                        }
                        (c, (start + used as u64) as f64)
                    }
                };
                let cell = Value::Cell(CellArray::row(cols.into_iter().map(column_value).collect()));
                Ok(Some(vec![cell, Value::num(pos)]))
            }
            "textread" | "strread" => {
                let src = str_at(args, 0, name)?;
                let text = if name == "textread" { self.read_text_file(&src, name)? } else { src };
                let mut rest = &args[1..];
                let fmt = match rest.first() {
                    Some(Value::Str(s)) => {
                        rest = &rest[1..];
                        s.clone()
                    }
                    _ => "%f".to_string(),
                };
                let mut repeat = None;
                if let Some(Value::Num(m)) = rest.first() {
                    let n = rustmatic::as_scalar(m)?;
                    if n.is_finite() && n >= 0.0 {
                        repeat = Some(n as usize);
                    }
                    rest = &rest[1..];
                }
                let mut opts = scan_options(rest, name)?;
                opts.repeat = repeat;
                let (cols, _) = fio::textscan(&text, &fmt, &opts)?;
                Ok(Some(cols.into_iter().map(column_value).collect()))
            }
            "fileread" => {
                let f = str_at(args, 0, name)?;
                let p = self.find_file(&f).filter(|p| p.is_file());
                let Some(p) = p else { return err(format!("fileread: cannot open file {f}")) };
                let bytes = fs::read(&p).map_err(|e| ScriptError::runtime(format!("fileread: cannot open file {f}: {}", io_msg(&e))))?;
                Ok(Some(vec![str_val(String::from_utf8_lossy(&bytes).into_owned())]))
            }
            "importdata" => {
                let f = str_at(args, 0, name)?;
                if Path::new(&f).extension().is_some_and(|ext| ext.eq_ignore_ascii_case("mat")) {
                    let mut loaded = self.io_load(&[Value::Str(f)], 1)?;
                    let mut output = loaded.remove(0);
                    if let Value::Struct(s) = &mut output {
                        let keep: Vec<usize> = s.elems[0].iter().enumerate().filter_map(|(i, v)| {
                            let empty = match v {
                                Value::Num(m) => m.is_empty(),
                                Value::Cx(c) => c.re.is_empty(),
                                Value::Str(s) => s.is_empty(),
                                Value::Cell(c) => c.data.is_empty(),
                                Value::Struct(s) => s.elems.is_empty(),
                                Value::Func(_) => false,
                            };
                            (!empty).then_some(i)
                        }).collect();
                        s.fields = keep.iter().map(|&i| s.fields[i].clone()).collect();
                        s.elems[0] = keep.iter().map(|&i| s.elems[0][i].clone()).collect();
                        if s.fields.len() == 1 {
                            output = s.elems[0].remove(0);
                        }
                    }
                    return Ok(Some(vec![output, Value::num(f64::NAN), Value::num(0.0)]));
                }
                let text = self.read_text_file(&f, name)?;
                let sep = match args.get(1) {
                    Some(v) => format::unescape(&v.text()?).chars().next(),
                    None => fio::detect_separator(&text),
                };
                let lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
                let header = match args.get(2) {
                    Some(v) => rustmatic::as_scalar(&v.matrix())? as usize,
                    None => lines
                        .iter()
                        .take_while(|l| fio::split_fields(l, sep).iter().any(|x| !x.trim().is_empty() && fio::parse_number(x).is_none()))
                        .count(),
                };
                let body = lines[header.min(lines.len())..].join("\n");
                let data = fio::dlmread_text(&body, sep, 0, 0, None, None, f64::NAN);
                let delim = str_val(sep.map_or(" ".to_string(), String::from));
                let nh = Value::num(header as f64);
                if header == 0 {
                    return Ok(Some(vec![Value::Num(data), delim, nh]));
                }
                let textdata: Vec<String> = lines[..header.min(lines.len())].iter().map(|s| s.to_string()).collect();
                let mut fields = vec![
                    ("data".to_string(), Value::Num(data.clone())),
                    ("textdata".to_string(), Value::Cell(CellArray::column(textdata.iter().cloned().map(Value::Str).collect()))),
                ];
                if let Some(last) = textdata.last() {
                    let heads: Vec<String> = fio::split_fields(last, sep).iter().map(|s| s.trim().to_string()).collect();
                    if heads.len() == data.ncols() {
                        fields.push(("colheaders".to_string(), Value::Cell(CellArray::row(heads.into_iter().map(Value::Str).collect()))));
                    }
                }
                let _ = nargout;
                Ok(Some(vec![Value::Struct(StructArray::from_fields(fields)), delim, nh]))
            }
            _ => Ok(None),
        }
    }

    fn io_save(&mut self, args: &[Value]) -> RResult<Vec<Value>> {
        let words = args.iter().map(|a| a.text()).collect::<RResult<Vec<_>>>()?;
        let (mut ascii, mut double, mut tabs, mut append, mut struct_mode) = (false, false, false, false, false);
        let mut mat_format = None;
        let mut names = vec![];
        let mut file = None;
        for w in &words {
            match w.as_str() {
                "-ascii" => ascii = true,
                "-double" => double = true,
                "-tabs" => tabs = true,
                "-append" => append = true,
                "-struct" => struct_mode = true,
                "-mat" | "-mat7-binary" | "-v7" | "-7" => mat_format = Some(matio_rs::pure::Compression::Zlib),
                "-mat-binary" | "-mat6-binary" | "-v6" | "-6" => mat_format = Some(matio_rs::pure::Compression::None),
                "-v7.3" | "-7.3" | "-hdf5" | "-v4" | "-4" | "-mat4-binary" | "-binary" => {
                    return err(format!("save: unsupported format option '{w}'"));
                }
                o if o.starts_with('-') => {}
                other if file.is_none() => file = Some(other.to_string()),
                other => names.push(other.to_string()),
            }
        }
        let Some(file) = file else { return err("save: no filename specified") };
        if ascii && mat_format.is_some() {
            return err("save: conflicting format options");
        }
        let mut vars = self.frames.last().unwrap().vars.clone();
        vars.retain(|k, _| !super::runtime::is_temp(k));
        let mut selected: Vec<(String, Value)> = vec![];
        if struct_mode {
            let Some(sname) = names.first() else { return err("save: missing struct name") };
            let Some(Value::Struct(s)) = vars.get(sname) else { return err(format!("save: '{sname}' is not a scalar structure")) };
            if s.rows * s.cols != 1 {
                return err(format!("save: '{sname}' is not a scalar structure"));
            }
            for (k, f) in s.fields.iter().enumerate() {
                if names.len() == 1 || names[1..].iter().any(|p| wildcard(p, f)) {
                    selected.push((f.clone(), s.elems[0][k].clone()));
                }
            }
        } else if names.is_empty() {
            let mut all: Vec<_> = vars.into_iter().filter(|(k, _)| k != "ans" || true).collect();
            all.sort_by(|a, b| a.0.cmp(&b.0));
            selected = all;
        } else {
            for p in &names {
                let mut hits: Vec<_> = vars.iter().filter(|(k, _)| wildcard(p, k)).map(|(k, v)| (k.clone(), v.clone())).collect();
                if hits.is_empty() && !has_wildcard(p) {
                    return err(format!("save: no such variable '{p}'"));
                }
                hits.sort_by(|a, b| a.0.cmp(&b.0));
                for h in hits {
                    if !selected.iter().any(|(k, _)| *k == h.0) {
                        selected.push(h);
                    }
                }
            }
        }
        let existing = if append && Path::new(&file).exists() {
            Some(fs::read(&file).map_err(|e| ScriptError::runtime(format!("save: unable to read '{file}': {}", io_msg(&e))))?)
        } else {
            None
        };
        let existing_mat = existing.as_ref().is_some_and(|b| b.starts_with(b"MATLAB"));
        if existing.as_ref().is_some_and(|b| b.starts_with(b"MATLAB 7.3 MAT-file") || b.starts_with(b"Octave-1-") || b.starts_with(&[0x89, b'H', b'D', b'F'])) {
            return err("save: cannot append to an unsupported binary format");
        }
        if append && existing.is_some() && (existing_mat && ascii || !existing_mat && mat_format.is_some()) {
            return err("save: cannot append to a file in a different format");
        }
        if existing_mat && mat_format.is_none() {
            mat_format = Some(matio_rs::pure::Compression::Zlib);
        }
        if let Some(compression) = mat_format {
            let mut mat = match existing {
                Some(ref bytes) => matio_rs::pure::MatFile::from_bytes(bytes)
                    .map_err(|e| ScriptError::runtime(format!("save: unable to read MAT file '{file}': {e}")))?,
                None => matio_rs::pure::MatFile::new(),
            }.compression(compression);
            for (name, value) in &selected {
                mat.insert(name, super::mat::to_mat(value, name)?)
                    .map_err(|e| ScriptError::runtime(format!("save: MAT variable '{name}': {e}")))?;
            }
            let bytes = mat.to_bytes().map_err(|e| ScriptError::runtime(format!("save: unable to encode MAT file '{file}': {e}")))?;
            fs::write(&file, bytes)
                .map_err(|e| ScriptError::runtime(format!("save: unable to open output file '{file}': {}", io_msg(&e))))?;
            return Ok(vec![]);
        }
        let mut text = String::new();
        if ascii {
            for (n, v) in &selected {
                match v {
                    Value::Num(m) => text.push_str(&fio::ascii_text(m, double, tabs)),
                    Value::Str(_) => text.push_str(&fio::ascii_text(&v.matrix(), double, tabs)),
                    _ => return err(format!("save: unable to save '{n}' in ASCII format")),
                }
            }
        } else {
            let exists = Path::new(&file).exists();
            if !(append && exists) {
                let v = fio::datevec(fio::now());
                text.push_str(&format!("# Created by Rustmatic (Octave {VERSION} compatible), {} UTC\n", fio::datestr(v, "ddd mmm dd HH:MM:SS yyyy")));
            }
            for (n, v) in &selected {
                text.push_str(&fio::encode_var(n, &to_text_value(v, n)?));
            }
        }
        let mut oo = OpenOptions::new();
        if append { oo.append(true).create(true) } else { oo.write(true).create(true).truncate(true) };
        use std::io::Write as _;
        oo.open(&file)
            .and_then(|mut f| f.write_all(text.as_bytes()))
            .map_err(|e| ScriptError::runtime(format!("save: unable to open output file '{file}': {}", io_msg(&e))))?;
        Ok(vec![])
    }

    fn io_load(&mut self, args: &[Value], nargout: usize) -> RResult<Vec<Value>> {
        let words = args.iter().map(|a| a.text()).collect::<RResult<Vec<_>>>()?;
        let mut force_ascii = false;
        let mut file = None;
        let mut names = vec![];
        for w in &words {
            match w.as_str() {
                "-ascii" => force_ascii = true,
                o if o.starts_with('-') => {}
                other if file.is_none() => file = Some(other.to_string()),
                other => names.push(other.to_string()),
            }
        }
        let Some(file) = file else { return err("Invalid call to load") };
        let path = self
            .find_file(&file)
            .filter(|p| p.is_file())
            .or_else(|| if Path::new(&file).extension().is_none() { self.find_file(&format!("{file}.mat")).filter(|p| p.is_file()) } else { None });
        let Some(path) = path else { return err(format!("load: unable to find file {file}")) };
        let bytes = fs::read(&path).map_err(|e| ScriptError::runtime(format!("load: unable to open input file '{file}': {}", io_msg(&e))))?;
        if !force_ascii && bytes.starts_with(b"MATLAB") && !bytes.starts_with(b"MATLAB 7.3 MAT-file") {
            let mat = matio_rs::pure::MatFile::from_bytes(&bytes)
                .map_err(|e| ScriptError::runtime(format!("load: unable to read MAT file '{file}': {e}")))?;
            let vars = mat.iter()
                .filter(|(n, _)| names.is_empty() || names.iter().any(|p| wildcard(p, n)))
                .map(|(n, v)| Ok((n.to_string(), super::mat::from_mat(v, n)?)))
                .collect::<RResult<Vec<_>>>()?;
            if nargout > 0 {
                return Ok(vec![Value::Struct(StructArray::from_fields(vars))]);
            }
            for (n, v) in vars {
                self.vars().insert(n, v);
            }
            return Ok(vec![]);
        }
        if bytes.starts_with(b"MATLAB 7.3 MAT-file") || bytes.starts_with(b"Octave-1-") || bytes.starts_with(&[0x89, b'H', b'D', b'F']) {
            return err(format!("load: unsupported binary format in '{file}'"));
        }
        let text = String::from_utf8_lossy(&bytes).into_owned();
        if force_ascii || !fio::is_octave_text(&text) {
            let m = fio::parse_ascii(&text).map_err(|_| ScriptError::runtime(format!("load: unable to determine file format of '{file}'")))?;
            if nargout > 0 {
                return Ok(vec![Value::Num(m)]);
            }
            self.vars().insert(stem_varname(&file), Value::Num(m));
            return Ok(vec![]);
        }
        let vars: Vec<(String, Value)> = fio::decode_text(&text)?
            .into_iter()
            .filter(|(n, _)| names.is_empty() || names.iter().any(|p| wildcard(p, n)))
            .map(|(n, v)| (n, from_text_value(v)))
            .collect();
        if nargout > 0 {
            return Ok(vec![Value::Struct(StructArray::from_fields(vars))]);
        }
        for (n, v) in vars {
            self.vars().insert(n, v);
        }
        Ok(vec![])
    }

    fn io_delimited(&mut self, name: &str, args: &[Value]) -> RResult<Vec<Value>> {
        let file = str_at(args, 0, name)?;
        if name == "dlmwrite" || name == "csvwrite" {
            let m = args.get(1).ok_or_else(|| ScriptError::runtime(format!("Invalid call to {name}")))?.matrix();
            let (mut delim, mut fmt, mut nl, mut append, mut r, mut c) = (",".to_string(), "%.16g".to_string(), "\n".to_string(), false, 0, 0);
            let mut positional = vec![];
            let mut i = 2;
            while i < args.len() {
                if let Value::Str(s) = &args[i] {
                    let key = s.to_ascii_lowercase();
                    if key == "-append" {
                        append = true;
                        i += 1;
                        continue;
                    }
                    if matches!(key.as_str(), "delimiter" | "newline" | "precision" | "roffset" | "coffset" | "append") && i + 1 < args.len() {
                        let v = &args[i + 1];
                        match key.as_str() {
                            "delimiter" => delim = format::unescape(&v.text()?),
                            "newline" => {
                                nl = match v.text()?.as_str() {
                                    "pc" => "\r\n".into(),
                                    "unix" => "\n".into(),
                                    "mac" => "\r".into(),
                                    other => format::unescape(other),
                                }
                            }
                            "precision" => {
                                fmt = match v {
                                    Value::Str(p) if p.starts_with('%') => p.clone(),
                                    Value::Str(p) => format!("%{p}"),
                                    other => format!("%.{}g", rustmatic::as_scalar(&other.matrix())? as usize),
                                }
                            }
                            "roffset" => r = rustmatic::as_scalar(&v.matrix())? as usize,
                            "coffset" => c = rustmatic::as_scalar(&v.matrix())? as usize,
                            _ => append = v.text()? == "on",
                        }
                        i += 2;
                        continue;
                    }
                }
                positional.push(&args[i]);
                i += 1;
            }
            let mut pos = positional.into_iter();
            if name == "dlmwrite" {
                if let Some(v) = pos.next() {
                    match v {
                        Value::Str(s) => delim = format::unescape(s),
                        other => r = rustmatic::as_scalar(&other.matrix())? as usize,
                    }
                }
            }
            if let Some(v) = pos.next() {
                r = rustmatic::as_scalar(&v.matrix())? as usize;
            }
            if let Some(v) = pos.next() {
                c = rustmatic::as_scalar(&v.matrix())? as usize;
            }
            let mut text = String::new();
            for _ in 0..r {
                text.push_str(&delim.repeat((m.ncols() + c).saturating_sub(1)));
                text.push_str(&nl);
            }
            let body = fio::dlmwrite_text(&m, &delim, &fmt, &nl);
            let prefix = delim.repeat(c);
            for line in body.split_inclusive(nl.as_str()) {
                text.push_str(&prefix);
                text.push_str(line);
            }
            let mut oo = OpenOptions::new();
            if append { oo.append(true).create(true) } else { oo.write(true).create(true).truncate(true) };
            use std::io::Write as _;
            oo.open(&file)
                .and_then(|mut f| f.write_all(text.as_bytes()))
                .map_err(|e| ScriptError::runtime(format!("{name}: unable to open file '{file}': {}", io_msg(&e))))?;
            return Ok(vec![]);
        }
        let text = self.read_text_file(&file, name)?;
        let mut empty = 0.0;
        let mut pos: Vec<&Value> = vec![];
        let mut i = 1;
        while i < args.len() {
            if matches!(&args[i], Value::Str(s) if s.eq_ignore_ascii_case("emptyvalue")) {
                empty = num_at(args, i + 1, name)?;
                i += 2;
                continue;
            }
            pos.push(&args[i]);
            i += 1;
        }
        let mut sep = if name == "csvread" { Some(',') } else { None };
        let mut p = pos.as_slice();
        if name == "dlmread" {
            if let Some(Value::Str(s)) = p.first() {
                if !(s.len() > 2 && fio::parse_range(s).is_some()) {
                    sep = format::unescape(s).chars().next();
                    p = &p[1..];
                }
            }
        }
        let (r0, c0, r1, c1) = match p {
            [] => (0, 0, None, None),
            [Value::Str(s)] => {
                let (a, b, c, d) = fio::parse_range(s).ok_or_else(|| ScriptError::runtime(format!("{name}: error parsing RANGE")))?;
                (a, b, Some(c), Some(d))
            }
            [Value::Num(m)] if m.len() == 4 => {
                let v: Vec<usize> = m.t().iter().map(|&x| x as usize).collect();
                (v[0], v[2], Some(v[1]), Some(v[3]))
            }
            [a, b] => (rustmatic::as_scalar(&a.matrix())? as usize, rustmatic::as_scalar(&b.matrix())? as usize, None, None),
            _ => return err(format!("Invalid call to {name}")),
        };
        Ok(vec![Value::Num(fio::dlmread_text(&text, sep, r0, c0, r1, c1, empty))])
    }

    fn date_vectors(&self, v: &Value, fmt: Option<&str>, fname: &str) -> RResult<Vec<[f64; 6]>> {
        let parse = |s: &str| {
            fio::parse_date(s, fmt, current_year())
                .ok_or_else(|| ScriptError::runtime(format!("{fname}: none of the standard formats match the DATE string")))
        };
        match v {
            Value::Str(s) => Ok(vec![parse(s)?]),
            Value::Cell(_) => string_list(v, fname)?.iter().map(|s| parse(s)).collect(),
            Value::Num(m) if fio::is_datevec(m) => Ok(m
                .rows()
                .into_iter()
                .map(|r| {
                    let mut out = [0.0; 6];
                    for (k, x) in r.iter().enumerate() {
                        out[k] = *x;
                    }
                    out
                })
                .collect()),
            Value::Num(m) => Ok(m.t().iter().map(|&d| fio::datevec(d)).collect()),
            _ => err(format!("{fname}: DATE must be a string, cell array of strings or numeric")),
        }
    }

    fn io_time(&mut self, name: &str, args: &[Value], nargout: usize) -> RResult<Option<Vec<Value>>> {
        let one = |v: Value| Ok(Some(vec![v]));
        let texty = args.first().is_some_and(|a| matches!(a, Value::Str(_) | Value::Cell(_)));
        match name {
            "now" => one(Value::num(fio::now())),
            "date" => one(str_val(fio::datestr(fio::datevec(fio::now()), "dd-mmm-yyyy"))),
            "cputime" => {
                static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
                let t = START.get_or_init(Instant::now).elapsed().as_secs_f64();
                Ok(Some(vec![Value::num(t), Value::num(t), Value::num(0.0)]))
            }
            "datenum" | "datevec" if texty => {
                let fmt = match args.get(1) {
                    Some(Value::Str(f)) => Some(f.clone()),
                    _ => None,
                };
                let vs = self.date_vectors(&args[0], fmt.as_deref(), "datevec")?;
                if name == "datenum" {
                    let d: Vec<f64> = vs.iter().map(|v| fio::datenum_vec(v)).collect();
                    let secs: Vec<f64> = d.iter().map(|x| x * 86400.0).collect();
                    return Ok(Some(vec![col_val(d), col_val(secs)]));
                }
                if nargout <= 1 {
                    return one(Value::Num(Matrix::from_shape_fn((vs.len(), 6), |(i, j)| vs[i][j])));
                }
                Ok(Some((0..6).map(|k| col_val(vs.iter().map(|v| v[k]).collect())).collect()))
            }
            "datestr" => {
                let Some(d) = args.first() else { return err("Invalid call to datestr") };
                let vs = self.date_vectors(d, None, name)?;
                let fmt = match args.get(1) {
                    None => fio::std_format(fio::default_format(&vs)).unwrap().to_string(),
                    Some(Value::Num(m)) if m.is_empty() => fio::std_format(fio::default_format(&vs)).unwrap().to_string(),
                    Some(Value::Str(s)) => s.clone(),
                    Some(v) => {
                        let code = rustmatic::as_scalar(&v.matrix())?;
                        fio::std_format(code as usize)
                            .filter(|_| code >= 0.0 && code.fract() == 0.0)
                            .ok_or_else(|| ScriptError::runtime(format!("datestr: invalid standard format code {code}")))?
                            .to_string()
                    }
                };
                one(strings_val(vs.iter().map(|v| fio::datestr(*v, &fmt)).collect()))
            }
            "weekday" if texty || nargout >= 2 => {
                let ds: Vec<f64> = if texty {
                    self.date_vectors(&args[0], None, name)?.iter().map(|v| fio::datenum_vec(v)).collect()
                } else {
                    args.first().ok_or_else(|| ScriptError::runtime("Invalid call to weekday"))?.matrix().t().iter().copied().collect()
                };
                let long = matches!(args.get(1), Some(Value::Str(s)) if s == "long");
                let n: Vec<f64> = ds.iter().map(|&d| fio::weekday(d) as f64).collect();
                let names: Vec<String> = ds.iter().map(|&d| fio::weekday_name(fio::weekday(d), long).to_string()).collect();
                let nv = if texty || ds.len() != 1 { col_val(n) } else { Value::num(n[0]) };
                Ok(Some(vec![nv, strings_val(names)]))
            }
            "calendar" if nargout == 0 => {
                let (y, m, mark) = match args {
                    [] => {
                        let c = fio::clock();
                        (c[0], c[1], Some(c[2]))
                    }
                    [d] => {
                        let v = fio::datevec(rustmatic::as_scalar(&d.matrix())?);
                        (v[0], v[1], Some(v[2]))
                    }
                    [y, m] => (rustmatic::as_scalar(&y.matrix())?, rustmatic::as_scalar(&m.matrix())?, None),
                    _ => return err("Invalid call to calendar"),
                };
                let text = fio::calendar_text(y, m, mark)?;
                self.write(&text)?;
                Ok(Some(vec![]))
            }
            "addtodate" => {
                let (d, q) = match (args.first(), args.get(1)) {
                    (Some(d), Some(q)) => (d.matrix(), q.matrix()),
                    _ => return err("Invalid call to addtodate"),
                };
                let f = str_at(args, 2, name)?;
                let shape = if d.len() != 1 { d.dim() } else { q.dim() };
                if d.len() != 1 && q.len() != 1 && d.dim() != q.dim() {
                    return err("addtodate: D and Q must have the same size or be scalars");
                }
                let mut out = Matrix::zeros(shape);
                for ((i, j), o) in out.indexed_iter_mut() {
                    let dv = if d.len() == 1 { d[[0, 0]] } else { d[[i, j]] };
                    let qv = if q.len() == 1 { q[[0, 0]] } else { q[[i, j]] };
                    *o = fio::addtodate(dv, qv, &f)?;
                }
                one(Value::Num(out))
            }
            _ => Ok(None),
        }
    }

    /// `exist` code for files: 2 for a file (or `name.m` on the search path), 7 for a directory.
    pub(super) fn exist_file(&self, name: &str) -> f64 {
        if name.is_empty() {
            return 0.0;
        }
        if self.find_function_file(name).is_some() {
            return 2.0;
        }
        match self.find_file(name) {
            Some(p) if p.is_dir() => 7.0,
            Some(_) => 2.0,
            None => 0.0,
        }
    }

    /// Whether `name` is a user function that was loaded from a `name.m` file on the path.
    pub(super) fn function_from_file(&self, name: &str) -> bool {
        self.io.file_funcs.contains(name)
    }

    fn find_function_file(&self, name: &str) -> Option<PathBuf> {
        if !name.chars().next().is_some_and(|c| c.is_alphabetic()) || !name.chars().all(|c| c.is_alphanumeric() || c == '_') {
            return None;
        }
        let file = format!("{name}.m");
        std::iter::once(PathBuf::from(&file)).chain(self.io.path.iter().map(|d| Path::new(d).join(&file))).find(|p| p.is_file())
    }

    /// Lazy function lookup: runs `name.m` from the current directory or the search path.
    /// Function files are parsed and their functions registered before the call; script files
    /// run in the caller's workspace. Returns `None` when no such file exists.
    pub(super) fn call_from_path(&mut self, name: &str, args: Vec<Value>, nargout: usize, ignored: Option<Vec<bool>>) -> RResult<Option<Vec<Value>>> {
        let Some(path) = self.find_function_file(name) else { return Ok(None) };
        let src = fs::read_to_string(&path).map_err(|e| ScriptError::runtime(format!("{}: {}", path.display(), io_msg(&e))))?;
        let program = crate::parse(&src).map_err(|e| ScriptError::runtime(format!("parse error in {}: {e}", path.display())))?;
        if matches!(program.first(), Some(Stmt::Function(_))) {
            let main = self.register_functions(&program, &src).unwrap();
            let f = self.functions.get(&main).cloned().unwrap();
            if main != name {
                self.functions.insert(name.to_string(), f.clone());
            }
            self.io.file_funcs.insert(name.to_string());
            return self.call_user(&f, args, nargout, ignored).map(Some);
        }
        if !args.is_empty() {
            return err(format!("invalid use of script {} in index expression", path.display()));
        }
        self.register_functions(&program, &src);
        self.exec_block(&program)?;
        Ok(Some(vec![]))
    }

    /// Registers the functions of a parsed file; returns the first function's name.
    fn register_functions(&mut self, program: &[Stmt], src: &str) -> Option<String> {
        let lines: Vec<&str> = src.lines().collect();
        let mut first = None;
        for s in program {
            if let Stmt::Function(f) = s {
                let (a, b) = f.lines;
                let text = lines.get(a.saturating_sub(1)..b.min(lines.len())).unwrap_or_default().join("\n");
                self.func_src.insert(f.name.clone(), text.trim_end().to_string());
                self.functions.insert(f.name.clone(), Rc::new(f.clone()));
                first.get_or_insert(f.name.clone());
            }
        }
        first
    }

    fn run_script_file(&mut self, file: &str, fname: &str) -> RResult<()> {
        let path = self
            .find_file(file)
            .filter(|p| p.is_file())
            .or_else(|| if Path::new(file).extension().is_none() { self.find_file(&format!("{file}.m")).filter(|p| p.is_file()) } else { None });
        let Some(path) = path else { return err(format!("{fname}: file SCRIPT must exist and be a valid Octave scriptfile")) };
        let src = fs::read_to_string(&path).map_err(|e| ScriptError::runtime(format!("{fname}: {}", io_msg(&e))))?;
        let program = crate::parse(&src).map_err(|e| ScriptError::runtime(format!("parse error in {}: {e}", path.display())))?;
        self.register_functions(&program, &src);
        self.exec_block(&program)?;
        Ok(())
    }

    fn path_string(&self) -> String {
        std::iter::once(".".to_string()).chain(self.io.path.iter().cloned()).collect::<Vec<_>>().join(pathsep())
    }

    fn split_path_args(args: &[Value], fname: &str) -> RResult<Vec<String>> {
        let mut dirs = vec![];
        for a in args {
            if let Value::Str(s) = a {
                if s.starts_with('-') {
                    continue;
                }
                dirs.extend(s.split(pathsep()).filter(|d| !d.is_empty()).map(str::to_string));
            } else if !matches!(a, Value::Num(_)) {
                return err(format!("{fname}: all arguments must be strings"));
            }
        }
        Ok(dirs)
    }

    fn io_system(&mut self, name: &str, args: &[Value], nargout: usize) -> RResult<Option<Vec<Value>>> {
        let one = |v: Value| Ok(Some(vec![v]));
        let status3 = |ok: bool, msg: String, id: &str| -> RResult<Option<Vec<Value>>> {
            Ok(Some(vec![bool_val(ok), str_val(msg), str_val(if ok { "" } else { id })]))
        };
        match name {
            "exist" if args.len() == 2 => {
                let n = str_at(args, 0, name)?;
                let ty = str_at(args, 1, name)?;
                let code = match ty.as_str() {
                    "var" => if self.lookup(&n).is_some() { 1.0 } else { 0.0 },
                    "builtin" => if self.exist_code(&n) == 5.0 { 5.0 } else { 0.0 },
                    "file" => self.exist_file(&n),
                    "dir" => if self.exist_file(&n) == 7.0 { 7.0 } else { 0.0 },
                    "class" => 0.0,
                    _ => return err(format!("exist: unrecognized type argument \"{ty}\"")),
                };
                one(Value::num(code))
            }
            "exist" => Ok(None),
            "isfile" | "isfolder" | "isdir" => {
                let Some(v) = args.first() else { return err(format!("Invalid call to {name}")) };
                let test = |s: &str| if name == "isfile" { Path::new(s).is_file() } else { Path::new(s).is_dir() };
                match v {
                    Value::Cell(c) => {
                        let vals = c.data.iter().map(|x| x.text().map(|s| if test(&s) { 1.0 } else { 0.0 })).collect::<RResult<Vec<_>>>()?;
                        one(Value::Num(Matrix::from_shape_vec((c.cols, c.rows), vals).unwrap().reversed_axes()))
                    }
                    Value::Str(s) => one(bool_val(test(s))),
                    _ => one(bool_val(false)),
                }
            }
            "is_absolute_filename" => one(bool_val(matches!(args.first(), Some(Value::Str(s)) if Path::new(s).is_absolute()))),
            "make_absolute_filename" => one(str_val(path_text(&abs_path(&str_at(args, 0, name)?)))),
            "dir" | "ls" => {
                let target = if args.is_empty() { ".".to_string() } else { str_at(args, args.len() - 1, name)? };
                let target = if target.starts_with('-') { ".".to_string() } else { target };
                let mut entries: Vec<(String, PathBuf)> = vec![];
                if has_wildcard(&target) {
                    entries = glob_paths(&target).into_iter().map(|p| (p.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(), p)).collect();
                } else if Path::new(&target).is_dir() {
                    if name == "dir" {
                        entries.push((".".into(), PathBuf::from(&target)));
                        entries.push(("..".into(), Path::new(&target).join("..")));
                    }
                    let mut rest: Vec<(String, PathBuf)> = fs::read_dir(&target)
                        .map_err(|e| ScriptError::runtime(format!("{name}: {}", io_msg(&e))))?
                        .filter_map(|e| e.ok())
                        .map(|e| (e.file_name().to_string_lossy().into_owned(), e.path()))
                        .filter(|(n, _)| name == "dir" || !n.starts_with('.'))
                        .collect();
                    rest.sort();
                    entries.extend(rest);
                } else if Path::new(&target).exists() {
                    let p = PathBuf::from(&target);
                    entries.push((p.file_name().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default(), p));
                } else if name == "ls" {
                    return err(format!("ls: cannot access '{target}': No such file or directory"));
                } else {
                    eprintln!("warning: dir: nonexistent directory '{target}'");
                }
                let names: Vec<String> = entries.iter().map(|(n, _)| n.clone()).collect();
                if nargout == 0 {
                    let text = list_columns(&names);
                    self.write(&text)?;
                    return Ok(Some(vec![]));
                }
                if name == "ls" {
                    return one(strings_val(names));
                }
                let fields = ["name", "folder", "date", "bytes", "isdir", "datenum", "statinfo"];
                let elems: Vec<Vec<Value>> = entries
                    .iter()
                    .map(|(n, p)| {
                        let meta = fs::metadata(p).ok();
                        let dn = meta.as_ref().map_or(0.0, file_datenum);
                        let folder = abs_path(&path_text(p)).parent().map(path_text).unwrap_or_default();
                        let folder = if n == "." || n == ".." { path_text(&abs_path(&target)) } else { folder };
                        let isdir = meta.as_ref().is_some_and(|m| m.is_dir());
                        let bytes = meta.as_ref().map_or(0.0, |m| if m.is_dir() { 0.0 } else { m.len() as f64 });
                        vec![
                            str_val(n.clone()),
                            str_val(folder),
                            str_val(fio::datestr(fio::datevec(dn), fio::std_format(0).unwrap())),
                            Value::num(bytes),
                            bool_val(isdir),
                            Value::num(dn),
                            Value::Struct(StructArray::scalar()),
                        ]
                    })
                    .collect();
                one(Value::Struct(StructArray { rows: elems.len(), cols: 1, fields: fields.iter().map(|s| s.to_string()).collect(), elems }))
            }
            "glob" => {
                let pats = string_list(args.first().ok_or_else(|| ScriptError::runtime("Invalid call to glob"))?, name)?;
                let mut hits: Vec<Value> = vec![];
                for p in pats {
                    hits.extend(glob_paths(&p).into_iter().map(|q| str_val(path_text(&q))));
                }
                one(Value::Cell(CellArray::column(hits)))
            }
            "pwd" => one(str_val(path_text(&std::env::current_dir().map_err(|e| ScriptError::runtime(format!("pwd: {}", io_msg(&e))))?))),
            "cd" => {
                let old = std::env::current_dir().map(|p| path_text(&p)).unwrap_or_default();
                let target = match args.first() {
                    Some(v) => v.text()?,
                    None => std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE")).unwrap_or_else(|_| ".".into()),
                };
                if !target.is_empty() {
                    std::env::set_current_dir(&target).map_err(|e| ScriptError::runtime(format!("cd: {target}: {}", io_msg(&e))))?;
                }
                if nargout > 0 { one(str_val(old)) } else { Ok(Some(vec![])) }
            }
            "mkdir" => {
                let dir = match args {
                    [p, d] => Path::new(&p.text()?).join(d.text()?),
                    [d] => PathBuf::from(d.text()?),
                    _ => return err("Invalid call to mkdir"),
                };
                let (ok, msg) = if dir.is_dir() {
                    (true, "directory exists".to_string())
                } else {
                    match fs::create_dir_all(&dir) {
                        Ok(()) => (true, String::new()),
                        Err(e) => (false, io_msg(&e)),
                    }
                };
                if nargout == 0 {
                    if !ok {
                        return err(format!("mkdir: operation failed: {msg}"));
                    }
                    return Ok(Some(vec![]));
                }
                status3(ok, msg.clone(), "mkdir").map(|r| r.map(|mut v| {
                    if ok && msg == "directory exists" {
                        v[2] = str_val("mkdir");
                    }
                    v
                }))
            }
            "rmdir" => {
                let dir = str_at(args, 0, name)?;
                let recursive = matches!(args.get(1), Some(Value::Str(s)) if s == "s");
                let res = if recursive { fs::remove_dir_all(&dir) } else { fs::remove_dir(&dir) };
                let (ok, msg) = match res {
                    Ok(()) => (true, String::new()),
                    Err(e) => (false, io_msg(&e)),
                };
                if nargout == 0 {
                    if !ok {
                        return err(format!("rmdir: operation failed: {msg}"));
                    }
                    return Ok(Some(vec![]));
                }
                status3(ok, msg, "rmdir")
            }
            "delete" => {
                for a in args {
                    let pat = a.text()?;
                    let hits = glob_paths(&pat);
                    if hits.is_empty() {
                        eprintln!("warning: delete: no such file: {pat}");
                    }
                    for h in hits {
                        if h.is_dir() {
                            return err(format!("delete: '{}' is a directory", h.display()));
                        }
                        fs::remove_file(&h).map_err(|e| ScriptError::runtime(format!("delete: {}: {}", h.display(), io_msg(&e))))?;
                    }
                }
                Ok(Some(vec![]))
            }
            "unlink" | "rename" => {
                let res = if name == "unlink" {
                    fs::remove_file(str_at(args, 0, name)?)
                } else {
                    fs::rename(str_at(args, 0, name)?, str_at(args, 1, name)?)
                };
                let (code, msg) = match res {
                    Ok(()) => (0.0, String::new()),
                    Err(e) => (-1.0, io_msg(&e)),
                };
                if nargout == 0 {
                    if code != 0.0 {
                        return err(format!("{name}: operation failed: {msg}"));
                    }
                    return Ok(Some(vec![]));
                }
                Ok(Some(vec![Value::num(code), str_val(msg)]))
            }
            "copyfile" | "movefile" => {
                let srcs = string_list(args.first().ok_or_else(|| ScriptError::runtime(format!("Invalid call to {name}")))?, name)?;
                let dst = str_at(args, 1, name)?;
                let mut files = vec![];
                for s in &srcs {
                    files.extend(glob_paths(s));
                }
                let result: Result<(), String> = (|| {
                    if files.is_empty() {
                        return Err("no files to move".replace("move", if name == "copyfile" { "copy" } else { "move" }));
                    }
                    let dst_dir = Path::new(&dst).is_dir();
                    if files.len() > 1 && !dst_dir {
                        return Err("when copying multiple files, DEST must be a directory".into());
                    }
                    for f in &files {
                        let target = if dst_dir { Path::new(&dst).join(f.file_name().unwrap_or_default()) } else { PathBuf::from(&dst) };
                        let r = if name == "movefile" {
                            fs::rename(f, &target).or_else(|_| copy_recursive(f, &target).and_then(|_| if f.is_dir() { fs::remove_dir_all(f) } else { fs::remove_file(f) }))
                        } else {
                            copy_recursive(f, &target)
                        };
                        r.map_err(|e| io_msg(&e))?;
                    }
                    Ok(())
                })();
                let (ok, msg) = match result {
                    Ok(()) => (true, String::new()),
                    Err(m) => (false, m),
                };
                if nargout == 0 {
                    if !ok {
                        return err(format!("{name}: operation failed: {msg}"));
                    }
                    return Ok(Some(vec![]));
                }
                status3(ok, msg, name)
            }
            "tempdir" => {
                let t = path_text(&temp_dir());
                one(str_val(t.trim_end_matches(is_sep).to_string()))
            }
            "tempname" => {
                let dir = match args.first() {
                    Some(v) if !v.matrix().is_empty() => v.text()?,
                    _ => path_text(&temp_dir()),
                };
                let prefix = match args.get(1) {
                    Some(v) => v.text()?,
                    None => "oct-".into(),
                };
                one(str_val(path_text(&Path::new(&dir).join(format!("{prefix}{}", random_suffix())))))
            }
            "fullfile" => {
                let mut parts: Vec<String> = vec![];
                let mut cell_tail: Option<Vec<String>> = None;
                for (k, a) in args.iter().enumerate() {
                    match a {
                        Value::Cell(_) if k + 1 == args.len() => cell_tail = Some(string_list(a, name)?),
                        other => parts.push(other.text()?),
                    }
                }
                let join = |parts: &[String]| -> String {
                    let mut out = String::new();
                    for p in parts.iter().filter(|p| !p.is_empty()) {
                        if !out.is_empty() && !out.ends_with(is_sep) {
                            out.push(filesep());
                        }
                        let p = if !out.is_empty() { p.trim_start_matches(is_sep) } else { p.as_str() };
                        out.push_str(p);
                    }
                    out
                };
                match cell_tail {
                    Some(tails) => {
                        let vals = tails
                            .into_iter()
                            .map(|t| {
                                let mut all = parts.clone();
                                all.push(t);
                                str_val(join(&all))
                            })
                            .collect();
                        one(Value::Cell(CellArray::row(vals)))
                    }
                    None => one(str_val(join(&parts))),
                }
            }
            "fileparts" => {
                let f = str_at(args, 0, name)?;
                let chars: Vec<char> = f.chars().collect();
                let ds = chars.iter().rposition(|&c| is_sep(c));
                let es = chars.iter().rposition(|&c| c == '.').filter(|&e| ds.is_none_or(|d| e > d));
                let dir: String = match ds {
                    None => String::new(),
                    Some(0) => chars[..1].iter().collect(),
                    Some(d) => chars[..d].iter().collect(),
                };
                let start = ds.map_or(0, |d| d + 1);
                let end = es.unwrap_or(chars.len());
                let stem: String = chars[start..end].iter().collect();
                let ext: String = chars[end..].iter().collect();
                Ok(Some(vec![str_val(dir), str_val(stem), str_val(ext)]))
            }
            "filesep" => {
                let all = matches!(args.first(), Some(Value::Str(s)) if s == "all");
                one(str_val(if all && cfg!(windows) { "\\/".to_string() } else { filesep().to_string() }))
            }
            "pathsep" => one(str_val(pathsep())),
            "getenv" => {
                let n = str_at(args, 0, name)?;
                let v = match self.io.env.get(&n) {
                    Some(v) => v.clone().unwrap_or_default(),
                    None => std::env::var(&n).unwrap_or_default(),
                };
                one(str_val(v))
            }
            "setenv" | "putenv" => {
                let n = str_at(args, 0, name)?;
                let v = match args.get(1) {
                    Some(v) => v.text()?,
                    None => String::new(),
                };
                self.io.env.insert(n, Some(v));
                Ok(Some(vec![]))
            }
            "unsetenv" => {
                let n = str_at(args, 0, name)?;
                self.io.env.insert(n, None);
                one(Value::num(0.0))
            }
            "computer" => {
                let arch = std::env::consts::ARCH;
                let os = std::env::consts::OS;
                if matches!(args.first(), Some(Value::Str(s)) if s == "arch") {
                    let o = match os {
                        "linux" => "gnu-linux",
                        "macos" => "darwin",
                        other => other,
                    };
                    return one(str_val(format!("{o}-{arch}")));
                }
                let c = match os {
                    "windows" => format!("{arch}-w64-mingw32"),
                    "macos" => format!("{arch}-apple-darwin"),
                    "linux" => format!("{arch}-pc-linux-gnu"),
                    other => format!("{arch}-unknown-{other}"),
                };
                if nargout == 0 {
                    self.write(&format!("{c}\n"))?;
                    return Ok(Some(vec![]));
                }
                let endian = if cfg!(target_endian = "little") { "L" } else { "B" };
                Ok(Some(vec![str_val(c), Value::num(i64::MAX as f64), str_val(endian)]))
            }
            "ispc" => one(bool_val(cfg!(windows))),
            "isunix" => one(bool_val(cfg!(unix))),
            "ismac" => one(bool_val(cfg!(target_os = "macos"))),
            "nproc" => one(Value::num(std::thread::available_parallelism().map_or(1, |n| n.get()) as f64)),
            "getpid" => one(Value::num(process_id() as f64)),
            "version" | "OCTAVE_VERSION" => one(str_val(VERSION)),
            "addpath" | "rmpath" => {
                let old = self.path_string();
                let dirs = Self::split_path_args(args, name)?;
                if dirs.is_empty() && name == "addpath" {
                    return err("Invalid call to addpath");
                }
                let at_end = args.iter().any(|a| matches!(a, Value::Str(s) if s == "-end" || s == "-END"))
                    || args.iter().any(|a| matches!(a, Value::Num(m) if m.len() == 1 && m[[0, 0]] == 1.0));
                for d in dirs {
                    let abs = path_text(&abs_path(&d));
                    if name == "addpath" {
                        if !Path::new(&abs).is_dir() {
                            eprintln!("warning: addpath: {d}: No such file or directory");
                            continue;
                        }
                        self.io.path.retain(|p| *p != abs);
                        if at_end { self.io.path.push(abs) } else { self.io.path.insert(0, abs) }
                    } else {
                        let before = self.io.path.len();
                        self.io.path.retain(|p| *p != abs && *p != d);
                        if before == self.io.path.len() {
                            eprintln!("warning: rmpath: {d}: not found");
                        }
                    }
                }
                if nargout > 0 { one(str_val(old)) } else { Ok(Some(vec![])) }
            }
            "path" => {
                if !args.is_empty() {
                    let dirs = Self::split_path_args(args, name)?;
                    self.io.path = dirs.iter().filter(|d| d.as_str() != ".").map(|d| path_text(&abs_path(d))).collect();
                }
                if nargout > 0 {
                    return one(str_val(self.path_string()));
                }
                if args.is_empty() {
                    let mut s = String::from("\nOctave's search path contains the following directories:\n\n.\n");
                    for p in &self.io.path {
                        s.push_str(p);
                        s.push('\n');
                    }
                    s.push('\n');
                    self.write(&s)?;
                }
                Ok(Some(vec![]))
            }
            "genpath" => {
                let root = str_at(args, 0, name)?;
                fn walk(dir: &Path, out: &mut Vec<String>) {
                    out.push(path_text(dir));
                    let Ok(rd) = fs::read_dir(dir) else { return };
                    let mut subs: Vec<PathBuf> = rd
                        .filter_map(|e| e.ok())
                        .filter(|e| e.path().is_dir())
                        .filter(|e| {
                            let n = e.file_name().to_string_lossy().into_owned();
                            !(n.starts_with('.') || n.starts_with('@') || n.starts_with('+') || n == "private")
                        })
                        .map(|e| e.path())
                        .collect();
                    subs.sort();
                    for s in subs {
                        walk(&s, out);
                    }
                }
                let mut out = vec![];
                if Path::new(&root).is_dir() {
                    walk(Path::new(&root), &mut out);
                }
                one(str_val(out.join(pathsep())))
            }
            _ => Ok(None),
        }
    }
}
