use rustmatic_script::run_to_string;

fn run(src: &str) -> String {
    run_to_string(src).unwrap_or_else(|e| panic!("script failed: {e}"))
}

fn run_err(src: &str) -> String {
    run_to_string(src).unwrap_err().message
}

#[test]
fn split_join_and_tokens() {
    assert_eq!(run("c = strsplit('a,b,,c', ','); disp(numel(c)); disp(c{3})"), "3\nc\n");
    assert_eq!(run("c = strsplit('a,b,,c', ',', 'CollapseDelimiters', false); disp(numel(c)); disp(isempty(c{3}))"), "4\n1\n");
    assert_eq!(run("c = strsplit('a1b22c', '\\d+', 'DelimiterType', 'RegularExpression'); disp(strjoin(c, '-'))"), "a-b-c\n");
    assert_eq!(run("disp(strjoin({'x', 'y', 'z'}))"), "x y z\n");
    assert_eq!(run("[t, r] = strtok('  hello world'); printf('[%s][%s]\\n', t, r)"), "[hello][ world]\n");
    assert_eq!(run("c = ostrsplit('a:b;c', ':;'); disp(c{3})"), "c\n");
    assert_eq!(run("disp(substr('hello', 2, 3)); disp(index('abcabc', 'b')); disp(rindex('abcabc', 'b'))"), "ell\n2\n5\n");
}

#[test]
fn regular_expressions() {
    assert_eq!(run("[s, e] = regexp('hello world', 'o'); disp([s; e])"), "   5   8\n   5   8\n");
    assert_eq!(run("[tok, mat] = regexp('ab12cd345', '(\\d)(\\d)', 'tokens', 'match'); disp(mat{2}); disp(tok{2}{1})"), "34\n3\n");
    assert_eq!(run("disp(regexp('abc', 'b', 'match', 'once'))"), "b\n");
    assert_eq!(run("n = regexp('key=val', '(?<k>\\w+)=(?<v>\\w+)', 'names'); disp(n.v)"), "val\n");
    assert_eq!(run("p = regexp('aXbXc', 'X', 'split'); disp(p{3})"), "c\n");
    assert_eq!(run("disp(regexpi('ABC', 'b', 'match'){1})"), "B\n");
    assert_eq!(run("disp(regexprep('abc', '(\\w)', '<$1>'))"), "<a><b><c>\n");
    assert_eq!(run("c = regexprep({'a1', 'b2'}, '\\d', '#'); disp(c{2})"), "b#\n");
    assert_eq!(run("m = regexp({'a1', 'b22'}, '\\d+', 'match'); disp(m{2}{1})"), "22\n");
    assert!(run_err("regexp('a', 'a', 'bogus')").contains("unknown option"));
}

#[test]
fn base_conversion() {
    assert_eq!(run("disp(dec2bin(5)); disp(dec2bin(5, 6)); disp(dec2hex(255))"), "101\n000101\nFF\n");
    assert_eq!(run("d = dec2bin([1 2 3]); disp(d{3})"), "11\n");
    assert_eq!(run("disp(dec2base(10, 3)); disp(base2dec('101', 3))"), "101\n10\n");
    assert_eq!(run("disp(bin2dec('101')); disp(hex2dec({'FF', '10'}))"), "5\n   255\n    16\n");
}

#[test]
fn cell_forms_of_string_functions() {
    assert_eq!(run("disp(strcmp({'a', 'b', 'a'}, 'a'))"), "   1   0   1\n");
    assert_eq!(run("disp(strcmpi({'A', 'b'}, {'a', 'B'}))"), "   1   1\n");
    assert_eq!(run("disp(strncmp({'abc', 'abd', 'x'}, 'abz', 2))"), "   1   1   0\n");
    assert_eq!(run("u = upper({'ab', 'c'}); disp(u{1})"), "AB\n");
    assert_eq!(run("t = strtrim({' a ', 'b  '}); printf('[%s]', t{:}); disp('')"), "[a][b]\n");
    assert_eq!(run("r = strrep({'aa', 'ba'}, 'a', 'x'); disp(r{2})"), "bx\n");
    assert_eq!(run("c = cellstr('abc  '); disp(numel(c{1}))"), "3\n");
}

#[test]
fn misc_string_helpers() {
    assert_eq!(run("disp(validatestring('app', {'apple', 'pear'}))"), "apple\n");
    assert!(run_err("validatestring('x', {'apple', 'pear'})").contains("does not match any valid string"));
    assert_eq!(run("disp(numel(deblank('hi   ')))"), "2\n");
    assert_eq!(run("disp(numel(do_string_escapes('a\\nb'))); disp(undo_string_escapes(char([97 10])))"), "3\na\\n\n");
    assert_eq!(run("disp(regexptranslate('escape', 'a.b'))"), "a\\.b\n");
}
