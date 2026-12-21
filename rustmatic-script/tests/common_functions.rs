use rustmatic_script::{run_to_string, transpile};
use rustmatic_script::transpile::transpile_numeric;

fn run(src: &str) -> String {
    run_to_string(src).unwrap_or_else(|e| panic!("script failed: {e}"))
}

fn run_err(src: &str) -> String {
    run_to_string(src).unwrap_err().message
}

#[test]
fn eval_family() {
    assert_eq!(run("eval('x = 1 + 2;'); disp(x)"), "3\n");
    assert_eq!(run("y = eval('2 * 21'); disp(y)"), "42\n");
    assert_eq!(run("eval('error(''boom'')', 'disp(lasterr())')"), "boom\n");
    assert_eq!(run("eval('z = 5')"), "z = 5\n");
    assert_eq!(run("s = evalc('disp(7)'); disp(strtrim(s))"), "7\n");
    assert_eq!(
        run("function f()\n assignin('caller', 'q', 9);\n v = evalin('caller', 'w');\n disp(v)\nend\nw = 4; f(); disp(q)"),
        "4\n9\n"
    );
    assert_eq!(run("function g()\n assignin('base', 'b1', 3);\nend\ng(); disp(b1)"), "3\n");
}

#[test]
fn errors_and_exceptions() {
    assert_eq!(
        run("try\n error('pkg:id', 'value %d', 3);\ncatch ME\n disp(ME.identifier); disp(ME.message)\nend"),
        "pkg:id\nvalue 3\n"
    );
    assert_eq!(run("try\n error('plain');\ncatch err\n disp(err.message); disp(isempty(err.identifier))\nend"), "plain\n1\n");
    assert_eq!(
        run("try\n try\n error('a:b', 'inner');\n catch e\n rethrow(e);\n end\ncatch e2\n disp(e2.identifier)\nend"),
        "a:b\n"
    );
    assert_eq!(run("ME = MException('x:y', 'n=%d', 4); disp(ME.message); disp(ME.identifier)"), "n=4\nx:y\n");
    assert_eq!(run("try\n throw(MException('m:n', 'thrown'));\ncatch q\n disp(q.message)\nend"), "thrown\n");
    assert_eq!(run("try\n error(struct('message', 'sm', 'identifier', 's:m'));\ncatch q\n disp(q.identifier)\nend"), "s:m\n");
    assert_eq!(run("try\n undefined_thing_xyz;\ncatch q\n disp(q.identifier)\nend"), "Octave:undefined-function\n");
    assert_eq!(run("try, error('last one'); end; disp(lasterr())"), "last one\n");
}

#[test]
fn assertions_and_validation() {
    assert_eq!(run("assert(true); assert([1 2 3], [1 2 3]); assert(pi, 3.14159, 1e-5); disp('ok')"), "ok\n");
    assert!(run_err("assert(1 == 2)").contains("assert (1 == 2) failed"));
    assert_eq!(run_err("assert(false, 'bad %d', 7)"), "bad 7");
    assert!(run_err("assert([1 2 3], [1 2 4])").contains("ASSERT errors"));
    assert!(run_err("validateattributes(-1, {'numeric'}, {'positive'})").contains("positive"));
    assert_eq!(run("validateattributes([1 2], {'numeric'}, {'vector', 'integer'}); disp('ok')"), "ok\n");
    assert!(run_err("function f(a, b)\n narginchk(2, 2);\nend\nf(1)").contains("not enough input arguments"));
    assert!(run_err("function f(a)\n print_usage();\nend\nf(1)").contains("Invalid call to f"));
    assert_eq!(run("function f(a)\n disp(inputname(1));\nend\nfoo = 1; f(foo)"), "foo\n");
    assert_eq!(run("disp(nthargout(2, @max, [1 9 3]))"), "2\n");
    assert_eq!(run("disp(ifelse(true, 1, 2)); disp(merge([1 0 1], [1 2 3], [4 5 6]))"), "1\n   1   5   3\n");
    assert_eq!(run("disp(genvarname('x y')); disp(genvarname('for'))"), "x_y\nxfor\n");
}

#[test]
fn random_seeding() {
    assert_eq!(run("rng(42); a = rand(1, 3); rng(42); b = rand(1, 3); disp(isequal(a, b))"), "1\n");
    assert_eq!(run("rand('seed', 3); a = rand(); rand('seed', 3); disp(a == rand())"), "1\n");
    assert_eq!(run("randn('state', 1); a = randn(2); randn('state', 1); disp(isequal(a, randn(2)))"), "1\n");
    assert_eq!(run("s = rng(); r1 = rand(); rng(s); disp(r1 == rand())"), "1\n");
    assert_eq!(run("rng('default'); a = rand(); rng(0); disp(a == rand())"), "1\n");
    assert_eq!(run("z = zeros(2, 'int32'); disp(size(z))"), "   2   2\n");
}

#[test]
fn strings_cells_and_flips() {
    assert_eq!(run("disp(contains('hello world', 'wor')); disp(contains({'ab', 'cd'}, 'c'))"), "1\n   0   1\n");
    assert_eq!(run("disp(contains('ABC', 'b', 'IgnoreCase', true))"), "1\n");
    assert_eq!(run("disp(double(newline))"), "10\n");
    assert_eq!(run("disp(fliplr('abc')); disp(flip('xyz'))"), "cba\nzyx\n");
    assert_eq!(run("c = mat2cell(magic(4), [1 3], [2 2]); disp(size(c{2, 1})); disp(c{1, 2})"), "   3   2\n    3   13\n");
    assert_eq!(run("c = cellslices(1:6, [1 4], [2 6]); disp(c{2})"), "   4   5   6\n");
    assert_eq!(run("disp(cstrcat('a ', 'b'))"), "a b\n");
}

#[test]
fn numeric_additions() {
    assert_eq!(run("disp(sub2ind([3 4], 2, 3)); [r, c] = ind2sub([3 4], 8); disp([r c])"), "8\n   2   3\n");
    assert_eq!(run("disp(factor(60)); [p, k] = factor(60); disp([p; k])"), "   2   2   3   5\n   2   3   5\n   2   1   1\n");
    assert_eq!(run("disp(int8(200)); disp(uint8(-3)); disp(int32(2.5)); disp(int16(-2.5))"), "127\n0\n3\n-3\n");
    assert_eq!(run("disp(idivide(7, 2)); disp(idivide(7, 2, 'round')); disp(idivide(-7, 2, 'floor'))"), "3\n4\n-4\n");
    assert_eq!(run("disp(intmax('uint8')); disp(intmin('int8')); disp(isinteger(5))"), "255\n-128\n0\n");
    assert_eq!(run("disp(movmean([1 2 3 4 5], 3))"), "   1.5000   2.0000   3.0000   4.0000   4.5000\n");
    assert_eq!(run("disp(movsum([1 2 3 4], [1 0]))"), "   1   3   5   7\n");
    assert_eq!(run("disp(movmax([1 3 2 5], 2, 'Endpoints', 'discard'))"), "   3   3   5\n");
    assert_eq!(run("disp(normalize([1 2 3]))"), "  -1   0   1\n");
    assert_eq!(run("disp(normalize([2 4 6], 'range'))"), "        0   0.5000   1.0000\n");
    assert_eq!(run("disp(rescale([1 2 3], -1, 1))"), "  -1   0   1\n");
    assert_eq!(run("[n, e] = histcounts([1 2 2 3 5], [0 2 4 6]); disp(n); disp(e)"), "   1   3   1\n   0   2   4   6\n");
    assert_eq!(run("disp(histcounts([1 2 3 4], 2))"), "   2   2\n");
    assert_eq!(run("b = besselh(0, 1, 1); printf('%.4f %.4f\\n', real(b), imag(b))"), "0.7652 0.0883\n");
}

#[test]
fn common_option_forms() {
    assert_eq!(run("[s, k] = sort([3 1 4 1 5], 'descend'); disp(s); disp(k)"), "   5   4   3   1   1\n   5   3   1   2   4\n");
    assert_eq!(run("disp(sort([3 1; 2 4], 2, 'descend'))"), "   3   1\n   4   2\n");
    assert_eq!(run("x = [3 1 4 1 5 9]; disp(find(x > 2, 2)); disp(find(x > 2, 2, 'last'))"), "   1   3\n   5   6\n");
    assert_eq!(run("[r, c] = find([0 1; 1 0]); disp([r c])"), "   2   1\n   1   2\n");
    assert_eq!(run("disp(round(pi, 2)); disp(round(1234.5, -2)); disp(round(123.456, 2, 'significant'))"), "3.1400\n1200\n120\n");
    assert_eq!(run("A = magic(3); disp(sum(A, 'all')); disp(max(A, [], 'all')); disp(mean(A, 'all'))"), "45\n9\n5\n");
    assert_eq!(run("disp(diff([1 4 9 16], 2)); disp(diff([1 2; 4 8], 1, 2))"), "   2   2\n   1\n   4\n");
    assert_eq!(run("disp(interp1([1 2 3], [10 20 30], 2.4, 'nearest')); disp(interp1([1 2], [1 2], 3, 'linear', 0))"), "20\n0\n");
    assert_eq!(run("disp(interp1([1 2], [1 2], 3, 'linear', 'extrap'))"), "3\n");
    assert_eq!(run("disp(mat2str([pi 1; 2 exp(1)], 3))"), "[3.14 1;2 2.72]\n");
    assert_eq!(run("disp(num2str([1.5 2.25])); disp(num2str([10 200])); disp(num2str([1 NaN 3]))"), "1.5        2.25\n10  200\n1  NaN    3\n");
}

#[test]
fn transpiler_support() {
    for src in ["eval('1')", "x = cell(2);", "assert(1)", "rng(1)", "c = struct();", "[a, b] = deal(1, 2);", "keyboard"] {
        assert!(transpile_numeric(src).unwrap_err().message.contains("not supported"), "{src}");
        assert!(transpile(src).unwrap().contains("rustmatic_script::runtime"), "{src}");
    }
    let code = transpile("i = sub2ind([3 4], 2, 3); y = int32(2.6); m = movmean([1 2 3], 3); disp(i + y + sum(m))").unwrap();
    assert!(code.contains("\"sub2ind\""));
}
