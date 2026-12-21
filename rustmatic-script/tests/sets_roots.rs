use rustmatic_script::{run_to_string, transpile};
use rustmatic_script::transpile::transpile_numeric;

fn run(src: &str) -> String {
    run_to_string(src).unwrap_or_else(|e| panic!("script failed: {e}"))
}

fn run_err(src: &str) -> String {
    run_to_string(src).unwrap_err().message
}

/// Runs `src` and prints each named variable with `mat2str`, one per line.
fn show(src: &str, vars: &[&str]) -> String {
    let prints: String = vars.iter().map(|v| format!(" disp(mat2str({v}));")).collect();
    run(&format!("{src};{prints}"))
}

#[test]
fn unique_outputs_and_options() {
    assert_eq!(show("[u, i, j] = unique([3 1 1 2])", &["u", "i", "j"]), "[1 2 3]\n[2;4;1]\n[3;1;1;2]\n");
    assert_eq!(show("[u, i] = unique([3 1 1 2], 'last')", &["i"]), "[3;4;1]\n");
    assert_eq!(show("[u, i, j] = unique([3 1 1 2], 'stable')", &["u", "i", "j"]), "[3 1 2]\n[1;2;4]\n[1;2;2;3]\n");
    assert_eq!(show("[u, i, j] = unique([3 1 1 2], 'legacy')", &["i", "j"]), "[3 4 1]\n[3 1 1 2]\n");
    assert_eq!(show("u = unique([2;1;2])", &["u"]), "[1;2]\n");
    assert_eq!(show("u = unique([NaN 1 NaN])", &["u"]), "[1 NaN NaN]\n");
    assert_eq!(show("[u, i, j] = unique([1 2; 1 2; 0 1], 'rows')", &["u", "i", "j"]), "[0 1;1 2]\n[3;1]\n[2;2;1]\n");
    assert_eq!(run("disp(unique('hello'))"), "ehlo\n");
    assert!(run_err("unique([1 2], 'first', 'last')").contains("cannot specify both \"first\" and \"last\""));
    assert!(run_err("unique([1 2], 'bogus')").contains("unique: invalid option"));
}

#[test]
fn unique_cellstr() {
    assert_eq!(
        run("[u, i, j] = unique({'b', 'a', 'b'}); printf('%s %s|', u{:}); disp(size(u)); disp(mat2str(i)); disp(mat2str(j))"),
        "a b|   1   2\n[2;1]\n[2;1;2]\n"
    );
    assert_eq!(run("u = unique({'z'; 'y'; 'z'}, 'stable'); printf('%s ', u{:}); disp(size(u))"), "z y    2   1\n");
}

#[test]
fn binary_set_operations() {
    assert_eq!(show("[c, ia, ib] = intersect([1 2 3], [3 1])", &["c", "ia", "ib"]), "[1 3]\n[1;3]\n[2;1]\n");
    assert_eq!(show("[c, ia, ib] = union([1 3], [2 1])", &["c", "ia", "ib"]), "[1 2 3]\n[1;2]\n1\n");
    assert_eq!(show("[c, ia] = setdiff([5 4 3 2 1], [2 4])", &["c", "ia"]), "[1 3 5]\n[5;3;1]\n");
    assert_eq!(show("[c, ia, ib] = setxor([1 2 3], [3 4])", &["c", "ia", "ib"]), "[1 2 4]\n[1;2]\n2\n");
    assert_eq!(show("c = union([3 1], [2 1], 'stable')", &["c"]), "[3 1 2]\n");
    assert_eq!(show("c = intersect([1 2; 3 4; 5 6], [5 6; 1 2], 'rows')", &["c"]), "[1 2;5 6]\n");
    assert_eq!(show("c = setdiff([1;2;3], [2 9])", &["c"]), "[1;3]\n");
    assert_eq!(run("disp(intersect('hello', 'world')); disp(setdiff('abc', 'b'))"), "lo\nac\n");
    assert!(run_err("intersect([1 2], [1 2 3], 'rows')").contains("number of columns"));
}

#[test]
fn cellstr_set_operations() {
    assert_eq!(run("c = setdiff({'a', 'b', 'c'}, {'b'}); printf('%s ', c{:}); disp('')"), "a c \n");
    assert_eq!(run("[c, ia, ib] = intersect({'x', 'y', 'z'}, {'z', 'x'}); printf('%s ', c{:}); disp(mat2str([ia ib]))"), "x z [1 2;3 1]\n");
    assert_eq!(run("c = union('abc', {'d'}); printf('%s ', c{:}); disp(numel(c))"), "abc d 2\n");
    assert_eq!(run("c = setxor({'a', 'b'}, {'b', 'c'}); printf('%s ', c{:}); disp('')"), "a c \n");
    assert!(run_err("union({'a'}, [1 2])").contains("cell array of strings cannot be combined with a nonstring value"));
    assert!(run_err("intersect({'a'}, {'a'}, 'rows')").contains("cells not supported with \"rows\" flag"));
}

#[test]
fn ismember_forms() {
    assert_eq!(show("[tf, loc] = ismember([1 5 2], [2 1 0])", &["tf", "loc"]), "[1 0 1]\n[2 0 1]\n");
    assert_eq!(show("[tf, loc] = ismember([1 2; 3 4], [3 4; 1 2; 3 4], 'rows')", &["tf", "loc"]), "[1;1]\n[2;1]\n");
    assert_eq!(show("[tf, loc] = ismember('a', 'abc')", &["tf", "loc"]), "1\n1\n");
    assert_eq!(show("[tf, loc] = ismember('abc', {'x', 'abc'})", &["tf", "loc"]), "1\n2\n");
    assert_eq!(show("[tf, loc] = ismember({'a', 'q'; 'r', 'z'}, {'q', 'r'})", &["tf", "loc"]), "[0 1;1 0]\n[0 1;2 0]\n");
    assert_eq!(show("tf = ismember(98, 'abc')", &["tf"]), "1\n");
}

#[test]
fn powerset_and_uniquetol() {
    assert_eq!(run("c = powerset([2 1 2]); disp(size(c)); disp(isempty(c{1})); disp(mat2str(c{4}))"), "   1   4\n1\n[1 2]\n");
    assert_eq!(run("c = powerset({'b', 'a'}); disp(numel(c)); printf('%s ', c{4}{:}); disp('')"), "4\na b \n");
    assert_eq!(run("c = powerset([1 2; 3 4], 'rows'); disp(size(c)); disp(mat2str(c{4}))"), "   4   1\n[1 2;3 4]\n");
    assert_eq!(run("disp(numel(powerset([])))"), "0\n");
    assert_eq!(show("[c, ia, ic] = uniquetol([1 1+1e-13 2])", &["c", "ia", "ic"]), "[1 2]\n[1;3]\n[1;1;2]\n");
    assert_eq!(show("c = uniquetol([1 1.05 2], 0.1)", &["c"]), "[1 2]\n");
    assert_eq!(show("c = uniquetol([1 2; 1.01 2; 3 4], 0.01, 'ByRows', true)", &["c"]), "[1 2;3 4]\n");
    assert!(run_err("uniquetol([1 2], 'Bogus', 1)").contains("unknown property 'Bogus'"));
    assert_eq!(run("disp(exist('powerset') == exist('unique'))"), "1\n");
}

#[test]
fn polynomial_eigenvalues() {
    assert_eq!(show("z = sort(polyeig([8 0; 0 4], eye(2)))", &["z"]), "[-8;-4]\n");
    assert_eq!(run("z = sort(polyeig(2, -3, 1)); printf('%.6f ', z); disp('')"), "1.000000 2.000000 \n");
    assert_eq!(run("z = polyeig(1, 0, 1); disp(iscomplex(z)); printf('%.6f ', sort(imag(z))); disp('')"), "1\n-1.000000 1.000000 \n");
    assert_eq!(run("[v, z] = polyeig([2 0; 0 3], eye(2)); disp(size(v)); disp(max(abs(v)))"), "   2   2\n   1   1\n");
    assert!(run_err("polyeig([1 2], [1 2])").contains("coefficients must be square matrices"));
}

#[test]
fn roots_and_poly_round_trip() {
    assert_eq!(run("p = poly(roots([1 -2 5])); disp(isreal(p)); printf('%.6f ', p); disp('')"), "1\n1.000000 -2.000000 5.000000 \n");
    assert_eq!(run("r = sort(roots([0 0 1 -3 0])); disp(r')"), "   0   3\n");
    assert_eq!(run("p = poly([1i, 2]); disp(iscomplex(p))"), "1\n");
    assert!(run_err("roots([1 Inf])").contains("Inf or NaN"));
}

#[test]
fn solver_output_structs() {
    let out = run(
        "[x, fval, info, out] = fzero(@(x) x^2 - 2, [0 2]); \
         printf('%.6f %d %d %d\\n', x, info, out.iterations > 0, out.funcCount > 0); \
         disp(out.bracketx(1) <= x && x <= out.bracketx(2)); disp(numel(out.brackety))",
    );
    assert_eq!(out, "1.414214 1 1 1\n1\n2\n");
    assert_eq!(run("[x, f, e, o] = fminsearch(@(x) (x - 1)^2, 0); disp(o.algorithm)"), "Nelder-Mead simplex direct search\n");
    assert_eq!(run("[x, f, e, o] = fminbnd(@(x) (x - 1)^2, 0, 3); disp(isfield(o, 'funcCount'))"), "1\n");
    assert_eq!(run("[x, f, e, o] = fminunc(@(x) sum((x - 2).^2), [0 0]); disp(isfield(o, 'successful'))"), "1\n");
    assert_eq!(run("[x, f, e, o] = fsolve(@(x) x - 3, 0); disp(o.iterations >= 0)"), "1\n");
}

#[test]
fn transpiler_rejects_interpreter_only_set_forms() {
    for src in [
        "c = powerset([1 2]);",
        "c = uniquetol([1 2]);",
        "z = polyeig(1, 2);",
        "u = unique([1 2 1], 'stable');",
        "u = unique({'a', 'b'});",
    ] {
        let e = transpile_numeric(src).unwrap_err();
        assert!(e.message.starts_with("transpile:"), "{src}: {e}");
        assert!(transpile(src).is_ok(), "{src}");
    }
    let rs = transpile("[c, ia, ib] = intersect([1 2 3], [3 1]); u = unique([3 1 3]);").unwrap();
    assert!(rs.contains("intersect") && rs.contains("unique"));
}
