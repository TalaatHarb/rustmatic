use rustmatic_script::transpile;

#[test]
fn generates_rust_using_core_functions() {
    let rs = transpile("x = linspace(0, 1, 5);\ny = sin(x) .* 2;\nprintf('%d\\n', sum(y));\nif y(end) > 1, disp('big'), end").unwrap();
    assert!(rs.contains("fn __run() -> R<()>"));
    assert!(rs.contains("__call1(\"linspace\""));
    assert!(rs.contains("ops::emul("));
    assert!(rs.contains("index::get(&y, &[Arg::Val(&rustmatic::scalar(index::end_value(&y, 0, 1)))])"));
    assert!(rs.contains(r#"format::sprintf("%d\\n""#));
}

#[test]
fn user_functions_become_rust_functions() {
    let rs = transpile("function [a, b] = two(x)\n a = x; b = 2 * x;\nend\n[p, q] = two(3);\ndisp(p + q)").unwrap();
    assert!(rs.contains("fn f_two(mut x: Matrix) -> R<(Matrix, Matrix)>"));
    assert!(rs.contains("f_two(rustmatic::scalar(3.0))?"));
}

#[test]
fn keywords_are_escaped() {
    let rs = transpile("loop = 1; match = loop + 1;").unwrap();
    assert!(rs.contains("let mut loop_ = "));
}

#[test]
fn unsupported_constructs_are_reported() {
    for src in ["s = 'abc';", "try, x = 1; catch, end", "x = sprintf('%d', 1);", "function r = f(a)\n r = a;\nend\nf()", "x = 1; x.a"] {
        let e = transpile(src).unwrap_err();
        assert!(e.message.starts_with("transpile:") || e.message.contains("parse"), "{src}: {e}");
    }
}
