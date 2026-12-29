use rustmatic_script::transpile::transpile_numeric;
use rustmatic_script::{run_to_string, with_big_stack};

#[test]
fn real_only_builtins_reject_non_numeric_arguments() {
    let calls = [
        (
            "polyval",
            vec!["VALUE, 2", "[1 2], VALUE", "[1 2], 2, VALUE"],
        ),
        ("polyder", vec!["VALUE", "[1 2], VALUE"]),
        ("polyint", vec!["VALUE", "[1 2], VALUE"]),
        ("compan", vec!["VALUE"]),
        ("deconv", vec!["VALUE, [1 2]", "[1 2], VALUE"]),
        ("polyvalm", vec!["VALUE, eye(2)", "[1 2], VALUE"]),
        ("polyreduce", vec!["VALUE"]),
        ("polyaffine", vec!["VALUE, [0 1]", "[1 2], VALUE"]),
        ("conv", vec!["VALUE, [1 2]", "[1 2], VALUE"]),
        ("hilb", vec!["VALUE"]),
        ("vander", vec!["VALUE", "[1 2], VALUE"]),
        ("rot90", vec!["VALUE", "[1 2], VALUE"]),
        ("toeplitz", vec!["VALUE", "[1 2], VALUE"]),
        ("hankel", vec!["VALUE", "[1 2], VALUE"]),
        ("logspace", vec!["1, 2, VALUE"]),
        ("meshgrid", vec!["VALUE", "[1 2], VALUE"]),
        ("ndgrid", vec!["VALUE", "[1 2], VALUE"]),
        ("unique", vec!["VALUE"]),
        ("union", vec!["VALUE, [1 2]", "[1 2], VALUE"]),
        ("intersect", vec!["VALUE, [1 2]", "[1 2], VALUE"]),
        ("setdiff", vec!["VALUE, [1 2]", "[1 2], VALUE"]),
        ("setxor", vec!["VALUE, [1 2]", "[1 2], VALUE"]),
        ("ismember", vec!["VALUE, [1 2]", "[1 2], VALUE"]),
        ("cumtrapz", vec!["VALUE", "[1 2], VALUE"]),
        ("cov", vec!["VALUE", "[1 2], VALUE"]),
        ("corr", vec!["VALUE", "[1 2], VALUE"]),
    ];

    for (name, arguments) in calls {
        for args in arguments {
            for (value, kind) in [("'same'", "string"), ("1+2i", "complex")] {
                // Set operations accept char arguments (Octave char sets).
                let char_sets = [
                    "unique",
                    "union",
                    "intersect",
                    "setdiff",
                    "setxor",
                    "ismember",
                ];
                if kind == "string" && char_sets.contains(&name) {
                    continue;
                }
                if kind == "complex" && matches!(name, "cov" | "corr") {
                    continue;
                }
                let src = format!(
                    "v = {value}; result = {name}({});",
                    args.replace("VALUE", "v")
                );
                let error = run_to_string(&src).unwrap_err();
                assert_eq!(
                    error.message,
                    format!("{name}: {kind} arguments are not supported"),
                    "{src}"
                );
            }
        }
    }
}

#[test]
fn transpiler_rejects_non_numeric_builtin_literals() {
    let calls = [
        (
            "polyval",
            vec!["VALUE, 2", "[1 2], VALUE", "[1 2], 2, VALUE"],
        ),
        ("polyder", vec!["VALUE", "[1 2], VALUE"]),
        ("polyint", vec!["VALUE", "[1 2], VALUE"]),
        ("compan", vec!["VALUE"]),
        ("deconv", vec!["VALUE, [1 2]", "[1 2], VALUE"]),
        ("polyvalm", vec!["VALUE, eye(2)", "[1 2], VALUE"]),
        ("polyreduce", vec!["VALUE"]),
        ("polyaffine", vec!["VALUE, [0 1]", "[1 2], VALUE"]),
        ("conv", vec!["VALUE, [1 2]", "[1 2], VALUE"]),
        ("hilb", vec!["VALUE"]),
        ("vander", vec!["VALUE", "[1 2], VALUE"]),
        ("rot90", vec!["VALUE", "[1 2], VALUE"]),
        ("toeplitz", vec!["VALUE", "[1 2], VALUE"]),
        ("hankel", vec!["VALUE", "[1 2], VALUE"]),
        ("logspace", vec!["VALUE, 2", "1, VALUE", "1, 2, VALUE"]),
        ("meshgrid", vec!["VALUE", "[1 2], VALUE"]),
        ("ndgrid", vec!["VALUE", "[1 2], VALUE"]),
        ("unique", vec!["VALUE"]),
        ("union", vec!["VALUE, [1 2]", "[1 2], VALUE"]),
        ("intersect", vec!["VALUE, [1 2]", "[1 2], VALUE"]),
        ("setdiff", vec!["VALUE, [1 2]", "[1 2], VALUE"]),
        ("setxor", vec!["VALUE, [1 2]", "[1 2], VALUE"]),
        ("ismember", vec!["VALUE, [1 2]", "[1 2], VALUE"]),
        ("cumtrapz", vec!["VALUE", "[1 2], VALUE"]),
        ("cov", vec!["VALUE", "[1 2], VALUE"]),
        ("corr", vec!["VALUE", "[1 2], VALUE"]),
    ];

    for (name, arguments) in calls {
        for args in arguments {
            for (value, kind) in [("'same'", "string"), ("1+2i", "complex")] {
                let src = format!("result = {name}({});", args.replace("VALUE", value));
                let input = src.clone();
                let error = with_big_stack(move || transpile_numeric(&input)).unwrap_err();
                assert!(
                    error.message.contains(kind) && error.message.contains("not supported"),
                    "{src}: {error}"
                );
            }
        }
    }
}

#[test]
fn user_functions_shadow_builtin_type_checks() {
    let src = "function r = polyder(x)\n r = x;\nend\ndisp(polyder('hello'));";
    assert_eq!(run_to_string(src).unwrap(), "hello\n");
}
