use rustmatic_script::{run_to_string, transpile, with_big_stack};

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
        (
            "conv",
            vec!["VALUE, [1 2]", "[1 2], VALUE", "[1 2], [3 4], VALUE"],
        ),
        ("hilb", vec!["VALUE"]),
        ("vander", vec!["VALUE", "[1 2], VALUE"]),
        ("rot90", vec!["VALUE", "[1 2], VALUE"]),
        ("toeplitz", vec!["VALUE", "[1 2], VALUE"]),
        ("hankel", vec!["VALUE", "[1 2], VALUE"]),
    ];

    for (name, arguments) in calls {
        for args in arguments {
            for (value, kind) in [("'same'", "string"), ("1+2i", "complex")] {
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
        (
            "conv",
            vec!["VALUE, [1 2]", "[1 2], VALUE", "[1 2], [3 4], VALUE"],
        ),
        ("hilb", vec!["VALUE"]),
        ("vander", vec!["VALUE", "[1 2], VALUE"]),
        ("rot90", vec!["VALUE", "[1 2], VALUE"]),
        ("toeplitz", vec!["VALUE", "[1 2], VALUE"]),
        ("hankel", vec!["VALUE", "[1 2], VALUE"]),
    ];

    for (name, arguments) in calls {
        for args in arguments {
            for (value, kind) in [("'same'", "string"), ("1+2i", "complex")] {
                let src = format!("result = {name}({});", args.replace("VALUE", value));
                let input = src.clone();
                let error = with_big_stack(move || transpile(&input)).unwrap_err();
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
