use rustmatic_script::{run_to_string, transpile};
use rustmatic_script::transpile::transpile_numeric;

#[test]
fn searches_and_compares_character_rows() {
    let src = "\
disp(isequal(strfind('abababa', 'aba'), [1 3 5]));
disp(isequal(strfind('abababa', 'aba', 'overlaps', false), [1 5]));
disp(isempty(strfind('abc', '')));
disp(isequal(strfind('aéaé', 'é'), [2 4]));
disp(strncmp('abce', 'abcd', 3) && !strncmp('ab', 'abc', 3));
disp(strncmp('a', 'b', 0) && strncmpi('AbC', 'aBcX', 3));
disp(startsWith('HELLO', 'he', 'IgnoreCase', true));
disp(endsWith('HELLO', 'LO') && endsWith('abc', ''));
";
    assert_eq!(run_to_string(src).unwrap(), "1\n".repeat(8));
}

#[test]
fn classifies_ascii_character_rows() {
    let src = "\
disp(isequal(isdigit('a1 9'), [0 1 0 1]));
disp(isequal(isspace(' a'), [1 0]));
disp(isequal(isalpha('aZ1!'), [1 1 0 0]));
disp(isequal(isxdigit('aF0xz'), [1 1 1 0 0]));
disp(isequal(ispunct('a !'), [0 0 1]));
disp(isequal(isascii('aé'), [1 0]));
";
    assert_eq!(run_to_string(src).unwrap(), "1\n".repeat(6));
}

#[test]
fn rejects_unsupported_string_forms() {
    for src in [
        "strfind('a', 'a', 'overlaps', 2)",
        "strfind('a', 'a', 'forcecelloutput', true)",
        "strfind(1, 'a')",
        "strncmp('a', 'b', -1)",
        "strncmp('a', 'b', 1.5)",
        "startsWith('a', 'a', 'wrong', true)",
        "isdigit(123)",
        "[a,b] = isspace(' ')",
    ] {
        assert!(run_to_string(src).is_err(), "{src}");
    }
    assert!(transpile_numeric("a = strfind('abc', 'a');").is_err());
    assert!(transpile("a = strfind('abc', 'a');").is_ok());
}
