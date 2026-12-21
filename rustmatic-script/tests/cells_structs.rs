use rustmatic_script::{run_to_string, transpile};
use rustmatic_script::transpile::transpile_numeric;

fn run(src: &str) -> String {
    run_to_string(src).unwrap_or_else(|e| panic!("script failed: {e}"))
}

fn run_err(src: &str) -> String {
    run_to_string(src).unwrap_err().message
}

#[test]
fn cell_literals_indexing_and_display() {
    assert_eq!(run("c = {1, 'two'}"), "c =\n{\n  [1,1] = 1\n  [1,2] = two\n}\n\n");
    assert_eq!(run("c = {}"), "c = {}(0x0)\n");
    assert_eq!(run("c = {1, 'two'; [3 4], {5}}; disp(c{1,2}); disp(class(c(2,:))); disp(size(c))"), "two\ncell\n   2   2\n");
    assert_eq!(run("c = {1, 2, 3}; disp(numel(c(2:3))); disp(c{end})"), "2\n3\n");
    assert_eq!(run("c = {{1, 'x'}}; disp(c{1}{2})"), "x\n");
    assert_eq!(run("c = {1, {2}}"), "c =\n{\n  [1,1] = 1\n  [1,2] =\n  {\n    [1,1] = 2\n  }\n\n}\n\n");
}

#[test]
fn comma_separated_lists() {
    assert_eq!(run("c = {3, 'x'}; [p, q] = c{:}; disp(p); disp(q)"), "3\nx\n");
    assert_eq!(run("c = {1, 5}; disp(max(c{:}))"), "5\n");
    assert_eq!(run("c = {1, 2}; v = [c{:}, 3]; disp(v)"), "   1   2   3\n");
    assert_eq!(run("s = struct('a', {1, 2, 3}); disp([s.a])"), "   1   2   3\n");
}

#[test]
fn nested_assignment_growth_and_deletion() {
    assert_eq!(run("c = {}; c{end+1} = 3; c{end+1} = 'x'; disp(numel(c)); c(1) = []; disp(c{1})"), "2\nx\n");
    assert_eq!(run("s.a.b = 1; s.a.c = 2; disp(s.a.b + s.a.c)"), "3\n");
    assert_eq!(run("s(2).x = 3; disp(size(s)); disp(isempty(s(1).x))"), "   1   2\n1\n");
    assert_eq!(run("s.list = {}; s.list{2} = 'b'; disp(s.list{2}); disp(isempty(s.list{1}))"), "b\n1\n");
    assert_eq!(run("f = 'dyn'; s.(f) = 4; disp(s.dyn); disp(s.(f) * 2)"), "4\n8\n");
    assert_eq!(run("c = {1, 2}; c{2}(3) = 7; disp(c{2})"), "   2   0   7\n");
}

#[test]
fn struct_display_and_functions() {
    assert_eq!(
        run("s.a = 1; s.b = 'hi'"),
        "s =\n\n  scalar structure containing the fields:\n\n    a = 1\n    b = hi\n\n"
    );
    assert_eq!(run("disp(isfield(struct('x', 1), {'x', 'z'}))"), "   1   0\n");
    assert_eq!(run("t = rmfield(struct('x', 1, 'y', 2), 'x'); disp(fieldnames(t){1})"), "y\n");
    assert_eq!(run("s = struct('x', 1, 'y', 2); disp(numfields(s)); disp(getfield(s, 'y')); s = setfield(s, 'x', 9); disp(s.x)"), "2\n2\n9\n");
    assert_eq!(run("c = struct2cell(struct('a', 1, 'b', 'q')); disp(c{2})"), "q\n");
    assert_eq!(run("s = cell2struct({1; 2}, {'u'; 'v'}, 1); disp(s.v)"), "2\n");
    assert_eq!(run("disp(structfun(@(x) x * 2, struct('a', 1, 'b', 2)))"), "   2\n   4\n");
}

#[test]
fn cellfun_and_conversions() {
    assert_eq!(run("disp(cellfun(@numel, {1:3, 'ab', []}))"), "   3   2   0\n");
    assert_eq!(run("disp(cellfun('isempty', {[], 1}))"), "   1   0\n");
    assert_eq!(run("u = cellfun(@(x) x * 2, {1, [1 2]}, 'UniformOutput', false); disp(u{2})"), "   2   4\n");
    assert_eq!(run("disp(cellfun(@(x) error('bad'), {1, 2}, 'ErrorHandler', @(e, x) -1))"), "  -1  -1\n");
    assert_eq!(run("q = arrayfun(@(x) 1:x, 1:3, 'UniformOutput', false); disp(q{3})"), "   1   2   3\n");
    assert_eq!(run("disp(cell2mat({[1 2], 3; [4 5], 6}))"), "   1   2   3\n   4   5   6\n");
    assert_eq!(run("n = num2cell([1 2]); disp(class(n)); disp(n{2})"), "cell\n2\n");
    assert_eq!(run("[a, b] = deal(7, 8); disp([a b]); [p, q] = deal(1); disp([p q])"), "   7   8\n   1   1\n");
    assert_eq!(run("disp(isequal({1, 'a'}, {1, 'a'})); disp(isequal(struct('a', 1), struct('a', 2)))"), "1\n0\n");
    assert_eq!(run("disp(iscell({})); disp(isstruct(struct())); disp(iscellstr({'a', 1}))"), "1\n1\n0\n");
}

#[test]
fn control_flow_with_containers() {
    assert_eq!(run("for e = {1, 'a'}\n disp(class(e))\nend"), "cell\ncell\n");
    assert_eq!(run("switch 'b'\n case {'a', 'b'}\n  disp('hit')\n otherwise\n  disp('miss')\nend"), "hit\n");
}

#[test]
fn varargin_and_varargout() {
    let src = "function varargout = twice(varargin)\n for k = 1:nargin\n  varargout{k} = varargin{k} * 2;\n end\nend\n";
    assert_eq!(run(&format!("{src}[a, b] = twice(1, 2); disp([a b])")), "   2   4\n");
    assert_eq!(run("f = @(varargin) numel(varargin); disp(f(1, 2, 3))"), "3\n");
}

#[test]
fn option_structures() {
    assert_eq!(run("o = optimset('TolX', 1e-8); disp(optimget(o, 'tolx'))"), "1.0000e-08\n");
    assert_eq!(run("x = fzero(@(x) x^2 - 2, [0 2], optimset('TolX', 1e-12)); printf('%.10f\\n', x)"), "1.4142135624\n");
    assert_eq!(run("[t, y] = ode45(@(t, y) -y, [0 1], 1, odeset('RelTol', 1e-8, 'AbsTol', 1e-10)); printf('%.6f\\n', y(end))"), "0.367879\n");
    assert!(run_err("fzero(@(x) x, 1, 5)").contains("OPTIONS must be a scalar structure"));
}

#[test]
fn container_type_errors() {
    assert!(run_err("c = {1, 2}; c + 1").contains("binary operator '+' not implemented for 'cell'"));
    assert!(run_err("s.a = 1; sum(s)").contains("wrong type argument"));
}

#[test]
fn transpiler_rejects_cells_and_structs() {
    assert!(transpile_numeric("c = {1, 2};").unwrap_err().message.contains("cell arrays are not supported"));
    assert!(transpile_numeric("x = [1 2]; y = x{1};").unwrap_err().message.contains("cell arrays are not supported"));
    assert!(transpile_numeric("s.a = 1;").unwrap_err().message.contains("not supported"));
    for src in ["c = {1, 2};", "s.a = 1; disp(s.a)"] {
        assert!(transpile(src).unwrap().contains("rustmatic_script::runtime"), "{src}");
    }
}
