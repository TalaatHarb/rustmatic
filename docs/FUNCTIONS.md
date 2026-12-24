# Rustmatic function reference

This is the reference for every function and language feature that Rustmatic scripts can
use today. It is derived from the interpreter (`rustmatic-script`) and the numeric core
(`rustmatic`). Planned work is tracked in [ROADMAP.md](../ROADMAP.md); anything not listed
here is not implemented yet.

## Conventions

- **Values.** Every numeric value is a 2-D matrix of `double`s; a scalar is a 1x1 matrix.
  There are no N-D arrays or integer types: `int8`..`uint64` and `single` are emulated by
  rounding/saturating doubles (see [Integer-type conversions](#integer-type-conversions)). The interpreter additionally has
  complex matrices, character strings (`'abc'`, a 1xN row; numeric functions see their
  character codes), function handles, and 2-D cell arrays and struct arrays (see
  [Cell arrays and structs](#cell-arrays-and-structs)). There is no multi-row character
  matrix: functions that return several rows of text return a column cell array of strings.
- **Indexing** is 1-based and column-major: `A(k)` (linear), `A(r, c)`, `:` and `end`.
- **Truthiness** (`if`, `while`, `&&`, ...): a value is true when it is non-empty and every
  element is non-zero.
- **Logical values** are ordinary 0/1 matrices (`true`/`false` are `1`/`0`). A 0/1 matrix whose
  length matches the indexed extent acts as a mask: `x(x > 0)`.
- **Dimensions.** `dim` arguments are `1` (down columns) or `2` (along rows). When omitted,
  reductions use the first non-singleton dimension, so vectors reduce to a scalar.
- **Call forms.** `[a, b] = f(x[, opt])`: square brackets inside a call mark optional
  arguments; multiple outputs are only computed when requested.
- **Transpiler column.** `rustmatic-script transpile` falls back to a dynamic backend when
  the standalone backend rejects a script, but matching interpreter behavior is a goal, not
  a guarantee; see [known gaps](../TRANSPILER_GAPS.md). The column describes historical
  numeric-backend support and may not reflect current backend selection or verified parity
  for every call. `Yes` indicates numeric calls intended for the standalone
  numeric backend (dispatched through the core `builtin::call`, depending only on
  `rustmatic`). `No`, `Partial` and *No (runtime)* mean the call (or the noted forms, such as
  string options like `gammainc(x, a, 'upper')`, complex values, strings, cells, structs,
  function handles, file and system I/O, evaluation, error objects and `rng`) makes the
  transpiler use the dynamic backend, whose output also depends on `rustmatic-script`. Notes
  that say a form "is rejected" or "is interpreter-only" refer to the numeric backend.
- **Errors** follow Octave wording where practical (`error: ...`); real-only functions report
  an error instead of returning complex results unless noted.

## Contents

1. [Language and syntax](#language-and-syntax)
2. [Cell arrays and structs](#cell-arrays-and-structs)
3. [Function handles and functionals](#function-handles-and-functionals)
4. [Constants](#constants)
5. [Arithmetic and elementwise operations](#arithmetic-and-elementwise-operations)
6. [Exponents and logarithms](#exponents-and-logarithms)
7. [Trigonometry](#trigonometry)
8. [Rounding and number theory](#rounding-and-number-theory)
9. [Special functions](#special-functions)
10. [Bit operations](#bit-operations)
11. [Construction and manipulation](#construction-and-manipulation)
12. [Predicates and size queries](#predicates-and-size-queries)
13. [Famous and special matrices](#famous-and-special-matrices)
14. [Random numbers](#random-numbers)
15. [Reductions and statistics](#reductions-and-statistics)
16. [Probability distributions](#probability-distributions)
17. [Statistical tests](#statistical-tests)
18. [Sets](#sets)
19. [Linear algebra and factorizations](#linear-algebra-and-factorizations)
20. [Sparse matrices](#sparse-matrices)
21. [Matrix functions](#matrix-functions)
22. [Polynomials and interpolation](#polynomials-and-interpolation)
23. [Signal processing](#signal-processing)
24. [Geometry and coordinates](#geometry-and-coordinates)
25. [Quadrature, optimization and ODEs](#quadrature-optimization-and-odes)
26. [Mathematical programming](#mathematical-programming)
27. [Complex numbers](#complex-numbers)
28. [Strings](#strings)
29. [I/O and formatting](#io-and-formatting)
30. [File I/O](#file-io)
31. [File system, path and environment](#file-system-path-and-environment)
32. [Dates and times](#dates-and-times)
33. [Plotting](#plotting)
34. [Evaluation and error handling](#evaluation-and-error-handling)
35. [Introspection, workspace and timing](#introspection-workspace-and-timing)

---

## Language and syntax

### Lexical elements

| Feature | Syntax | Notes | Transpiler |
|---|---|---|---|
| Comments | `% text`, `# text`, block `%{ ... %}` / `#{ ... #}` | Block markers must be alone on their line. | Yes |
| Line continuation | `...` at end of line | | Yes |
| Numbers | `3`, `2.5`, `.5`, `1e-3`, `1.5E+2` | All values are doubles. | Yes |
| Imaginary literals | `3i`, `2.5j`, `1e3i` | Produce complex values. | No |
| Strings | `'single'` (`''` escapes a quote), `"double"` (backslash escapes such as `\n`, `\t`) | Strings are 1xN character rows. | Only as literals in I/O/plot calls |
| Statement separators | newline, `,` (display), `;` (suppress display) | Unsuppressed expressions/assignments print `name = value`; bare expressions set `ans`. | Yes |

### Operators

Listed from lowest to highest precedence.

| Level | Operators | Meaning |
|---|---|---|
| 1 | `\|\|` | Short-circuit OR (operands must be truthy-testable) |
| 2 | `&&` | Short-circuit AND |
| 3 | `\|` | Elementwise OR (broadcasting) |
| 4 | `&` | Elementwise AND |
| 5 | `==` `~=` `!=` `<` `<=` `>` `>=` | Elementwise comparison → 0/1 matrix |
| 6 | `a:b`, `a:s:b` | Range (row vector) |
| 7 | `+` `-` | Addition, subtraction (broadcasting) |
| 8 | `*` `/` `\` `.*` `./` `.\` | Matrix product, right/left matrix division (`A\b` solves `A*x = b`, least squares when non-square), elementwise product and divisions |
| 9 | unary `-` `+` `!` `~` | Negation, logical NOT |
| 10 | `^` `.^` | Matrix power (square matrix, integer or general real exponent) and elementwise power; left-associative, binds tighter than unary minus (`-2^2 == -4`, `2^-1` allowed) |
| 11 | postfix `(...)` `'` `.'` | Indexing/calls, conjugate transpose, transpose |

Elementwise operators broadcast singleton dimensions (scalar with matrix, row with column).
Complex operands are supported in the interpreter; comparisons `< <= > >=` of complex values
compare magnitudes.

### Statements and control flow

| Construct | Syntax | Notes | Transpiler |
|---|---|---|---|
| Assignment | `x = expr`, `A(i, j) = v`, `A(idx) = []` | Indexed assignment grows the matrix (zero-filled); assigning `[]` deletes elements, rows or columns. | Yes |
| Multiple assignment | `[a, b] = f(...)`, `[~, i] = max(x)` | `~` discards an output. | Yes |
| Compound assignment | `x += e`, `x -= e`, `x *= e`, `x /= e`, `x++`, `x--` | `++`/`--` only as statements. | Yes |
| If | `if c ... elseif c ... else ... end` (`endif`) | | Yes |
| While | `while c ... end` (`endwhile`) | | Yes |
| Do-until | `do ... until c` | | Yes |
| For | `for v = expr ... end` (`endfor`), `for (v = expr)`, `parfor` | Iterates over the columns of `expr`; over a cell array, `v` is each 1x1 cell column. `parfor` runs serially. | Yes (numeric) |
| Switch | `switch x case v ... case {a, b} ... otherwise ... end` | Numeric scalars or strings compared for equality; a cell-array case label (`{...}`, also a cell variable) lists alternatives. | Yes (numeric) |
| Try/catch | `try ... catch [err] ... end` (`end_try_catch`) | `err` is a struct with `message`, `identifier` (set by `error(id, ...)`) and `stack`; see [Evaluation and error handling](#evaluation-and-error-handling). | No |
| Loop control | `break`, `continue`, `return` | | Yes |
| Command syntax | `hold on`, `grid off`, `close all`, `axis tight`, `clear x y`, `format long`, `type f`, `who`, `whos`, `exist x`, `clc`, `more off`, `pkg load ...`, `clearvars ...`, `save f.txt x`, `load f.txt`, `cd ..`, `mkdir d`, `delete f`, `addpath d`, `ls`, `dir`, `run f` | Words after the command are passed as string arguments. Among plotting commands only `hold`, `grid`, `axis` and `close` accept command syntax. | Partial |

### Functions

| Feature | Syntax | Notes | Transpiler |
|---|---|---|---|
| Function definition | `function [o1, o2] = name(a, b) ... end` (`endfunction`, or no terminator at file end) | Defined anywhere in the script file; `~` ignores an input parameter. | Yes |
| Sibling files | `name.m` next to the main script whose first line starts with `function` | Loaded automatically by the CLI runner (`run`) and examples runner. | Yes |
| Function files on the path | `name.m` in the current directory or a directory added with `addpath` | An unknown name is loaded lazily from `name.m` (current directory first, then the search path); `exist` reports such functions as 2. | No |
| `nargin`, `nargout` | inside a function | Number of supplied inputs / requested outputs. | Yes |
| `varargin`, `varargout` | `function varargout = f(a, varargin)`, `@(varargin) numel(varargin)` | Trailing `varargin` collects extra inputs in a 1xN cell array; `varargout{k}` supplies outputs beyond the named ones. Anonymous functions accept `varargin` too. | No |
| Recursion | | Depth limited to 256 calls. | Yes |
| `ans` | | Holds the value of the last bare expression. | Yes |

### Indexing

| Feature | Example | Notes | Transpiler |
|---|---|---|---|
| Linear / 2-D | `A(5)`, `A(2, 3)`, `A([1 3], :)` | Column-major linear order. | Yes |
| Colon | `A(:)` (column), `A(:, 2)` | | Yes |
| `end` | `x(end)`, `A(end, end-1)`, `x(end+1) = v` | Refers to the extent of the dimension being indexed. | Yes |
| Logical mask | `x(x > 2)`, `A(logical(M))` | 0/1 matrix of the same length/shape. | Yes |
| Growth | `x(10) = 1`, `A(3, 4) = 2` | Missing elements are filled with 0 (spaces for strings). | Yes |
| Deletion | `x(2) = []`, `A(:, 1) = []` | | Yes |
| Indexing results | `magic(3)(2, :)` | Indexing a call result or literal. | No |
| String indexing | `s(2:3)`, `s(end:-1:1)` | Returns a string. | No |

### Matrix literals and concatenation

`[1 2 3]`, `[1, 2; 3, 4]`, rows separated by `;` or newlines. Inside brackets, whitespace
separates elements, so `[a -b]` has two elements while `[a - b]` has one. `[A, B]`
concatenates horizontally and `[A; B]` vertically; `[]` is the 0x0 empty matrix.
`['abc' 'def']` concatenates strings (single row; mixing numbers converts them to characters).

---

## Cell arrays and structs

Cell arrays and struct arrays are 2-D containers available in the interpreter only. The
transpiler rejects cell literals, brace indexing, field access and cell/struct assignment
(`cell arrays are not supported`, `struct fields are not supported`, `cell and struct
assignments are not supported`). Container builtins called with numeric arguments only (for
example `cell(2)` or `iscell(1)`) are not rejected but fail when the generated program runs.

### Syntax and semantics

| Feature | Example | Notes |
|---|---|---|
| Cell literal | `c = {1, 'two', [3 4]; 5, {}, @sin}` | Rows and columns as in matrix literals; a nested `{...}` element stays a nested cell. `{}` is a 0x0 cell. |
| Content indexing | `c{2}`, `c{1, 3}`, `c{end}` | Returns the stored value. With several indices (`c{:}`, `c{1:2}`) it produces a comma-separated list. |
| Cell indexing | `c(2)`, `c(:, 1)`, `c([1 3])` | Returns a sub-cell array. |
| Comma-separated lists | `[a, b] = c{1:2}`, `f(c{:})`, `[c{:}]`, `{c{:}, 5}`, `[s.f]` | Expand into multiple outputs, function arguments, or matrix/cell elements. |
| Cell assignment | `c{3} = v`, `c(2) = {v}`, `c{end+1} = v`, `c{2, 4} = v` | Grows the cell array, filling new elements with `[]`. |
| Deletion | `c(2) = []`, `c(:, 1) = []` | Removes cells (parentheses only). |
| Struct fields | `s.a = 1`, `s.a.b = 2`, `x = s.a` | Assigning a field creates the struct or field as needed; nested paths create nested structs. |
| Struct arrays | `s(2).x = 3`, `s(1)`, `numel(s)`, `[s.x]` | Every element has the same fields; new elements get `[]` in each field. `s.x` on an array gives a comma-separated list. |
| Dynamic fields | `s.(name) = v`, `s.(name)` | `name` must evaluate to a valid field-name string. |
| Mixed paths | `s.list{2} = v`, `c{1}.x = 4`, `s(2).y(3) = 1` | Assignment through any combination of field, brace and paren indexing. |
| Display | `c`, `s` | Octave-style: `c = { [1,1] = ... }`, `scalar structure containing the fields:` and `1x2 struct array containing the fields:`. |
| `class` | `class(c)`, `class(s)` | `'cell'` / `'struct'`. |

Size queries (`size`, `numel`, `length`, `rows`, `columns`, `ndims`, `isempty`, `isscalar`,
`isvector`, `isrow`, `iscolumn`, `ismatrix`), `class`, `disp`/`display`, `isequal`,
transposition (`'`, `.'`) and horizontal/vertical concatenation of cells (`[c1, c2]`) accept
containers. Numeric type predicates such as `isnumeric` return 0; other numeric builtins
(including `reshape`) report `wrong type argument 'cell array'`.

### Container functions

| Function | Call forms | Description | Notes | Transpiler |
|---|---|---|---|---|
| `cell` | `cell(n)`, `cell(m, n)`, `cell([m n])` | Cell array of empty matrices. | | No (runtime) |
| `iscell` `isstruct` | `iscell(x)` | 1 for a cell array / struct. | | No (runtime) |
| `iscellstr` | `iscellstr(c)` | 1 if every element of the cell array is a string. | | No (runtime) |
| `struct` | `s = struct()`, `struct([])`, `struct('f1', v1, 'f2', v2, ...)` | Builds a struct; cell-array values create a struct array of the same size (a scalar cell or non-cell value is shared). Use `{{...}}` to store a cell in a field. | | No (runtime) |
| `fieldnames` | `f = fieldnames(s)` | Field names as a column cell array, in creation order. | | No (runtime) |
| `numfields` | `numfields(s)` | Number of fields (0 for non-structs). | | No (runtime) |
| `isfield` | `isfield(s, name)`, `isfield(s, {n1, n2})` | 1 if the field exists; a cell of names gives a 0/1 matrix. | | No (runtime) |
| `rmfield` | `s = rmfield(s, name)`, `rmfield(s, {n1, n2})` | Removes fields; error if missing. | | No (runtime) |
| `setfield` `getfield` | `s = setfield(s, 'f', v)`, `v = getfield(s, 'f')` | Field access by name. | Scalar struct and a single field name only (no subscript arguments). | No (runtime) |
| `orderfields` | `[t, p] = orderfields(s)` | Sorts fields alphabetically; `p` is the permutation. | No second ordering argument. | No (runtime) |
| `struct2cell` | `c = struct2cell(s)` | Field values as an `nfields x numel(s)` cell array. | | No (runtime) |
| `cell2struct` | `s = cell2struct(c, fields[, dim])` | Builds a struct (array) whose fields run along dimension `dim` (default 1) of `c`. | | No (runtime) |
| `num2cell` | `c = num2cell(A)` | One cell per element (numeric, complex, string characters, or cell elements). | No `dims` argument. | No (runtime) |
| `cell2mat` | `M = cell2mat(c)` | Concatenates the contents of a cell array of matrices, strings or nested cells. | | No (runtime) |
| `deal` | `[a, b] = deal(x)`, `[a, b] = deal(x, y)` | Copies one input to every output or maps inputs to outputs. | | No (runtime) |
| `mat2cell` | `c = mat2cell(A, r[, c])` | Splits `A` into a cell array of blocks with row sizes `r` and column sizes `c`. | | No |
| `cellslices` | `c = cellslices(x, lb, ub[, dim])` | Cell array of the slices `lb(k):ub(k)` of `x` along `dim`. | | No |
| `isequal` | `isequal(a, b, ...)` | Recursive equality of cells and structs (field order ignored). | | No (runtime) |
| `optimset` `odeset` | `o = optimset('TolX', 1e-8, ...)`, `odeset(old, 'RelTol', 1e-6)` | Option structs (name/value pairs, optionally starting from an existing struct). | Used by the [functionals](#quadrature-optimization-and-odes). | No (runtime) |
| `optimget` `odeget` | `v = optimget(o, 'TolX'[, default])` | Reads an option, returning `default` (or `[]`) when unset. | | No (runtime) |

---

## Function handles and functionals

All functions in this section are interpreter-only (rejected by the transpiler).

| Function | Call forms | Description | Notes | Transpiler |
|---|---|---|---|---|
| `@name` | `f = @sin; f(0)` | Handle to a builtin or user function. | | No |
| `@(args) expr` | `g = @(x, y) x.^2 + a*y` | Anonymous function; captures variables (here `a`) by value at creation. | Single expression body. | No |
| `feval` | `[o...] = feval(f, args...)` | Calls a handle or a function named by a string. | | No |
| `func2str` | `s = func2str(f)` | Text of a handle (`sin`, `@(x) x .^ 2`). | | No |
| `str2func` | `f = str2func('sin')`, `str2func('@(x) x+1')` | Builds a handle from a name or anonymous-function text. | | No |
| `is_function_handle` | `tf = is_function_handle(x)` | 1 if `x` is a function handle. | | No |
| `arrayfun` | `[A, B, ...] = arrayfun(f, X, Y, ..., ['UniformOutput', tf][, 'ErrorHandler', h])` | Applies `f` to each element (inputs of equal size), collecting scalar results; with `'UniformOutput', false` each output is a cell array of the same size. | `h(err, args...)` is called when `f` fails; `err` has fields `message`, `identifier`, `index`. | No |
| `cellfun` | `[A, ...] = cellfun(f, C, D, ..., ['UniformOutput', tf][, 'ErrorHandler', h])` | Applies `f` (a handle or a function name such as `'isempty'`, `'length'`) to the contents of each cell. | Same options as `arrayfun`. | No |
| `structfun` | `[A, ...] = structfun(f, S[, 'UniformOutput', tf][, 'ErrorHandler', h])` | Applies `f` to every field value of a scalar struct; uniform results form a column, otherwise a struct with the same fields. | | No |
| `bsxfun` | `C = bsxfun(f, A, B)` | Applies a binary function with singleton expansion. | | No |
| `spfun` | `spfun(f, S)` | Applies `f` to the non-zero elements only. | Result is a full matrix. | No |
| `vectorize` | `vectorize(f)` | Converts the operators of a string or anonymous function to elementwise ones. | | No |
| `accumarray` | see [Construction](#construction-and-manipulation) | Accepts `@fn` as reducer. | | Partial |
| Operator functions | `plus minus times rdivide ldivide mtimes mrdivide mldivide power mpower eq ne lt le gt ge and or` `(a, b)`; `not uminus uplus transpose ctranspose` `(a)` | Function forms of `+ - .* ./ .\ * / \ .^ ^ == ~= < <= > >= & \| ! -x +x .' '`. | Exactly 1 or 2 arguments. | No |

---

## Constants

Constants accept optional size arguments like `zeros`: `pi(2, 3)`, `NaN(1, 4)`, `Inf([2 2])`.

| Function | Call forms | Description | Notes | Transpiler |
|---|---|---|---|---|
| `pi` | `pi`, `pi(n)`, `pi(m, n)` | π = 3.14159… | | Yes |
| `e` | `e`, `e(m, n)` | Euler's number 2.71828… | Shadowed by a variable named `e`. | Yes |
| `Inf`, `inf` | `Inf`, `Inf(m, n)` | Positive infinity. | | Yes |
| `NaN`, `nan`, `NA` | `NaN`, `NaN(m, n)` | Not-a-number (`NA` is an alias). | | Yes |
| `eps` | `eps`, `eps(m, n)` | Machine epsilon 2.2204e-16. | `eps(x)` is treated as a size, not the spacing at `x`. | Yes |
| `true`, `false` | `true`, `false(m, n)` | 1 and 0. | | Yes |
| `realmax`, `realmin` | `realmax`, `realmin(m, n)` | Largest finite double / smallest normalized positive double. | | Yes |
| `flintmax` | `flintmax` | 2^53, the largest consecutive integer in doubles. | No arguments. | Yes |
| `i`, `j`, `I`, `J` | `i`, `3 + 2*j` | Imaginary unit. | Shadowed by variables with these names. | No |
| `stdout`, `stderr` | `fprintf(stderr, ...)` | File ids 1 and 2. | The transpiler only accepts a literal `fprintf(2, ...)`. | No |

---

## Arithmetic and elementwise operations

| Function | Call forms | Description | Notes | Transpiler |
|---|---|---|---|---|
| `abs` | `abs(x)` | Absolute value \|x\| (modulus for complex). | | Yes |
| `sign` | `sign(x)` | −1, 0 or 1 by sign. | | Yes |
| `mod` | `mod(x, y)` | `x - floor(x./y).*y` (result has the sign of `y`; `mod(x, 0) = x`). | Broadcasting. | Yes |
| `rem` | `rem(x, y)` | `x - fix(x./y).*y` (result has the sign of `x`). | | Yes |
| `power` | `power(x, y)` | Elementwise `x.^y`. | Interpreter routes to the operator function. | No |
| `realpow` | `realpow(x, y)` | `x.^y`, error if the result would be complex. | | Yes |
| `hypot` | `hypot(x, y)` | `sqrt(x.^2 + y.^2)` without overflow. | | Yes |
| `cbrt` | `cbrt(x)` | Real cube root. | | Yes |
| `nthroot` | `nthroot(x, n)` | Real n-th root (negative `x` with odd `n` allowed). | | Yes |
| `sqrt` | `sqrt(x)` | Square root; negative input gives a complex result. | Complex results are interpreter-only. | Yes (real) |
| `realsqrt` | `realsqrt(x)` | Square root; error for negative input. | | Yes |
| `signbit` | `signbit(x)` | 1 where the sign bit is set (including `-0`). | | Yes |
| `xor` | `xor(a, b)` | Elementwise exclusive OR of truth values. | | Yes |
| `logical` | `logical(x)` | Converts to 0/1 (non-zero, including NaN, → 1). | | Yes |
| `double` | `double(x)` | Identity for numbers; character codes for strings. | | Yes |
| `transpose` | `transpose(A)` | `A.'` | | No |

See also [Operators](#operators) and the operator functions in
[Function handles](#function-handles-and-functionals).

---

## Exponents and logarithms

| Function | Call forms | Description | Notes | Transpiler |
|---|---|---|---|---|
| `exp` | `exp(x)` | eˣ | Complex input supported in interpreter. | Yes |
| `expm1` | `expm1(x)` | eˣ − 1, accurate for small x. | | Yes |
| `exp2` | `exp2(x)` | 2ˣ | | Yes |
| `pow2` | `pow2(x)`, `pow2(f, e)` | 2ˣ, or `f .* 2.^e`. | | Yes |
| `log` | `log(x)` | Natural logarithm; negative input gives complex result. | Complex results interpreter-only. | Yes (real) |
| `reallog` | `reallog(x)` | Natural log; error for negative input. | | Yes |
| `log1p` | `log1p(x)` | ln(1 + x), accurate for small x. | | Yes |
| `log2` | `log2(x)` | Base-2 logarithm. | `[f, e] = log2(x)` not supported. | Yes |
| `log10` | `log10(x)` | Base-10 logarithm. | | Yes |
| `nextpow2` | `nextpow2(x)` | Smallest `p` with `2^p >= abs(x)`. | | Yes |

---

## Trigonometry

All functions are elementwise. Inverse functions are real-only: values outside their real
domain give `NaN` (core `asin`, `acos`, `acosh`, `atanh`) or an error (the functions marked †).

| Function | Call forms | Description | Notes | Transpiler |
|---|---|---|---|---|
| `sin` `cos` `tan` | `sin(x)` | Sine, cosine, tangent (radians). | | Yes |
| `sec` `csc` `cot` | `sec(x)` | 1/cos, 1/sin, 1/tan. | | Yes |
| `asin` `acos` `atan` | `asin(x)` | Inverse sine, cosine, tangent. | Real only. | Yes |
| `asec`† `acsc`† `acot` | `asec(x)` | Inverse secant, cosecant, cotangent. | | Yes |
| `atan2` | `atan2(y, x)` | Four-quadrant inverse tangent in (−π, π]. | | Yes |
| `sinh` `cosh` `tanh` | `sinh(x)` | Hyperbolic functions. | | Yes |
| `sech` `csch` `coth` | `sech(x)` | Reciprocal hyperbolic functions. | | Yes |
| `asinh` `acosh` `atanh` | `asinh(x)` | Inverse hyperbolic functions. | Real only. | Yes |
| `asech`† `acsch`† `acoth`† | `asech(x)` | Inverse reciprocal hyperbolic functions. | | Yes |
| `sind` `cosd` `tand` | `sind(x)` | Trigonometric functions of degrees (exact at multiples of 90°). | | Yes |
| `secd` `cscd` `cotd` | `secd(x)` | Reciprocal functions of degrees. | | Yes |
| `asind`† `acosd`† `atand` | `asind(x)` | Inverse functions returning degrees. | | Yes |
| `asecd`† `acscd`† `acotd` | `asecd(x)` | Inverse reciprocal functions returning degrees. | | Yes |
| `atan2d` | `atan2d(y, x)` | Four-quadrant inverse tangent in degrees. | | Yes |
| `deg2rad` `rad2deg` | `deg2rad(x)` | Angle unit conversion. | | Yes |

---

## Rounding and number theory

| Function | Call forms | Description | Notes | Transpiler |
|---|---|---|---|---|
| `floor` `ceil` | `floor(x)` | Round toward −∞ / +∞. | | Yes |
| `round` | `round(x)`, `round(x, n)`, `round(x, n, 'significant')` | Round to nearest, halves away from zero; with `n`, to `n` decimal places (negative `n` rounds to tens, hundreds, ...) or `n` significant digits. | | Yes (no `'significant'`) |
| `roundb` | `roundb(x)` | Rounds to nearest, halves to even. | | Yes (real) |
| `fix` | `fix(x)` | Round toward zero. | | Yes |
| `chop` | `chop(x, ndigits[, base])` | Rounds to `ndigits` significant digits in `base` (default 10). | | Yes |
| `gcd` `lcm` | `gcd(a, b)` | Greatest common divisor / least common multiple (elementwise). | Two arguments only. | Yes |
| `factorial` | `factorial(n)` | n! (via the gamma function). | | Yes |
| `nchoosek` | `nchoosek(n, k)`, `nchoosek(v, k)` | Binomial coefficient C(n, k) = n!/(k!(n−k)!), or all k-element combinations of the vector `v` as rows (lexicographic by position). | | Yes |
| `bincoeff` | `bincoeff(n, k)` | Generalized binomial coefficient (real `n`), elementwise. | | Yes |
| `isprime` | `isprime(x)` | 1 where `x` is a prime. | | Yes |
| `primes` | `primes(n)` | Row of primes `<= n`. | | Yes |
| `list_primes` | `list_primes(n)` | Row of the first `n` primes. | `n` is required. | Yes |
| `perms` | `perms(v)` | All permutations of `v`, one per row, in reverse lexicographic order. | | Yes |
| `rat` | `[n, d] = rat(x[, tol])`, `s = rat(x)` | Rational approximation `n./d` by continued fractions; with one output returns the continued-fraction expansion string. | String form for scalars only. | No |
| `rats` | `s = rats(x[, len])` | Rational approximation as a string (`3/4`). | | No |
| `factor` | `p = factor(q)`, `[p, n] = factor(q)` | Prime factors of `q` in ascending order (with multiplicity), or the distinct primes `p` and their multiplicities `n`. | Scalar `q`. | Yes |
| `idivide` | `idivide(a, b[, op])` | Integer division rounded by `op`: `'fix'` (default), `'round'`, `'floor'` or `'ceil'`. | | Yes (no `op`) |
| `sub2ind` | `ind = sub2ind(dims, r, c)` | Linear indices of 1-based subscripts. | | Yes |
| `ind2sub` | `[r, c] = ind2sub(dims, ind)` | Subscripts of linear indices. | | Yes |
| `wrapTo180` `wrapToPi` | `wrapTo180(x)` | Wraps angles to [−180, 180] / [−π, π]. | | Yes |
| `wrapTo360` `wrapTo2Pi` | `wrapTo360(x)` | Wraps angles to [0, 360] / [0, 2π]. | | Yes |

### Integer-type conversions

Rustmatic has no integer or single-precision value types. The conversion functions round
half away from zero, saturate to the range of the target type and map NaN to 0, but the
result is still stored as a double, so later arithmetic is ordinary double arithmetic (no
integer saturation or rounding after `+`, `*`, ...). `class(int8(3))` is `'double'`.
`typecast` is not supported.

| Function | Call forms | Description | Notes | Transpiler |
|---|---|---|---|---|
| `int8` `uint8` `int16` `uint16` `int32` `uint32` `int64` `uint64` | `int32(x)` | Rounds and saturates to the integer range. | Result is a double. | Yes |
| `single` | `single(x)` | Rounds every element to the nearest `f32` value. | Result is a double. | Yes |
| `intmax` `intmin` | `intmax`, `intmax('uint8')` | Largest / smallest value of an integer type (default `'int32'`). | | Yes (no class name) |
| `cast` | `cast(x, 'int16')` | Converts to the named class (integer names, `'double'`, `'single'`, `'logical'`). | | No |
| Class arguments | `zeros(2, 'int32')`, `ones(1, 3, 'uint8')`, `eye(2, 'single')` | Trailing class name of array constructors, accepted and converted as above. | | No |
| `isinteger` | `isinteger(x)` | Always 0 (values are doubles). | | No (runtime) |
| `isfloat` | `isfloat(x)` | 1 for numeric values (including emulated integer values). | | No (runtime) |

---

## Special functions

Real arguments only, except `expint`; complex results raise an error.

| Function | Call forms | Description | Notes | Transpiler |
|---|---|---|---|---|
| `gamma` | `gamma(x)` | Γ(x). | | Yes |
| `gammaln`, `lgamma` | `gammaln(x)` | ln \|Γ(x)\|. | | Yes |
| `gammainc` | `gammainc(x, a[, tail])` | Regularized incomplete gamma P(a, x) = (1/Γ(a))∫₀ˣ t^(a−1)e^(−t) dt; `tail` `'lower'` (default), `'upper'` (Q = 1 − P), `'scaledlower'` or `'scaledupper'`. | | Yes (no tail) |
| `beta` | `beta(a, b)` | B(a, b) = Γ(a)Γ(b)/Γ(a+b). | | Yes |
| `betaln` | `betaln(a, b)` | ln B(a, b). | | Yes |
| `betainc` | `betainc(x, a, b[, tail])` | Regularized incomplete beta I_x(a, b); `tail` `'lower'` or `'upper'`. | | Yes (no tail) |
| `betaincinv` | `betaincinv(y, a, b[, tail])` | Inverse of `betainc` in `x`. | | Yes (no tail) |
| `psi` | `psi(x)`, `psi(k, x)` | Digamma ψ(x) = Γ′(x)/Γ(x), or polygamma of order `k`. | | Yes |
| `erf` `erfc` | `erf(x)` | Error function (2/√π)∫₀ˣ e^(−t²) dt and its complement. | | Yes |
| `erfcx` | `erfcx(x)` | Scaled complement e^(x²) erfc(x). | | Yes |
| `erfi` | `erfi(x)` | Imaginary error function −i·erf(ix). | | Yes |
| `erfinv` `erfcinv` | `erfinv(y)` | Inverses of `erf` and `erfc`. | | Yes |
| `dawson` | `dawson(x)` | Dawson's integral e^(−x²)∫₀ˣ e^(t²) dt. | | Yes |
| `expint` | `expint(x)` | Exponential integral E₁(x) = ∫ₓ^∞ e^(−t)/t dt. | Accepts negative and complex `x` (complex result). | No |
| `ellipke` | `[k, e] = ellipke(m[, tol])` | Complete elliptic integrals of the first and second kind, parameter `m`. | | Yes |
| `ellipj` | `[sn, cn, dn] = ellipj(u, m)` | Jacobi elliptic functions. | Real `u` only. | Yes |
| `legendre` | `legendre(n, x[, norm])` | Associated Legendre functions P_n^m(x), m = 0..n, one row per m; `norm` is `'unnorm'` (default), `'sch'` or `'norm'`. | | Yes (no norm) |
| `besselj` `bessely` | `[J, ierr] = besselj(alpha, x[, opt])` | Bessel functions of the first and second kind J_α(x), Y_α(x), solutions of x²y″ + xy′ + (x² − α²)y = 0, for real order α; `alpha` and `x` broadcast. | `opt` is accepted (scaling by e^(−\|imag x\|) is the identity for real `x`); values that would be complex (for example `bessely` for x < 0) are errors. `ierr` is 0, 2 for overflow, or 5 when the result is NaN for non-NaN inputs. | Yes |
| `besseli` `besselk` | `[I, ierr] = besseli(alpha, x[, opt])` | Modified Bessel functions I_α(x), K_α(x) (solutions of x²y″ + xy′ − (x² + α²)y = 0); `opt` nonzero returns the scaled e^(−\|x\|)I_α(x) and eˣK_α(x). | Computed with Temme's series, continued fractions and Hankel asymptotics. | Yes |
| `airy` | `[a, ierr] = airy(z)`, `airy(k, z[, opt])` | Airy functions: `k` = 0 Ai(z), 1 Ai′(z), 2 Bi(z), 3 Bi′(z), solutions of y″ = zy; `opt` returns the exponentially scaled values. | | Yes |
| `besselh` | `[H, ierr] = besselh(alpha[, k], x[, opt])` | Hankel functions H⁽ᵏ⁾_α(x) = J_α(x) ± iY_α(x) of the first (`k = 1`, default) or second kind; `opt` scales by e^(∓ix). | Complex result; real `x` only (values where `bessely` is complex, such as x < 0, are errors); `ierr` is 0. | No |

---

## Bit operations

Arguments must be non-negative integers below 2^53 (`flintmax`).

| Function | Call forms | Description | Notes | Transpiler |
|---|---|---|---|---|
| `bitand` `bitor` `bitxor` | `bitand(a, b)` | Bitwise AND / OR / XOR. | | Yes |
| `bitshift` | `bitshift(a, n[, bits])` | Shift left (`n > 0`) or right (`n < 0`), keeping `bits` low bits (default 53). | | Yes |
| `bitcmp` | `bitcmp(a[, k])` | Complement of the low `k` bits (default 53). | | Yes |
| `bitget` | `bitget(a, n)` | Value of bit `n` (1 = least significant). | | Yes |
| `bitset` | `bitset(a, n[, v])` | Sets bit `n` to `v` (default 1). | | Yes |

---

## Construction and manipulation

| Function | Call forms | Description | Notes | Transpiler |
|---|---|---|---|---|
| `zeros` `ones` | `zeros(n)`, `zeros(m, n)`, `zeros([m n])` | Matrix of zeros / ones. | | Yes |
| `eye` | `eye(n)`, `eye(m, n)`, `eye([m n])` | Identity matrix. | | Yes |
| `linspace` | `linspace(a, b[, n])` | `n` (default 100) equally spaced points from `a` to `b`. | | Yes |
| `logspace` | `logspace(a, b[, n])` | `n` (default 50) points from 10ᵃ to 10ᵇ; `b = pi` ends at π. | Limits may be infinite or complex; complex `n` is an error. | Yes (real) |
| `colon` | `colon(a, b)`, `colon(a, s, b)` | Same as `a:b` and `a:s:b`. | | Yes |
| `meshgrid` | `[X, Y] = meshgrid(x[, y])` | 2-D grid coordinates (rows follow `y`). | 2-D only. | Yes |
| `ndgrid` | `[X, Y] = ndgrid(x[, y])` | Like `meshgrid` with rows following `x`. | 2-D only. | Yes |
| `repmat` | `repmat(A, m[, n])`, `repmat(A, [m n])` | Tiles `A` m-by-n times. | Strings: repeats horizontally. | Yes |
| `reshape` | `reshape(A, m, n)`, `reshape(A, [m n])`, `reshape(A, [], n)` | Same elements, new shape (column-major). | 2-D only. | Yes |
| `resize` | `resize(A, m[, n])`, `resize(A, [m n])` | Truncates or zero-pads to the given size. | | Yes |
| `cat` | `cat(dim, A, B, ...)` | Concatenates along dimension 1 or 2. | | Yes |
| `horzcat` `vertcat` | `horzcat(A, B, ...)` | `[A, B, ...]` / `[A; B; ...]`. | | Yes |
| `blkdiag` | `blkdiag(A, B, ...)` | Block-diagonal matrix. | | Yes |
| `diag` | `diag(v)`, `diag(A)` | Diagonal matrix from a vector, or main diagonal of a matrix as a column. | Diagonal offset `k` is ignored. | Yes |
| `triu` `tril` | `triu(A[, k])` | Elements on and above / below diagonal `k` (default 0). | No `"pack"` option. | Yes |
| `fliplr` `flipud` | `fliplr(A)` | Reverse columns / rows. | Strings are reversed too (interpreter). | Yes (numeric) |
| `flip` | `flip(x[, dim])` | Reverses along the first non-singleton dimension or `dim`. | | Yes (numeric) |
| `rot90` | `rot90(A[, k])` | Rotates by `k`·90° counter-clockwise. | | Yes |
| `rotdim` | `rotdim(A[, n[, plane]])` | Rotation in the plane of two dimensions (`[1 2]` = `rot90`). | | Yes |
| `circshift` | `circshift(x, k[, dim])` | Circular shift by `k`. | Scalar `k` only. | Yes |
| `shift` | `shift(x, n[, dim])` | Circular shift (Octave `shift`). | | Yes |
| `permute` `ipermute` | `permute(A, perm)` | Dimension permutation (`[2 1]` transposes). | Result must be 2-D. | Yes |
| `squeeze` | `squeeze(A)` | Removes singleton dimensions (identity for 2-D). | | Yes |
| `shiftdim` | `[B, ns] = shiftdim(A[, n])` | Shifts dimensions; without `n` removes leading singletons. | Result must be 2-D. | Yes |
| `vec` | `vec(A[, dim])` | `A(:)` as a column (`dim` 1) or row (`dim` 2). | `dim` ≥ 3 needs N-D arrays. | Yes (real) |
| `vech` | `vech(A)` | Stacks the lower-triangular columns. | | Yes |
| `prepad` `postpad` | `postpad(x, l[, c[, dim]])` | Pads with `c` (default 0) or truncates to length `l` at the start / end. | | Yes |
| `sortrows` | `[s, i] = sortrows(A[, c])` | Sorts rows lexicographically; negative column indices in `c` sort descending. | | Yes |
| `common_size` | `[err, a, b, ...] = common_size(a, b, ...)` | Expands scalars to the common size; `err = 1` if sizes conflict. | | Yes |
| `repelems` | `repelems(x, r)` | Row repeating `x(r(1,k))` `r(2,k)` times. | | Yes |
| `nonzeros` | `nonzeros(A)` | Column of non-zero elements. | | Yes |
| `accumarray` | `accumarray(subs, vals[, sz[, fcn[, fill]]])` | Accumulates `vals` into cells addressed by `subs` (column of indices or `[row col]` pairs); `fcn` (handle, default sum) reduces duplicates; empty cells get `fill`. | Sparse output unsupported; `fcn` needs the interpreter. | Yes (no `fcn`) |
| `accumdim` | `accumdim(subs, vals[, dim[, n[, fcn[, fill]]]])` | Sums (or reduces with `fcn`) the slices of `vals` that share a subscript. | `fcn` needs the interpreter. | Yes (no `fcn`) |
| `find` | `find(x[, n[, direction]])`, `[r, c] = find(x)`, `[r, c, v] = find(x)` | Linear indices (or row/column subscripts and values) of non-zero elements; `n` limits the count, `direction` `'first'` (default) or `'last'`. | | Yes (no direction) |
| `lookup` | `idx = lookup(table, y[, opt])` | Interval index of `y` in a monotonic table; `opt` letters `m`, `b`, `l`, `r` as in Octave. | | Yes (no opt) |
| `nth_element` | `nth_element(x, n[, dim])` | The `n`-th smallest elements, `sort(x)(n)`. | | Yes |
| `sort` | `[s, i] = sort(x[, dim][, mode])` | Sort (columns of a matrix by default; NaN last for `'ascend'`), with permutation; `mode` `'ascend'` (default) or `'descend'`. | | Yes (no mode) |

---

## Predicates and size queries

| Function | Call forms | Description | Notes | Transpiler |
|---|---|---|---|---|
| `size` | `size(A)`, `size(A, dim)`, `[r, c] = size(A)` | Dimensions. | | Yes |
| `numel` | `numel(A)` | Number of elements. | | Yes |
| `length` | `length(A)` | Largest dimension (0 if empty). | | Yes |
| `rows` `columns` | `rows(A)` | Number of rows / columns. | | Yes |
| `ndims` | `ndims(A)` | Always 2. | | Yes |
| `isempty` `isscalar` `isvector` `isrow` `iscolumn` `issquare` `ismatrix` | `isempty(A)` | Shape tests (`ismatrix` is always 1). | | Yes |
| `isnan` `isinf` `isfinite` | `isnan(x)` | Elementwise floating-point class tests. | | Yes |
| `isequal` | `isequal(a, b, ...)` | 1 if all arguments have equal size and values. | | Yes |
| `isdiag` `istriu` `istril` | `isdiag(A)` | Structure tests. | | Yes |
| `isbanded` | `isbanded(A, lo, up)` | 1 if all non-zeros lie within the band. | | Yes |
| `bandwidth` | `[lo, up] = bandwidth(A)`, `bandwidth(A, type)` | Lower and upper bandwidth, or the one selected by `type` (`"lower"`, `"upper"`). | | Yes (no strings) |
| `issymmetric` `ishermitian` | `issymmetric(A[, skewopt][, tol])` | 1 if `A` equals `A.'` / `A'` within `tol`; `"skew"` tests the negated form. | | Yes (real, no strings) |
| `isdefinite` | `isdefinite(A[, tol])` | 1 if `A` is Hermitian positive definite within `tol`. | | Yes (real) |
| `issorted` | `issorted(v[, mode])`, `issorted(A, 'rows'[, mode])` | Sorted test, `mode` `'ascend'`, `'descend'` or `'either'`. | | Yes (no strings) |
| `nnz` | `nnz(x)` | Number of non-zero elements. | | Yes |

Type predicates (`ischar`, `isnumeric`, `isreal`, `iscomplex`, `islogical`, ...) are listed
under [Introspection](#introspection-workspace-and-timing).

---

## Famous and special matrices

| Function | Call forms | Description | Notes | Transpiler |
|---|---|---|---|---|
| `magic` | `magic(n)` | Magic square (equal row, column and diagonal sums). | | Yes |
| `hilb` | `hilb(n)` | Hilbert matrix 1/(i+j−1). | | Yes |
| `invhilb` | `invhilb(n)` | Exact inverse of the Hilbert matrix. | | Yes |
| `vander` | `vander(c[, n])` | Vandermonde matrix, columns are powers of `c` (highest first). | | Yes |
| `toeplitz` | `toeplitz(c[, r])` | Toeplitz matrix (constant diagonals). | | Yes |
| `hankel` | `hankel(c[, r])` | Hankel matrix (constant anti-diagonals). | | Yes |
| `pascal` | `pascal(n[, t])` | Pascal matrix (`t = 1`: lower Cholesky factor, `t = 2`: transposed and permuted). | | Yes |
| `rosser` | `rosser()` | 8x8 Rosser eigenvalue test matrix. | | Yes |
| `wilkinson` | `wilkinson(n)` | Wilkinson eigenvalue test matrix. | | Yes |
| `hadamard` | `hadamard(n)` | Hadamard matrix (`n` = 2^k, 12·2^k, 20·2^k or 28·2^k). | | Yes |
| `compan` | `compan(p)` | Companion matrix of polynomial `p`. | | Yes |
| `commutation_matrix` | `commutation_matrix(m[, n])` | `K` with `K*vec(A) = vec(A')` for m×n `A`. | | Yes |
| `duplication_matrix` | `duplication_matrix(n)` | `D` with `D*vech(A) = vec(A)` for symmetric `A`. | | Yes |
| `gallery` | `gallery(name, args...)` | Test matrices: `cauchy chebspec chebvand chow circul clement compar condex dorr dramadah fiedler forsythe frank gcdmat gearmat grcar hanowa house invhess invol ipjfact jordbloc kahan kms krylov lauchli lehmer lesp lotkin minij moler neumann orthog parter pei poisson prolate redheff riemann ris smoke toeppd toeppen triw tridiag wilk`. | Random families (`randsvd`, `qmult`, `normaldata`, ...) and sparse storage are not supported. | No |

---

## Random numbers

The generator is a deterministic xorshift: every run starts from the same state, so it produces
the same sequence unless it is reseeded.

| Function | Call forms | Description | Notes | Transpiler |
|---|---|---|---|---|
| `rand` | `rand`, `rand(n)`, `rand(m, n)`, `rand([m n])` | Uniform on [0, 1). | | Yes |
| `randn` | `randn(...)` | Standard normal. | | Yes |
| `randp` | `randp(l, ...)` | Poisson with mean `l`. | Sequence differs from Octave. | Yes |
| `randg` | `randg(a, ...)` | Gamma with shape `a` and scale 1. | Sequence differs from Octave. | Yes |
| `rande` | `rande(...)` | Exponential with rate 1. | | Yes |
| `randi` | `randi(imax[, dims])`, `randi([lo hi][, dims])` | Uniform integers. | | Yes |
| `randperm` | `randperm(n[, m])` | Random permutation of `1..n` (first `m` entries). | | Yes |
| `rng` | `rng(seed)`, `rng('default')`, `rng('shuffle')`, `rng(seed, generator)`, `s = rng`, `rng(s)` | Seeds the shared generator (`'default'` restores the start-up state, `'shuffle'` seeds from the clock); `s = rng` returns a struct with `Type`, `Seed` and `State` that `rng(s)` restores. | Generator names `'twister'`, `'v5uniform'`, `'v5normal'`, `'v4'` are accepted; one generator is used. | No |
| Legacy seeding | `rand('seed', x)`, `rand('state', x)`, `randn('twister', x)`, `rand('seed', 'reset')`, `s = rand('seed')` | Octave legacy forms that seed the same generator (vector states are folded into one seed) or return the last seed. | | No |

Draws from other distributions (`normrnd`, `gamrnd`, `poissrnd`, ...) are listed under
[Probability distributions](#probability-distributions) and use the same generator.

---

## Reductions and statistics

Unless noted, `dim` defaults to the first non-singleton dimension. In the interpreter, `sum`,
`prod`, `mean`, `median`, `max`, `min`, `any`, `all`, `std`, `var`, `mode` and `range` also accept
`'all'` (`sum(A, 'all')`, `max(A, [], 'all')`) to reduce over every element; `'all'` does not transpile.

| Function | Call forms | Description | Notes | Transpiler |
|---|---|---|---|---|
| `sum` `prod` | `sum(x[, dim])` | Sum / product. | | Yes |
| `sumsq` | `sumsq(x)` | Sum of squares. | No `dim`. | Yes |
| `cumsum` `cumprod` | `cumsum(x[, dim])` | Cumulative sum / product. | | Yes |
| `max` `min` | `[v, i] = max(x)`, `max(x, y)`, `[v, i] = max(x, [], dim)` | Largest/smallest elements and their indices, or elementwise max of two arrays; NaN ignored. | Complex values are ordered by magnitude, then phase angle (interpreter). | Yes (real) |
| `cummax` `cummin` | `cummax(x[, dim])` | Running maximum / minimum. | Index output not supported. | Yes |
| `range` | `range(x)` | `max(x) - min(x)`. | No `dim`. | Yes |
| `mean` | `mean(x[, dim])` | Arithmetic mean. | | Yes |
| `median` | `median(x[, dim])` | Median. | | Yes |
| `mode` | `[m, f, c] = mode(x[, dim])` | Most frequent value (smallest on ties), its count, and a cell of all tied values. | | Yes (up to two outputs) |
| `std` `var` | `std(x)`, `std(x, opt, dim)` | Standard deviation / variance with n−1 normalization. | `opt` is ignored (always n−1). | Yes |
| `meansq` | `meansq(x[, dim])` | Mean of squares. | | Yes |
| `skewness` | `skewness(x[, flag[, dim]])` | Sample skewness; `flag = 0` bias-corrected. | | Yes |
| `kurtosis` | `kurtosis(x[, flag[, dim]])` | Sample kurtosis (3 for a normal distribution); `flag = 0` bias-corrected. | | Yes |
| `moment` | `moment(x, p[, type][, dim])` | p-th moment; `type` `'c'` central (default), `'r'` raw, `'a'` absolute. | | Yes (no type) |
| `quantile` | `quantile(x[, p[, dim[, method]]])` | Quantiles at probabilities `p` (default `[0 .25 .5 .75 1]`) using method 1–9 (default 5). | | Yes |
| `prctile` | `prctile(x[, p[, dim]])` | Percentiles (`p` in percent). | | Yes |
| `iqr` | `iqr(x[, dim])` | Interquartile range. | | Yes |
| `statistics` | `statistics(x[, dim])` | min, Q1, median, Q3, max, mean, std, skewness, kurtosis. | | Yes |
| `histc` | `[n, idx] = histc(x, edges[, dim])` | Counts of `x` in bins `edges(k) <= x < edges(k+1)` (last bin = equal to last edge). | | Yes |
| `cov` | `cov(x[, opt])`, `cov(x, y[, opt])` | Covariance matrix (columns are variables); `opt = 1` normalizes by n. | | Yes |
| `corr` | `corr(x[, y])` | Pearson correlation coefficients. | | Yes |
| `any` `all` | `any(x[, dim])` | 1 if any / all elements are non-zero. | | Yes |
| `trapz` | `trapz(y)`, `trapz(x, y)` | Trapezoidal integral. | Vectors only (input is flattened). | Yes |
| `cumtrapz` | `cumtrapz(y)`, `cumtrapz(x, y[, dim])` | Cumulative trapezoidal integral. | | Yes |
| `diff` | `diff(x[, n[, dim]])` | `n`-th order differences (default first order, `x(k+1) - x(k)`) along `dim`. | | Yes |
| `gradient` | `[dx, dy] = gradient(m[, hx[, hy]])` | Numerical gradient (central differences inside, one-sided at the edges). | | Yes |
| `del2` | `del2(m[, h...])` | Discrete Laplacian / 4. | | Yes |
| `center` | `center(x[, dim])` | Subtracts the mean: x − mean(x). | | Yes |
| `zscore` | `[z, mu, sigma] = zscore(x[, opt[, dim]])` | Standard scores (x − μ)/σ; `opt = 1` normalizes σ by n. | Lanes with σ = 0 are only centered. | Yes |
| `ranks` | `ranks(x[, dim])` | Ranks of the elements, ties receive their average rank. | | Yes |
| `run_count` | `run_count(x, n[, dim])` | Counts ascending (non-decreasing) runs by length 1, 2, ..., `n` along `dim` (row `n` counts runs of length ≥ `n`). | | Yes |
| `runlength` | `[count, value] = runlength(x)` | Lengths and values of runs of equal elements of a vector. | | Yes |
| `spearman` | `spearman(x[, y])` | Spearman rank correlation (Pearson correlation of the ranks). | | Yes |
| `kendall` | `kendall(x[, y])` | Kendall's τ rank correlation. | | Yes |
| `probit` `logit` `cloglog` | `logit(p)` | Link functions Φ⁻¹(p), ln(p/(1−p)), ln(−ln(1−p)). | | Yes |
| `table` | `[t, v] = table(x)`, `[t, v, w] = table(x, y)` | Frequency table of the distinct values `v` (and `w`) of `x` (and `y`). | | Yes |
| `bounds` | `[s, l] = bounds(x[, dim])` | Smallest and largest elements. | NaN ignored. | Yes |
| `mad` | `mad(x[, opt[, dim]])` | Mean absolute deviation mean(\|x − mean(x)\|), or the median absolute deviation median(\|x − median(x)\|) when `opt = 1`. | NaN ignored. | Yes |
| `histcounts` | `[n, edges, bin] = histcounts(x[, nbins \| edges][, name, value...])` | Bin counts with automatic or given edges (last bin closed), the edges and each element's bin index. Options `'BinEdges'`, `'BinLimits'`, `'BinWidth'`, `'NumBins'`, `'Normalization'` (`'count'`, `'probability'`, `'countdensity'`, `'pdf'`, `'cumcount'`, `'cdf'`). | | Yes (numeric) |
| `normalize` | `normalize(x[, dim][, method[, option]])` | Scales data: `'zscore'` (default; `'std'` or `'robust'`), `'norm'` (p-norm), `'range'` (to `[a b]`), `'center'` (`'mean'`, `'median'` or a value), `'scale'` (`'std'`, `'mad'`, `'first'` or a value); `'center'` and `'scale'` may be combined. | | Yes (numeric) |
| `rescale` | `rescale(x[, l, u][, 'InputMin', m, 'InputMax', M])` | Linearly maps the data range (or `[InputMin, InputMax]`, clipping outside it) to `[l, u]` (default `[0, 1]`). | | Yes (numeric) |

### Moving statistics

`movmean`, `movsum`, `movmedian`, `movmax`, `movmin`, `movstd`, `movvar` and `movprod` compute a
statistic over a sliding window along `dim`. The window `wlen` is a length (centered as in Octave) or `[nb na]` elements before and after.

| Function | Call forms | Description | Notes | Transpiler |
|---|---|---|---|---|
| `movmean` `movsum` `movmedian` `movmax` `movmin` `movprod` | `movmean(x, wlen[, dim][, nanflag][, 'Endpoints', e])` | Moving mean / sum / median / max / min / product. | `nanflag` `'includenan'` (default) or `'omitnan'`; `e` `'shrink'` (default, partial windows), `'discard'`, `'fill'` (NaN) or a numeric fill value. | Yes (no options) |
| `movstd` `movvar` | `movstd(x, wlen[, opt][, dim][, nanflag][, 'Endpoints', e])` | Moving standard deviation / variance; `opt = 1` normalizes by n. | As above. | Yes (no options) |

---

## Probability distributions

Every function works elementwise: matrix arguments must have equal sizes and scalars are
expanded. Invalid parameters (for example a negative scale) give NaN rather than an error.
`*pdf` returns the density (or the probability mass for discrete distributions), `*cdf` the
distribution function F(x) = P(X ≤ x), and `*inv` the quantile function F⁻¹(p). Only one output
is returned. Numeric calls transpile (`Yes`).

| Distribution | Functions | Parameters (defaults) | Notes |
|---|---|---|---|
| Beta | `betapdf(x, a, b)`, `betacdf`, `betainv`, `betarnd(a, b[, dims])` | shapes a, b > 0 | |
| Binomial | `binopdf(x, n, p)`, `binocdf`, `binoinv`, `binornd(n, p[, dims])` | trials n, success probability p | |
| Cauchy | `cauchy_pdf(x[, location, scale])`, `cauchy_cdf`, `cauchy_inv`, `cauchy_rnd(location, scale[, dims])` | location (0), scale (1) | |
| Chi-square | `chi2pdf(x, n)`, `chi2cdf`, `chi2inv`, `chi2rnd(n[, dims])` | degrees of freedom n | |
| Discrete (finite) | `discrete_pdf(x, v, p)`, `discrete_cdf`, `discrete_inv`, `discrete_rnd(v, p[, dims])` | values `v` with probabilities proportional to `p` | |
| Empirical | `empirical_pdf(x, data)`, `empirical_cdf`, `empirical_inv`, `empirical_rnd(data[, dims])` | sample `data` (uniform discrete distribution on its values) | |
| Exponential | `exppdf(x[, mu])`, `expcdf`, `expinv`, `exprnd(mu[, dims])` | mean mu (1) | Density e^(−x/μ)/μ. |
| F | `fpdf(x, m, n)`, `fcdf`, `finv`, `frnd(m, n[, dims])` | degrees of freedom m, n | |
| Gamma | `gampdf(x, a[, b])`, `gamcdf`, `gaminv`, `gamrnd(a, b[, dims])` | shape a, scale b (1) | Density x^(a−1)e^(−x/b)/(Γ(a)bᵃ). |
| Geometric | `geopdf(x, p)`, `geocdf`, `geoinv`, `geornd(p[, dims])` | success probability p | Number of failures before the first success. |
| Hypergeometric | `hygepdf(x, t, m, n)`, `hygecdf`, `hygeinv`, `hygernd(t, m, n[, dims])` | population t, marked m, draws n | |
| Laplace | `laplace_pdf(x)`, `laplace_cdf`, `laplace_inv`, `laplace_rnd(dims)` | standard (no parameters) | Density e^(−\|x\|)/2. |
| Logistic | `logistic_pdf(x)`, `logistic_cdf`, `logistic_inv`, `logistic_rnd(dims)` | standard (no parameters) | F(x) = 1/(1 + e^(−x)). |
| Lognormal | `lognpdf(x[, mu, sigma])`, `logncdf`, `logninv`, `lognrnd(mu, sigma[, dims])` | mu (0), sigma (1) of ln X | |
| Negative binomial | `nbinpdf(x, n, p)`, `nbincdf`, `nbininv`, `nbinrnd(n, p[, dims])` | successes n, probability p | Number of failures before the n-th success. |
| Normal | `normpdf(x[, mu, sigma])`, `normcdf`, `norminv`, `normrnd(mu, sigma[, dims])` | mean mu (0), standard deviation sigma (1) | Density e^(−(x−μ)²/(2σ²))/(σ√(2π)). |
| Poisson | `poisspdf(x, lambda)`, `poisscdf`, `poissinv`, `poissrnd(lambda[, dims])` | rate lambda | |
| Standard normal | `stdnormal_pdf(x)`, `stdnormal_cdf`, `stdnormal_inv`, `stdnormal_rnd(dims)` | | |
| Student t | `tpdf(x, n)`, `tcdf`, `tinv`, `trnd(n[, dims])` | degrees of freedom n | |
| Discrete uniform | `unidpdf(x, n)`, `unidcdf`, `unidinv`, `unidrnd(n[, dims])` | values 1..n | |
| Continuous uniform | `unifpdf(x[, a, b])`, `unifcdf`, `unifinv`, `unifrnd(a, b[, dims])` | interval [a (0), b (1)] | |
| Weibull | `wblpdf(x[, scale, shape])`, `wblcdf`, `wblinv`, `wblrnd(scale, shape[, dims])` | scale (1), shape (1) | Density (k/λ)(x/λ)^(k−1)e^(−(x/λ)^k). |

| Function | Call forms | Description | Notes | Transpiler |
|---|---|---|---|---|
| `kolmogorov_smirnov_cdf` | `kolmogorov_smirnov_cdf(x[, tol])` | Limiting distribution of the Kolmogorov–Smirnov statistic, K(x) = 1 + 2Σₖ(−1)^k e^(−2k²x²), summed until terms fall below `tol`. | | Yes |
| `wienrnd` | `wienrnd(t[, d[, n]])` | Simulated `d`-dimensional (default 1) Wiener process on [0, t] with `n` (default 1000) steps per unit time; column 1 holds the times, the others cumulative N(0, 1/n) increments. | | Yes |

Random draws (`*rnd`) take the distribution parameters followed by optional dimensions
(`r`, `r, c` or `[r c]`); without dimensions the result has the common size of the parameters.
They use the same deterministic generator as [`rand`](#random-numbers).

---

## Statistical tests

Each test returns the p-value first. Scripts cannot pass the Octave `alt` argument: every
p-value is two-sided. Numeric calls transpile (`Yes`).

| Function | Call forms | Description | Notes | Transpiler |
|---|---|---|---|---|
| `anova` | `[pval, f, df_b, df_w] = anova(y[, g])` | One-way analysis of variance of the columns of `y` or of `y` grouped by `g`. | | Yes |
| `bartlett_test` | `[pval, chisq, df] = bartlett_test(x1, x2, ...)` | Bartlett test for equal variances of the samples. | | Yes |
| `chisquare_test_homogeneity` | `[pval, chisq, df] = chisquare_test_homogeneity(x, y, c)` | Whether `x` and `y` come from the same distribution, using bin edges `c`. | | Yes |
| `chisquare_test_independence` | `[pval, chisq, df] = chisquare_test_independence(X)` | χ² independence test of a contingency table. | | Yes |
| `cor_test` | `[pval, stat, df] = cor_test(x, y)` | Test of zero correlation. | Pearson method only. | Yes |
| `f_test_regression` | `[pval, f, df_num, df_den] = f_test_regression(y, x, rr[, r])` | F test of the linear hypothesis `rr*b = r` (default `r = 0`) in `y = x*b + e`. | | Yes |
| `hotelling_test` | `[pval, Tsq] = hotelling_test(x, m)` | Hotelling T² test that the mean of the rows of `x` is `m`. | | Yes |
| `hotelling_test_2` | `[pval, Tsq] = hotelling_test_2(x, y)` | Two-sample Hotelling T² test of equal means. | | Yes |
| `kolmogorov_smirnov_test_2` | `[pval, ks, d] = kolmogorov_smirnov_test_2(x, y)` | Two-sample Kolmogorov–Smirnov test. | | Yes |
| `kruskal_wallis_test` | `[pval, k, df] = kruskal_wallis_test(x1, x2, ...)` | Kruskal–Wallis rank test of equal medians. | | Yes |
| `mcnemar_test` | `[pval, chisq, df] = mcnemar_test(X)` | McNemar test on a square contingency table. | | Yes |
| `prop_test_2` | `[pval, z] = prop_test_2(x1, n1, x2, n2)` | Test of equal proportions x1/n1 and x2/n2. | | Yes |
| `run_test` | `[pval, chisq] = run_test(x)` | Runs test of independence of the columns of `x` (counts of ascending runs, χ² with 6 degrees of freedom). | `pval` is the CDF value, as in Octave. | Yes |
| `sign_test` | `[pval, b, n] = sign_test(x, y)` | Sign test that `x − y` has median 0. | | Yes |
| `t_test` | `[pval, t, df] = t_test(x, m)` | One-sample t test of mean `m`. | | Yes |
| `t_test_2` | `[pval, t, df] = t_test_2(x, y)` | Two-sample t test, equal variances. | | Yes |
| `t_test_regression` | `[pval, t, df] = t_test_regression(y, x, rr[, r])` | t test of `rr*b = r` in a linear regression. | | Yes |
| `u_test` | `[pval, z] = u_test(x, y)` | Mann–Whitney U test. | | Yes |
| `var_test` | `[pval, f, df_num, df_den] = var_test(x, y)` | F test of equal variances. | | Yes |
| `welch_test` | `[pval, t, df] = welch_test(x, y)` | Welch t test, unequal variances. | | Yes |
| `wilcoxon_test` | `[pval, z] = wilcoxon_test(x, y)` | Wilcoxon signed-rank test of paired samples. | | Yes |
| `z_test` | `[pval, z] = z_test(x, m, v)` | z test of mean `m` with known variance `v`. | | Yes |
| `z_test_2` | `[pval, z] = z_test_2(x, y, v_x, v_y)` | Two-sample z test with known variances. | | Yes |
| `logistic_regression` | `[theta, beta, dev, dl, d2l, p] = logistic_regression(y, x[, print, theta, beta])` | Ordinal (proportional odds) logistic regression logit(γᵢ(x)) = θᵢ − βᵀx fitted by damped Newton–Raphson; `theta`/`beta` are optional starting values. | Printing is ignored. | Yes |

`kolmogorov_smirnov_test` (which takes a distribution name) and `manova` are not implemented.

---

## Sets

Set operations follow Octave 9. Inputs may be numeric (read in column-major order), character
strings (sets of characters, returned as strings) or cell arrays of strings, and a cellstr may be
combined with a string. NaN values are all distinct and sort last; `-0` equals `0`. Output
orientation follows Octave: `unique` keeps a row vector a row, otherwise returns a column;
`union`, `intersect` and `setxor` return a row only when both inputs are rows; `setdiff` follows
its first input; index outputs are columns. Options: `'rows'` (treat matrix rows as elements),
`'sorted'` (default) or `'stable'` (order of first appearance), `'first'`/`'last'` (which
occurrence `i` refers to; `unique` only), and `'legacy'` (pre-R2013a orientation and last
occurrences). The default numeric forms (including index outputs) transpile; string options,
character and cellstr inputs are interpreter-only.

| Function | Call forms | Description | Notes | Transpiler |
|---|---|---|---|---|
| `unique` | `[u, i, j] = unique(x[, opts...])` | Unique values with `u = x(i)` and `x = u(j)`. | `i` refers to the first occurrence by default. | Yes (numeric, no options) |
| `union` | `[c, ia, ib] = union(a, b[, opts...])` | Elements in either set; `c` combines `a(ia)` and `b(ib)`. | | Yes (numeric, no options) |
| `intersect` | `[c, ia, ib] = intersect(a, b[, opts...])` | Elements in both sets, `c = a(ia) = b(ib)`. | | Yes (numeric, no options) |
| `setdiff` | `[c, ia] = setdiff(a, b[, opts...])` | Elements of `a` not in `b`, `c = a(ia)`. | | Yes (numeric, no options) |
| `setxor` | `[c, ia, ib] = setxor(a, b[, opts...])` | Elements in exactly one set. | | Yes (numeric, no options) |
| `ismember` | `[tf, loc] = ismember(a, s[, 'rows'])` | Membership test and index of the match in `s` (0 if absent). | A string `a` against a cellstr `s` tests the whole string. | Yes (numeric, no options) |
| `powerset` | `p = powerset(a[, 'rows'])` | Cell array of all subsets of the unique elements of `a` (starting with the empty set). | Numeric or character sets; cellstr input is not supported. | No |
| `uniquetol` | `[u, i, j] = uniquetol(x[, tol][, 'ByRows', tf][, 'DataScale', d][, 'OutputAllIndices', tf])` | Unique values within tolerance `tol` (default `1e-12`, relative to `max(abs(x))` unless `DataScale` is given). | With `OutputAllIndices` `i` is a cell of index vectors. | No |

---

## Linear algebra and factorizations

| Function | Call forms | Description | Notes | Transpiler |
|---|---|---|---|---|
| `det` | `det(A)` | Determinant. | Complex supported in interpreter. | Yes |
| `inv` | `inv(A)` | Matrix inverse. | Complex supported in interpreter. | Yes |
| `trace` | `trace(A)` | Sum of the diagonal. | | Yes |
| `norm` | `norm(x[, p])` | Vector or matrix norm (2-norm by default). | | Yes |
| `dot` | `dot(a, b[, dim])` | Inner product Σ conj(aₖ)bₖ of vectors, or along `dim` of matrices. | | Yes (real) |
| `cross` | `cross(a, b)` | Cross product of 3-element vectors. | | Yes |
| `kron` | `kron(A, B)` | Kronecker product. | Two arguments. | Yes |
| `rank` | `rank(A[, tol])` | Numerical rank from singular values. | | No (runtime) |
| `rcond` | `rcond(A)` | Reciprocal condition number estimate (1-norm). | | Yes |
| `cond` | `cond(A)` | 2-norm condition number σ_max/σ_min. | No `p` argument. | No (runtime) |
| `pinv` | `pinv(A[, tol])` | Moore–Penrose pseudoinverse. | | No (runtime) |
| `null` `orth` | `null(A)` | Orthonormal basis of the null space / range. | | No (runtime) |
| `linsolve` | `[x, r] = linsolve(A, B[, opts])` | Solves `A*x = B`; `opts` fields `TRANSA`, `LT`, `UT` are honoured, `r` is the reciprocal condition number. | `UHESS`, `SYM`, `POSDEF`, `RECT` use the general solver. | Yes (no `opts`) |
| `eig` | `lambda = eig(A)`, `[V, D] = eig(A)` | Eigenvalues / eigenvectors (`A*V = V*D`); complex results for non-symmetric matrices. | No generalized problem. | No (runtime) |
| `lu` | `Y = lu(A)`, `[L, U] = lu(A)`, `[L, U, P] = lu(A)` | LU factorization with partial pivoting (`P*A = L*U`; two outputs give permuted `L`). | | No (runtime) |
| `qr` | `R = qr(A)`, `[Q, R] = qr(A[, 0])` | QR factorization; a second argument selects the economy size. | | No (runtime) |
| `chol` | `R = chol(A)`, `[R, p] = chol(A)` | Cholesky factor `R'*R = A`; `p > 0` reports failure instead of erroring. | | No (runtime) |
| `svd` | `s = svd(A)`, `[U, S, V] = svd(A[, 'econ'])` | Singular value decomposition `A = U*S*V'`. | Any second argument selects economy size. | No (runtime) |
| `hess` | `[P, H] = hess(A)` | Hessenberg decomposition `A = P*H*P'`. | | Yes |
| `schur` | `[U, T] = schur(A[, opt])` | Schur decomposition `A = U*T*U'`; `opt` `"real"` or `"complex"`. | No eigenvalue ordering (`"a"`, `"d"`); signs or phases of columns may differ from Octave. | Yes (real) |
| `balance` | `[DD, AA] = balance(A[, opt])`, `[S, P, AA] = balance(A[, opt])` | Balancing by permutation and scaling, `AA = DD\A*DD`; `opt` `"noperm"`/`"S"` or `"noscal"`/`"P"`. | No generalized (`A`, `B`) form. | Yes (real) |
| `rref` | `[R, k] = rref(A[, tol])` | Reduced row echelon form and pivot columns. | | Yes |
| `sylvester` | `sylvester(A, B, C)` | Solves `A*X + X*B = C`. | | Yes |
| `givens` | `G = givens(x, y)`, `[c, s] = givens(x, y)` | 2x2 rotation with `G*[x; y] = [*; 0]`. | | Yes |
| `planerot` | `[G, y] = planerot(x)` | Givens rotation zeroing `x(2)`. | | Yes |
| `housh` | `[v, beta, zer] = housh(x, j, z)` | Householder reflection vector. | | Yes |
| `mgorth` | `[y, h] = mgorth(x, v)` | Modified Gram–Schmidt orthogonalization of `x` against the columns of `v`. | | Yes |
| `cholinv` | `cholinv(A)` | Inverse of a positive definite matrix via Cholesky. | | Yes |
| `chol2inv` | `chol2inv(R)` | Inverse of `R'*R` from a Cholesky factor. | | Yes |
| `subspace` | `subspace(A, B)` | Angle between the column spaces of `A` and `B`. | | Yes |
| `condeig` | `c = condeig(A)`, `[V, lambda, c] = condeig(A)` | Condition numbers of eigenvalues. | Real eigenvalues only. | Yes |
| `cholupdate` | `[R1, err] = cholupdate(R, x[, op])` | Cholesky factor of `R'*R ± x*x'` (`op` `"+"` or `"-"`). | | Yes (real, no `op`) |
| `cholinsert` `choldelete` `cholshift` | `[R1, err] = cholinsert(R, j, x)`, `choldelete(R, j)`, `cholshift(R, i, j)` | Cholesky factor after inserting, deleting or moving a row and column. | | Yes (real) |
| `qrupdate` | `[Q1, R1] = qrupdate(Q, R, u, v)` | QR factorization of `Q*R + u*v'`. | | Yes (real) |
| `qrinsert` `qrdelete` | `[Q1, R1] = qrinsert(Q, R, j, x[, orient])`, `qrdelete(Q, R, j[, orient])` | QR factorization after inserting or deleting a column (`"col"`) or row (`"row"`). | Row forms need a full factorization. | Yes (real, no `orient`) |
| `qrshift` | `[Q1, R1] = qrshift(Q, R, i, j)` | QR factorization after moving column `i` to `j`. | | Yes (real) |
| `luupdate` | `[L, U] = luupdate(L, U, x, y)`, `[L, U, P] = luupdate(L, U, P, x, y)` | LU factorization of `L*U + x*y.'`. | | Yes (real) |
| `qzhess` | `[aa, bb, q, z] = qzhess(A, B)` | Hessenberg-triangular form `aa = q*A*z`, `bb = q*B*z`. | | Yes (real) |
| `rsf2csf` | `[U, T] = rsf2csf(UR, TR)` | Converts a real Schur form to a complex one. | | No |
| `krylov` | `[u, h, nu] = krylov(A, V, k[, eps1[, pflg]])` | Orthonormal basis of a block Krylov subspace. | | Yes (real) |
| `matrix_type` | `matrix_type(A[, type, ...])` | Classifies a matrix (`"full"`, `"upper"`, `"positive definite"`, ...). | Setting forms return `A` unchanged. | No |
| `svd_driver` | `svd_driver([name])` | Queries or sets the driver name. | No effect on results. | No |

---

## Sparse matrices

Rustmatic has no sparse storage. The sparse API is implemented on ordinary dense matrices so
that Octave code runs: every function returns a full matrix, `issparse` always returns 0, and
`nnz`/`nzmax` count non-zero elements. Algorithms (orderings, estimators, Krylov solvers,
incomplete factorizations) follow Octave's sparse semantics but work on the dense data, so
memory use is O(m·n). Numeric calls transpile; function-handle arguments and string options do
not.

| Function | Call forms | Description | Notes | Transpiler |
|---|---|---|---|---|
| `sparse` | `sparse(A)`, `sparse(m, n)`, `sparse(i, j, sv[, m, n[, 'unique']])` | Builds a matrix with `S(i(k), j(k)) = sv(k)` from 1-based triplets (scalars expand); duplicate entries are summed, `'unique'` keeps the last. | Full result. | Yes (no option) |
| `full` | `full(S)` | Identity (already full). | | Yes |
| `spalloc` | `spalloc(m, n[, nz])` | `zeros(m, n)`. | | Yes |
| `speye` | `speye(n)`, `speye(m, n)` | Identity matrix. | | Yes |
| `spones` | `spones(S)` | 1 at every non-zero position. | | Yes |
| `spdiags` | `[B, d] = spdiags(A)`, `B = spdiags(A, d)`, `spdiags(B, d, A)`, `spdiags(B, d, m, n)` | Extracts all non-zero diagonals or the diagonals `d`, replaces diagonals of `A`, or builds an m×n matrix from the columns of `B`. | | Yes |
| `sprand` `sprandn` | `sprand(m, n, density)`, `sprand(S)` | Random matrix with about `density·m·n` uniform (normal) non-zeros, or with the pattern of `S`. | | Yes |
| `sprandsym` | `sprandsym(n, density)`, `sprandsym(S)` | Random symmetric matrix. | | Yes |
| `spconvert` | `spconvert(M)` | Matrix from `[i j v]` rows, summing duplicates; a row with value 0 can fix the size. | | Yes |
| `issparse` | `issparse(S)` | Always 0. | | Yes |
| `nzmax` | `nzmax(S)` | Number of non-zeros (same as `nnz`). | | Yes |
| `spstats` | `[count, mean, var] = spstats(S)` | Column count, mean and variance of the non-zero entries. | | Yes |
| `etree` | `[p, q] = etree(S[, typ])` | Elimination tree of `S` (`'sym'`, default) or `S'*S` (`'col'`) and a postorder `q`. | | Yes (no typ) |
| `treelayout` | `[x, y, h, s] = treelayout(parent)` | Node coordinates, height and top-chain length of a tree. | Only the identity permutation is accepted. | Yes |
| `colperm` | `colperm(S)` | Columns ordered by increasing non-zero count. | | Yes |
| `symrcm` | `symrcm(S)` | Reverse Cuthill–McKee ordering (bandwidth reduction). | | Yes |
| `amd` `symamd` `csymamd` | `p = amd(S)`, `csymamd(S, knobs, cmember)` | Fill-reducing symmetric orderings of `A + A'` by greedy minimum degree (`csymamd` orders lower-numbered constraint sets `cmember` first). | Exact minimum-degree heuristic, so permutations may differ from Octave's; `knobs` ignored. | Yes |
| `colamd` `ccolamd` | `p = colamd(S)`, `ccolamd(S, knobs, cmember)` | Fill-reducing column orderings by minimum degree on the pattern of `S'*S`. | As for `amd`. | Yes |
| `dmperm` | `p = dmperm(S)` | Maximum matching: `p(j)` is the row matched to column `j` (0 if unmatched). | One output only (no block decomposition). | Yes |
| `sprank` | `sprank(S)` | Structural rank (size of a maximum matching). | | Yes |
| `symbfact` | `[count, h, parent, post, R] = symbfact(S[, typ])` | Symbolic Cholesky analysis: row counts, tree height, elimination tree, postorder and the pattern of `R`. | | Yes (no typ) |
| `spaugment` | `spaugment(A[, c])` | Augmented system matrix `[c*I, A; A', 0]` for least squares. | | Yes |
| `normest` | `[n, iter] = normest(A[, tol])` | Estimate of the 2-norm (largest singular value) by power iteration on `A'A` until successive estimates agree to `tol` (default `1e-6`). | | Yes |
| `normest1` | `[c, v, w, iter] = normest1(A[, t])` | 1-norm ‖A‖₁ (maximum absolute column sum), with the unit vector `v` selecting the maximizing column and `w = A*v`. | Computed exactly from the dense data; matrix argument only (no function handle). | Yes |
| `condest` | `[c, v] = condest(A)` | 1-norm condition number `‖A‖₁‖A⁻¹‖₁` (`Inf` if singular) and a vector `v` with ‖Av‖₁ = ‖A‖₁/c. | Computed exactly from the dense inverse. | Yes |
| `eigs` | `d = eigs(A[, k[, sigma]])`, `[V, D, flag] = eigs(...)` | `k` (default 6) eigenvalues of largest magnitude, or by `sigma` (`'lm'`, `'sm'`, `'la'`, `'sa'`, `'be'`, `'lr'`, `'sr'`, or a numeric shift). | Computed from the full eigendecomposition; generalized problems `eigs(A, B, ...)` are unsupported. | Yes (numeric) |
| `svds` | `s = svds(A[, k[, sigma]])`, `[U, S, V, flag] = svds(...)` | `k` (default 6) largest singular values (or `'L'`, `'S'`, numeric `sigma`). | | Yes (numeric) |
| `pcg` | `[x, flag, relres, iter, resvec] = pcg(A, b[, tol, maxit, M1, M2, x0])` | Preconditioned conjugate gradients for symmetric positive definite `A`. | Default `tol = 1e-6`, `maxit = min(n, 20)`; `flag` 0 converged, 1 iteration limit, 2 singular preconditioner, 3 stagnation, 4 breakdown. | Yes (matrices) |
| `pcr` | `[x, flag, relres, iter, resvec] = pcr(A, b[, tol, maxit, M, x0])` | Preconditioned conjugate residuals for symmetric `A`. | | Yes (matrices) |
| `gmres` | `[x, flag, relres, iter, resvec] = gmres(A, b[, restart, tol, maxit, M1, M2, x0])` | Restarted GMRES with left preconditioning; `iter` is `[outer, inner]`. | Default `restart = n`, `maxit = min(n/restart, 10)`. | Yes (matrices) |
| `bicg` `bicgstab` `cgs` `qmr` `tfqmr` | `[x, flag, relres, iter, resvec] = bicgstab(A, b[, tol, maxit, M1, M2, x0])` | Biconjugate gradients (and stabilized), conjugate gradients squared, quasi-minimal residual, transpose-free QMR. | | Yes (matrices) |
| `ichol` | `L = ichol(A)` | Zero-fill incomplete Cholesky factor, `L*L' ≈ A` on the pattern of `tril(A)`. | No options struct. | Yes |
| `ilu` | `W = ilu(A)`, `[L, U] = ilu(A)`, `[L, U, P] = ilu(A)` | Zero-fill incomplete LU (ILU(0)); one output returns `L + U − I`. | No options struct. | Yes |

In the interpreter, `pcg`, `pcr`, `gmres`, `bicgstab`, `cgs` and `tfqmr` also accept function
handles for `A` (returning `A*x`) and for the preconditioners (returning `M\x`); `bicg` and
`qmr` need explicit matrices.

---

## Matrix functions

| Function | Call forms | Description | Notes | Transpiler |
|---|---|---|---|---|
| `expm` | `expm(A)` | Matrix exponential e^A. | | No (runtime) |
| `sqrtm` | `sqrtm(A)` | Principal square root `X*X = A`. | Error for negative real eigenvalues. | Yes |
| `logm` | `logm(A)` | Principal logarithm, `expm(logm(A)) = A`. | Error for negative real eigenvalues. | Yes |
| `^` | `A^p` | Matrix power: integer powers by repeated multiplication/inversion, other exponents via eigendecomposition. | | Yes (real) |
| `blkmm` | `blkmm(A, B)` | Matrix product. | Single page only (no N-D arrays). | Yes (real) |

---

## Polynomials and interpolation

Polynomials are row vectors of coefficients, highest power first.

| Function | Call forms | Description | Notes | Transpiler |
|---|---|---|---|---|
| `polyval` | `polyval(p, x)` | Evaluates p(x) elementwise. | No `S`/`mu` arguments. | Yes |
| `polyvalm` | `polyvalm(p, A)` | Evaluates p(A) as a matrix polynomial. | | Yes |
| `polyfit` | `p = polyfit(x, y, n)` | Least-squares polynomial of degree `n`. | One output. | Yes |
| `polyder` | `polyder(p)`, `polyder(a, b)`, `[q, d] = polyder(b, a)` | Derivative; of a product; of a quotient `b/a` (numerator `q`, denominator `d`). | | Yes |
| `polyint` | `polyint(p[, k])` | Integral with constant `k` (default 0). | | Yes |
| `conv` | `conv(a, b[, shape])` | Polynomial product / convolution; `shape` `'full'` (default), `'same'` or `'valid'`. | | Yes |
| `deconv` | `[b, r] = deconv(y, a)` | Polynomial division `y = conv(a, b) + r`. | | Yes |
| `polyreduce` | `polyreduce(p)` | Removes leading zeros. | | Yes |
| `polyout` | `polyout(c[, x])` | Prints a polynomial, or returns it as text. | | No |
| `polyaffine` | `polyaffine(p, [mu1 mu2])` | Coefficients of `p((x - mu1)/mu2)`. | | Yes |
| `interp1` | `interp1(x, y, xi[, method][, extrap])`, `interp1(y, xi)` | Interpolation; `y` may be a matrix with one row per sample (columns interpolated). `interp1(y, xi)` uses `x = 1:n`. Methods `'linear'` (default), `'nearest'`, `'previous'`, `'next'`, `'pchip'`, `'cubic'`, `'spline'`. Points outside `[min(x), max(x)]` give NaN, the value `extrap`, or are extrapolated with `'extrap'`. | | Yes (no method strings) |
| `roots` | `r = roots(p)` | Roots of p(x) = 0 as the eigenvalues of the companion matrix; trailing zero coefficients give roots at 0. | Returns complex roots when needed (e.g. `roots([1 0 1])` is ±i). | Dynamic backend |
| `polyeig` | `z = polyeig(C0, C1, ..., Cl)`, `[V, z] = polyeig(...)` | Solves the polynomial eigenvalue problem (C0 + C1·λ + … + Cl·λˡ)v = 0 through the companion linearization; `z` are the (complex) eigenvalues and `V` the eigenvectors as columns. | Eigenvectors are scaled so their largest-magnitude entry is 1; a singular `Cl` gives `Inf` eigenvalues. | No |
| `poly` | `poly(A)`, `poly(r)` | Characteristic polynomial det(xI − A) of a square matrix, or the monic polynomial ∏(x − rⱼ) with roots `r`. | Complex-conjugate root pairs give a real polynomial (`poly([1+2i 1-2i])` is `[1 -2 5]`). | Yes (real) |
| `mpoles` | `[m, idx] = mpoles(p[, tol[, reorder]])` | Multiplicity of each pole: poles within relative distance `tol` (default 0.001) form one group; `p(idx)` lists groups contiguously. | `reorder` (default true) sorts by descending magnitude. | Yes |
| `polygcd` | `polygcd(b, a[, tol])` | Greatest common divisor of two polynomials (Euclid's algorithm, default `tol = sqrt(eps)`). | | Yes |
| `residue` | `[r, p, k, e] = residue(b, a)`, `[b, a] = residue(r, p, k[, e])` | Partial-fraction expansion b(x)/a(x) = Σ rⱼ/(x − pⱼ)^eⱼ + k(x), or its inverse. | Real poles and residues only. | Yes |
| `conv2` | `conv2(A, B[, shape])`, `conv2(v1, v2, M[, shape])` | 2-D convolution C(i, j) = Σ A(k, l) B(i−k+1, j−l+1), or separable convolution of the columns of `M` with `v1` and the rows with `v2`; `shape` `'full'` (default), `'same'` or `'valid'`. | | Yes (real, no `shape`) |
| `convn` | `convn(A, B[, shape])` | N-D convolution restricted to 2-D matrices. | | Yes (real, no `shape`) |
| `padecoef` | `[num, den] = padecoef(T[, N])` | Coefficients of the order-`N` (default 1) Padé approximation of the time delay e^(−sT). | | Yes |
| `interpft` | `interpft(x, n[, dim])` | Resamples `x` to `n` points by zero-padding its Fourier transform (periodic trigonometric interpolation). | | Yes |
| `spline` | `yi = spline(x, y, xi)`, `pp = spline(x, y)` | Cubic spline with not-a-knot end conditions (third derivative continuous at `x(2)` and `x(n−1)`); with `n + 2` values in `y` the first and last are end slopes (complete spline). `y` may have one series per row. | The `pp` form is interpreter-only. | Yes (3 arguments) |
| `pchip` | `yi = pchip(x, y, xi)`, `pp = pchip(x, y)` | Shape-preserving piecewise cubic Hermite interpolation (Fritsch–Carlson slopes; monotone data stay monotone). | The `pp` form is interpreter-only. | Yes (3 arguments) |
| `interp2` | `interp2(Z[, n])`, `interp2(Z, XI, YI)`, `interp2(X, Y, Z, XI, YI[, method[, extrap]])` | Interpolation on a rectangular grid with `method` `'nearest'`, `'linear'` (default), `'pchip'`, `'cubic'` or `'spline'`. `interp2(Z, n)` refines the grid `n` times; vectors `XI`, `YI` of different sizes are expanded with `meshgrid`. | NaN outside the grid (Octave: NA) unless `extrap` is given; `'cubic'` differs from Octave on non-uniform grids. | Yes (no strings) |

### Piecewise polynomials

In the interpreter a piecewise polynomial is a struct with fields `form` (`'pp'`), `breaks`,
`coefs`, `pieces`, `order`, `dim` and `orient` (`'first'`). Piece `i` covers
`[breaks(i), breaks(i+1)]` and evaluates Σⱼ coefs(i, j)(x − breaks(i))^(order−j). These functions
are interpreter-only.

| Function | Call forms | Description | Notes | Transpiler |
|---|---|---|---|---|
| `mkpp` | `pp = mkpp(breaks, coefs[, d])` | Builds a pp with `numel(breaks) − 1` pieces; `coefs` is reshaped to `(d·pieces) x order`. | | No |
| `unmkpp` | `[x, P, n, k, d] = unmkpp(pp)` | Breaks, coefficients, pieces, order and dimension. | | No |
| `ppval` | `ppval(pp, xi)` | Evaluates the pp at `xi`; the end pieces extrapolate. | | No |
| `ppder` | `ppder(pp[, m])` | `m`-th derivative (default 1). | | No |
| `ppint` | `ppint(pp[, c])` | Antiderivative F with F(breaks(1)) = `c` (default 0), continuous across breaks. | | No |
| `ppjumps` | `ppjumps(pp)` | Jumps of the pp and its derivatives at interior breaks. | | No |
| `splinefit` | `pp = splinefit(x, y, breaks[, "order", n][, "periodic", tf])` | Least-squares spline; `breaks` may be the number of pieces. | `"robust"`, `"beta"` and `"constraints"` are not supported. | No |

---

## Signal processing

| Function | Call forms | Description | Notes | Transpiler |
|---|---|---|---|---|
| `fft` | `fft(x[, n])` | Discrete Fourier transform X(k) = Σ x(j) e^(−2πi(j−1)(k−1)/n), zero-padded/truncated to `n`. | Along the first non-singleton dimension; complex result. | No |
| `ifft` | `ifft(x[, n])` | Inverse DFT. | Complex result (narrows to real when imaginary parts are 0). | No |
| `fftshift` `ifftshift` | `fftshift(x)` | Moves the zero-frequency term to the centre / back. | | Yes |
| `fftfreq` | `fftfreq(n, fs)` | Frequencies of the `n` FFT bins at sample rate `fs` (negative half last). | | Yes |
| `rfftfreq` | `rfftfreq(n, fs)` | Non-negative frequencies `0 .. fs/2`. | | Yes |
| `timevec` | `timevec(n, fs)` | `(0:n-1)/fs`. | | Yes |
| `fft2` `ifft2` | `fft2(A[, m, n])` | 2-D Fourier transform and its inverse, zero-padded/truncated to `m`×`n`. | | No |
| `fftn` `ifftn` | `fftn(A[, size])` | N-D transform, for 2-D input only. | | No |
| `fftconv` | `fftconv(x, y[, n])` | Convolution of two vectors. | | Yes (real) |
| `fftfilt` | `fftfilt(b, x[, n])` | FIR filtering of a vector or each column. | | Yes (real) |
| `filter` | `[y, sf] = filter(b, a, x[, si[, dim]])` | IIR/FIR filter a(1)y(n) = Σ b(k)x(n−k+1) − Σ a(k)y(n−k+1) with initial and final states. | Complex `a` is rejected. | Yes (real) |
| `filter2` | `filter2(b, x[, shape])` | 2-D FIR filter; `shape` `"same"` (default), `"full"` or `"valid"`. | | Yes (real, no `shape`) |
| `freqz` | `[h, w] = freqz(b[, a[, n[, "whole"[, fs]]]])` | Frequency response. | Plotting without outputs is not supported. | No |
| `detrend` | `detrend(x[, p])` | Removes a polynomial trend of order `p` (default 1), `"constant"` or `"linear"`. | | Yes (no strings) |
| `periodogram` | `[Pxx, w] = periodogram(x[, win[, nfft[, fs]]][, range])` | Power spectral density estimate. | Plotting without outputs is not supported. | Yes (real, no strings) |
| `stft` | `[y, c] = stft(x[, win_size[, inc[, num_coef[, win_type]]]])` | Short-time Fourier transform. | | No |
| `synthesis` | `synthesis(y, c)` | Rebuilds a signal from `stft` output. | | Yes (real) |
| `spectral_adf` `spectral_xdf` | `spectral_adf(c[, win[, b]])` | Spectral density from autocovariances / from data. | Real input. | Yes (no strings) |
| `sinetone` | `sinetone(freq[, rate[, sec[, ampl]]])` | Sampled sine tones, one per column. | | Yes |
| `sinewave` | `sinewave(m[, n[, d]])` | `m` samples of a sine with period `n` and offset `d`. | | Yes |
| `spencer` | `spencer(x)` | Spencer's 15-point moving average. | | Yes |
| `autoreg_matrix` | `autoreg_matrix(y, k)` | Matrix of ones and the first `k` lags of `y`. | | Yes |
| `durbinlevinson` | `[phi, v] = durbinlevinson(c[, oldphi, oldv])` | Durbin–Levinson recursion. | | Yes |
| `yulewalker` | `[a, v] = yulewalker(c)` | AR coefficients and noise variance from autocovariances. | | Yes |
| `fractdiff` | `fractdiff(x, d)` | Fractional differences (1−L)^d x. | | Yes |
| `hurst` | `hurst(x)` | Hurst exponent estimate. | | Yes |
| `arch_fit` | `[a, b] = arch_fit(y, x, p[, iter[, gamma[, a0, b0]]])` | Regression with ARCH errors, by scoring iterations. | Follows Octave 8.4 results; long runs may be sensitive to rounding. | Yes |
| `arch_test` | `[pval, lm] = arch_test(y, x, p)` | Lagrange multiplier test for ARCH errors. | Octave 8.4 needs the statistics package for this function. | Yes |
| `arma_rnd` | `arma_rnd(a, b, v, t[, n])` | Simulates `t` samples of an ARMA process. | Sequence differs from Octave. | Yes |
| `unwrap` | `unwrap(x[, tol[, dim]])` | Removes phase jumps larger than `tol` (default π). | | Yes |
| `sinc` | `sinc(x)` | sin(πx)/(πx), 1 at 0. | | Yes |
| `bartlett` `blackman` `hamming` `hanning` | `hamming(n[, opt])` | Window functions as columns; `opt` `"symmetric"` (default) or `"periodic"`. | `bartlett` takes no option. | Yes (no strings) |

---

## Geometry and coordinates

| Function | Call forms | Description | Notes | Transpiler |
|---|---|---|---|---|
| `cart2pol` | `[theta, r[, z]] = cart2pol(x, y[, z])`, `cart2pol(P)` | Cartesian → polar/cylindrical. | | Yes |
| `pol2cart` | `[x, y[, z]] = pol2cart(theta, r[, z])` | Polar/cylindrical → Cartesian. | | Yes |
| `cart2sph` | `[theta, phi, r] = cart2sph(x, y, z)` | Cartesian → spherical (azimuth, elevation, radius). | | Yes |
| `sph2cart` | `[x, y, z] = sph2cart(theta, phi, r)` | Spherical → Cartesian. | | Yes |
| `divergence` | `divergence([x, y, ]fx, fy)` | Divergence of a 2-D vector field. | No 3-D form. | Yes |
| `curl` | `[cz, v] = curl([x, y, ]fx, fy)` | Curl and angular velocity of a 2-D field; one output returns `v`. | No 3-D form. | Yes |
| `polyarea` | `polyarea(x, y[, dim])` | Area of a polygon (shoelace formula). | | Yes |
| `rectint` | `rectint(a, b)` | Intersection areas of rectangles `[x y w h]`. | | Yes |

### Computational geometry

Planar (2-D) algorithms built on exact adaptive orientation and in-circle predicates, so
degenerate input (collinear or cocircular points, duplicates) is handled robustly. The `n`
variants accept only N x 2 point sets. Numeric calls transpile.

| Function | Call forms | Description | Notes | Transpiler |
|---|---|---|---|---|
| `convhull` | `[H, v] = convhull(x, y)`, `convhull(P)` | Indices of the convex hull vertices as a closed counter-clockwise loop starting at the lexicographically smallest point (first index repeated), and the enclosed area `v`. | Points inside hull edges are omitted; all-collinear input is an error. | Yes |
| `convhulln` | `[H, v] = convhulln(P)` | Hull edges as rows of index pairs, and the area. | 2-D only. | Yes |
| `delaunay` | `T = delaunay(x, y)`, `delaunay(P)` | Delaunay triangulation: rows of vertex indices whose circumcircles contain no other point. | | Yes |
| `delaunayn` | `T = delaunayn(P)` | Same for an N x 2 point matrix. | 2-D only (`delaunayn: only 2-D point sets ...`). | Yes |
| `voronoi` | `[vx, vy] = voronoi(x, y)` | Voronoi edges (dual of the Delaunay triangulation) as 2-row matrices of segment end points; unbounded edges are clipped far outside the data. | No plotting form. | Yes |
| `tsearch` | `idx = tsearch(x, y, T, xi, yi)` | Index of the triangle of `T` containing each query point (NaN outside). | | Yes |
| `tsearchn` | `[idx, p] = tsearchn(X, T, XI)` | Enclosing triangle and barycentric coordinates `p`. | 2-D only. | Yes |
| `dsearch` | `idx = dsearch(x, y, T, xi, yi[, s])` | Index of the nearest data point to each query point. | `T` and `s` are accepted and ignored. | Yes |
| `dsearchn` | `[idx, d] = dsearchn(X[, T], XI[, outval])` | Nearest data point and its distance; with `outval`, 2-D query points outside every triangle of `T` get `outval` as index and distance. | 2-D only. | Yes |
| `griddata` | `ZI = griddata(x, y, z, xi, yi[, method])`, `[XI, YI, ZI] = griddata(...)` | Interpolates scattered data at `(xi, yi)` (vectors of different orientation are expanded with `meshgrid`); `method` `'linear'` (default, barycentric on the Delaunay triangulation) or `'nearest'`. NaN outside the convex hull (both methods); values at duplicated data points are averaged. | `'cubic'`/`'v4'` unsupported. | Yes (no method) |
| `inpolygon` | `[in, on] = inpolygon(x, y, xv, yv)` | 1 where the point is inside or on the polygon (`xv`, `yv`), and 1 where it lies on the boundary. | | Yes |

---

## Quadrature, optimization and ODEs

All functions take function handles (or function names) and are interpreter-only. The
optimizers accept an `optimset` struct (`TolX`, `TolFun`, `MaxIter`, `MaxFunEvals`; other
fields such as `Display` are ignored) and the ODE solvers an `odeset` struct (`RelTol`,
`AbsTol` scalar or per component, `InitialStep`, `MaxStep`, `Refine`). Functions marked *vectorized* call the integrand
with a row vector of points, so use elementwise operators (`.*`, `./`, `.^`).

| Function | Call forms | Description | Notes | Transpiler |
|---|---|---|---|---|
| `quad` | `[q, ier, nfev, err] = quad(f, a, b[, tol])` | Adaptive integral ∫ₐᵇ f(x) dx; `tol` is absolute or `[abstol reltol]`. | Scalar calls. | No |
| `quadv` | `[q, nfev] = quadv(f, a, b[, tol])` | Adaptive Simpson; `f` may return a matrix (integrated elementwise). | Scalar calls. | No |
| `quadl` | `[q, nfev] = quadl(f, a, b[, tol])` | Adaptive Gauss–Lobatto. | Vectorized. | No |
| `quadgk` | `[q, err] = quadgk(f, a, b[, 'AbsTol', t][, 'RelTol', t][, 'Waypoints', w])` | Adaptive Gauss–Kronrod, handles infinite limits and endpoint singularities. | Vectorized. | No |
| `quadcc` | `[q, err, npoints] = quadcc(f, a, b[, tol[, sing]])` | Adaptive Clenshaw–Curtis quadrature with infinite limits and known singularities `sing`. | Vectorized. Divergent integrals give ±Inf with a warning. | No |
| `quad_options` | `quad_options([opt[, val]])` | Shows, queries or sets the default `quad` tolerances. | | No |
| `integral` | `q = integral(f, a, b[, options])` | Same options as `quadgk`. | Vectorized. | No |
| `dblquad` | `dblquad(f, xa, xb, ya, yb[, tol])` | Double integral ∫∫ f(x, y) dx dy over a rectangle. | Vectorized in `x`. | No |
| `integral2` | `integral2(f, xa, xb, ya, yb[, 'AbsTol', t, 'RelTol', t])` | Double integral. | Constant `y` limits only. | No |
| `triplequad` | `triplequad(f, xa, xb, ya, yb, za, zb[, tol])` | Triple integral over a box. | Vectorized in `x`. | No |
| `fzero` | `[x, fval, info, output] = fzero(f, x0[, opts])`, `fzero(f, [a b][, opts])` | Root of a scalar function from a starting point or a sign-changing bracket. | `output` has `iterations`, `funcCount`, `algorithm`, `bracketx`, `brackety`. | No |
| `fminbnd` | `[x, fval, info, output] = fminbnd(f, a, b[, opts])` | Minimum of a scalar function on `[a, b]` (golden section/parabolic). | `output` has `iterations`, `funcCount`, `algorithm`. | No |
| `fminsearch` | `[x, fval, info, output] = fminsearch(f, x0[, opts])` | Nelder–Mead minimization of f(x) over vectors. | `output` has `iterations`, `funcCount`, `algorithm`. | No |
| `fminunc` | `[x, fval, info, output] = fminunc(f, x0[, opts])` | Quasi-Newton (BFGS) minimization with finite-difference gradients. | `output` has `iterations`, `successful`, `funcCount`. | No |
| `fsolve` | `[x, fval, info, output] = fsolve(f, x0[, opts])` | Solves the system f(x) = 0 (Newton/Levenberg–Marquardt). | `output` has `iterations`, `successful`, `funcCount`. | No |
| `lsqnonneg` | `[x, resnorm, residual] = lsqnonneg(C, d)` | Non-negative least squares min ‖Cx − d‖ subject to x ≥ 0. | `x0` argument ignored. | No |
| `ode45` | `[t, y] = ode45(f, tspan, y0[, opts])` | Dormand–Prince RK4(5) adaptive solver for y′ = f(t, y); `tspan` `[t0 tf]` or output times. | Two outputs required; `Refine` (default 4) adds interpolated points per step when `tspan` has two elements. | No |
| `ode23` | `[t, y] = ode23(f, tspan, y0[, opts])` | Bogacki–Shampine RK2(3) solver. | Same as `ode45` (default `Refine` 1). | No |

---

## Mathematical programming

Linear, quadratic and nonlinear programming and linear least squares. The numeric functions are
implemented in the core and transpile; `sqp` takes function handles and is interpreter-only.

| Function | Call forms | Description | Notes | Transpiler |
|---|---|---|---|---|
| `glpk` | `[xopt, fmin, errnum] = glpk(c, A, b[, lb, ub[, ctype, vartype, sense[, param]]])` | Linear program min (or max, `sense = -1`) cᵀx subject to rows of `A x` (`ctype` per row: `'U'` ≤, `'L'` ≥, `'S'` =, `'F'` free, `'D'` double-bounded) and `lb ≤ x ≤ ub` (default `lb = 0`); `vartype` `'C'` continuous or `'I'` integer. | Dense simplex with branch and bound for integer variables; `param` is ignored; no `extra` output. String arguments are not transpilable. | Yes (numeric) |
| `qp` | `[x, obj, info, lambda] = qp(x0, H[, q[, A, b[, lb, ub[, A_lb, A_in, A_ub]]]])` | Quadratic program min ½xᵀHx + qᵀx subject to `A x = b`, `lb ≤ x ≤ ub` and `A_lb ≤ A_in x ≤ A_ub`. | Active-set method; `info` is a struct in Octave but a numeric code here. | Yes |
| `pqpnonneg` | `[x, minval, exitflag] = pqpnonneg(c, d[, x0])` | min ½xᵀCx + dᵀx subject to x ≥ 0 for positive definite `C`. | | Yes |
| `ols` | `[beta, sigma, r] = ols(y, x)` | Ordinary least squares y = xβ + ε: β = pinv(x)y, residual covariance σ and residuals `r`. | | Yes |
| `gls` | `[beta, v, r] = gls(y, x, o)` | Generalized least squares with error covariance proportional to `o`. | | Yes |
| `lscov` | `[x, stdx, mse, S] = lscov(A, b[, V])` | Weighted (vector `V`) or generalized (matrix `V`) least squares with standard errors and mean squared error. | `S` is unsupported for multiple right-hand sides. | Yes |
| `colloc` | `[r, amat, bmat, q] = colloc(n[, 'left'][, 'right'])` | Collocation points (roots of a shifted Jacobi polynomial on [0, 1], optionally with the end points) and the first/second derivative weight matrices and quadrature weights. | String options are not transpilable. | Yes (numeric) |
| `sqp` | `[x, obj, info, iter, nf, lambda] = sqp(x0, phi[, g[, h[, lb, ub[, maxiter[, tol]]]]])` | Nonlinear program min φ(x) subject to g(x) = 0, h(x) ≥ 0 and lb ≤ x ≤ ub, by sequential quadratic programming. | Damped BFGS Hessian, L1 merit line search, finite-difference gradients; `phi` must be a single handle (no `{phi, gradient, hessian}` cell). | No |

---

## Complex numbers

Interpreter-only. Results narrow automatically to real matrices when every imaginary part is
zero (also for `complex(a, 0)`, unlike Octave). Complex values support arithmetic, `'` / `.'`,
indexing, concatenation, display, and the elementwise/shape functions `sum mean cumsum reshape
repmat diag trace circshift fliplr flipud flip triu tril fftshift ifftshift size numel length`
and friends, plus `det inv norm abs exp log sqrt` and the factorizations `eig lu qr chol svd
rank pinv null orth expm cond`. Other numeric functions report "complex arguments are not
supported".

| Function | Call forms | Description | Notes | Transpiler |
|---|---|---|---|---|
| `complex` | `complex(a[, b])` | `a + b*i`. | | No |
| `real` `imag` | `real(z)` | Real / imaginary part. | | No |
| `conj` | `conj(z)` | Complex conjugate. | | No |
| `abs` | `abs(z)` | Modulus \|z\|. | | Yes (real) |
| `angle` `arg` | `angle(z)` | Argument atan2(imag, real). | | No |
| `cplxpair` | `cplxpair(z[, tol[, dim]])` | Sorts into conjugate pairs followed by the real values. | | Yes (real) |
| `iscomplex` | `iscomplex(z)` | 1 if the value is stored as complex. | | No |

---

## Strings

Strings are character rows. Interpreter-only (string values cannot be transpiled). There is no
multi-row character matrix: functions that would return one (for example `dec2bin` of a vector,
`strvcat`, `char` of several strings) return a column cell array of strings instead. Functions
marked *cell* also accept a cell array of strings (cellstr) and apply elementwise.

| Function | Call forms | Description | Notes | Transpiler |
|---|---|---|---|---|
| `num2str` | `num2str(x[, prec])`, `num2str(x, fmt)` | Number(s) to text (`%g`-style, or `prec` significant digits, or a format); a matrix gives one text row per matrix row with aligned columns. | Complex scalars supported. | No (runtime) |
| `int2str` | `int2str(x)` | Rounds and converts to text. | | No (runtime) |
| `mat2str` | `mat2str(A[, n])` | Octave-syntax text `[1 2;3 4]` with `n` significant digits (default 15). | | No (runtime) |
| `sprintf` | `s = sprintf(fmt, args...)` | Formatted text; see [format specifiers](#format-specifiers). | | No (runtime) |
| `str2double` | `str2double(s)` | Parses a decimal number; NaN on failure. | | No (runtime) |
| `str2num` | `str2num(s)` | Parses a number. | Does not evaluate expressions such as `'[1 2]'` (returns NaN). | No (runtime) |
| `strcmp` `strcmpi` | `strcmp(a, b)` | Equality (case-insensitive for `strcmpi`); 0 for non-strings. | *cell*: a cell against a string or a same-size cell gives a 0/1 matrix. | No (runtime) |
| `strncmp` `strncmpi` | `strncmp(a, b, n)` | Equality of the first `n` characters. | *cell*, as `strcmp`. | No (runtime) |
| `strfind` | `strfind(s, pat[, 'overlaps', flag])` | Start indices of `pat` in `s`. | | No (runtime) |
| `startsWith` `endsWith` | `startsWith(s, pat[, 'IgnoreCase', flag])` | Prefix / suffix test. | Single string. | No (runtime) |
| `contains` | `contains(s, pat[, 'IgnoreCase', tf])` | 1 if `s` contains `pat` (or any pattern of a cellstr `pat`). | *cell* (a cellstr `s` gives a 0/1 matrix). | No |
| `strrep` | `strrep(s, old, new)` | Replaces all occurrences. | *cell* (first argument). | No (runtime) |
| `strtrim` | `strtrim(s)` | Removes leading/trailing whitespace. | *cell*. | No (runtime) |
| `strcat` | `strcat(a, b, ...)` | Concatenates strings. | Trailing whitespace is not removed. | No (runtime) |
| `cstrcat` | `cstrcat(s1, s2, ...)` | Concatenates strings keeping trailing whitespace. | String arguments only. | No |
| `newline` | `newline()` | The newline character `"\n"`. | | No |
| `upper` `toupper` `lower` `tolower` | `upper(s)` | Case conversion. | *cell*. | No (runtime) |
| `blanks` | `blanks(n)` | String of `n` spaces. | | No (runtime) |
| `char` | `char(codes)`, `char(s1, s2, ...)`, `char(c)` | Character codes to a string; several strings or a cellstr give a column cell array of strings padded with blanks to equal length. | Multi-row result is a cell (see above). | No (runtime) |
| `double` | `double(s)` | String to character codes. | | Yes (numeric) |
| `repmat` | `repmat(s, n)`, `repmat(s, m, n)` | Repeats a string horizontally `n` times. | | No |
| `isspace` `isdigit` `isalpha` `isletter` `isalnum` `islower` `isupper` `isxdigit` `isascii` `iscntrl` `isgraph` `isprint` `ispunct` | `isdigit(s)` | Character-class tests, 0/1 per character. | String argument only. | No (runtime) |
| `isvarname` | `isvarname(s)` | 1 if `s` is a valid identifier. | | No (runtime) |
| `genvarname` | `genvarname(s[, exclusions])` | Valid, unique variable name(s) derived from `s` (invalid characters become `_`, keywords and leading non-letters get an `x` prefix, clashes with `exclusions` get a numeric suffix). | *cell*. | No |
| `ischar` | `ischar(x)` | 1 for strings. | | No (runtime) |
| `cellstr` | `c = cellstr(s)`, `cellstr(c)` | Wraps a string in a 1x1 cell (trailing blanks removed); a cellstr is returned unchanged. | | No |
| `strsplit` | `[parts, matches] = strsplit(s[, del][, 'CollapseDelimiters', tf][, 'DelimiterType', type])` | Splits at the delimiter string or any of a cell of delimiters (default whitespace) into a 1xN cell; `matches` holds the delimiter text found. Collapsing runs of delimiters is on by default; `type` `'Simple'` (escape sequences processed, longest delimiter wins) or `'RegularExpression'`. | | No |
| `ostrsplit` | `ostrsplit(s, seps[, strip_empty])` | Splits at any single character of `seps`; `strip_empty` drops empty pieces. | | No |
| `strjoin` | `strjoin(cstr[, delim])` | Joins a cell of strings with `delim` (default `' '`, escape sequences processed). | | No |
| `strtok` | `[tok, rem] = strtok(s[, delims])` | First token after skipping leading delimiters (default whitespace) and the remainder starting at the next delimiter. | | No |
| `regexp` `regexpi` | `[s, e, te, match, tokens, names, split] = regexp(str, pat[, opts...])` | Regular-expression matching: start/end indices, token extents, matched text, tokens (cell of cells), named tokens (struct) and the text between matches. Selector options `'start'`, `'end'`, `'tokenExtents'`, `'match'`, `'tokens'`, `'names'`, `'split'` choose and order the outputs; `'once'` returns only the first match as plain values. Flags `'ignorecase'`/`'matchcase'`, `'dotall'`/`'dotexceptnewline'`, `'lineanchors'`/`'stringanchors'`, `'freespacing'`/`'literalspacing'`, `'emptymatch'`/`'noemptymatch'`. `regexpi` ignores case by default. | *cell* (`str` a cellstr gives cell outputs). PCRE patterns are translated to the Rust `regex` engine: named groups, `\<`/`\>` and literal braces work, but lookaround, backreferences, atomic groups, possessive quantifiers, recursion and conditionals are errors. | No |
| `regexprep` | `regexprep(str, pat, rep[, opts...])` | Replaces matches; `$0`..`$9` in `rep` insert tokens and escape sequences are processed. Options as for `regexp` (`'once'`, `'ignorecase'`, ...). | *cell*. | No |
| `regexptranslate` | `regexptranslate(op, s)` | `'escape'` backslash-escapes regex metacharacters; `'wildcard'` converts a shell wildcard (`*`, `?`, `.`) to a regex. | | No |
| `substr` | `substr(s, offset[, len])` | Substring of `len` characters (default to the end) starting at `offset`. | | No |
| `index` `rindex` | `index(s, t[, 'first' \| 'last'])`, `rindex(s, t)` | 1-based position of the first (last) occurrence of `t` in `s`, 0 if absent. | *cell* (`s` a cellstr gives a matrix). | No |
| `dec2bin` `dec2hex` | `dec2bin(d[, len])` | Non-negative or negative integers to binary / upper-case hexadecimal text, left-padded with zeros to at least `len`. Negative numbers use two's complement in the smallest of 8/16/32/64 bits. | Several elements give a column cell array (one string per element). | No |
| `dec2base` | `dec2base(d, base[, len])` | Non-negative integers to base 2..36 (digits `0-9A-Z`), or to a base given as a string of digit symbols. | As `dec2bin`. | No |
| `bin2dec` `hex2dec` | `bin2dec(s)` | Binary / hexadecimal text to numbers (spaces ignored, invalid text gives NaN). | *cell* (column result). | No |
| `base2dec` | `base2dec(s, base)` | Text in a numeric base or a symbol-string base to numbers. | *cell*. | No |
| `deblank` | `deblank(s)` | Removes trailing whitespace and NUL characters. | *cell*. | No |
| `strjust` | `strjust(s[, mode])` | Moves the text within the string's width: `'right'` (default), `'left'` or `'center'`. | | No |
| `validatestring` | `validatestring(s, options[, funcname[, varname]][, position])` | Returns the unique entry of the cellstr `options` that starts with `s` (case-insensitive; an exact match wins), otherwise an error naming the function and variable. | | No |
| `do_string_escapes` `undo_string_escapes` | `do_string_escapes('a\tb')` | Processes / produces backslash escapes (`\n`, `\t`, `\\`, `\"`, octal `\NNN`, hex `\xHH`, ...). | | No |
| `strvcat` | `strvcat(s1, s2, ...)` | Stacks strings (and the elements of cell arguments) vertically, skipping empty strings, padded with blanks. | Returns a column cell array of strings. | No |

---

## I/O and formatting

| Function | Call forms | Description | Notes | Transpiler |
|---|---|---|---|---|
| `disp` `display` | `disp(x)`, `s = disp(x)` | Prints a value without its name, or returns that text when an output is requested. | | Yes |
| `printf` | `printf(fmt, args...)` | Formatted output to stdout. | | Yes |
| `fprintf` | `fprintf([fid,] fmt, args...)`, `fprintf(x)` | Formatted output; `fid` 1 (stdout), 2 (stderr) or a file id from `fopen` (interpreter). | | Yes (fid 1 or 2) |
| `puts` `fputs` | `puts(s)`, `fputs(fid, s)` | Writes a string as-is. | | No (runtime) |
| `fdisp` | `fdisp(fid, x)` | `disp` to stdout, stderr or a file id from `fopen`. | | No (runtime) |
| `error` | `error([id,] fmt, args...)`, `error(s)` | Raises an error with a formatted message. An identifier (`'pkg:name'`) is kept and visible through `catch ME` / `lasterror`; `error(s)` rethrows a struct with `message` (and optional `identifier`). | | Yes (literal format; identifier dropped) |
| `warning` | `warning(fmt, args...)`, `warning('off', ...)` | Prints `warning: ...` to stderr; on/off forms are ignored. | | No (runtime) |
| `input` | `x = input(prompt)`, `s = input(prompt, 's')` | Reads a line from stdin; evaluates it as an expression, or returns it as a string with `'s'`. | Transpiler: numbers only, literal prompt. | Partial |
| `exit` `quit` | `exit([code])` | Terminates the script. | | No (runtime) |
| `more` `format` `pause` `pkg` | | Accepted and ignored. | `format long` does not change display. `fflush` and `fclose` are file functions (see [File I/O](#file-io)); `drawnow` is in [Plotting](#plotting). | Yes |

### Format specifiers

`printf`, `fprintf`, `sprintf`, `error`, `warning` and `num2str(x, fmt)` support `%d %i %u %f
%e %E %g %G %x %X %o %c %s %%` with flags (`-`, `+`, space, `0`), numeric width and precision (`*` is not
supported; `l`/`h` length modifiers are ignored), and escapes such as `\n`, `\t`, `\\`. The format is reused until all
arguments are consumed; matrix arguments are expanded in column-major order.

---

## File I/O

File functions are interpreter-only (the transpiler rejects them). File ids 0, 1 and 2 are
stdin, stdout and stderr; `fopen` returns ids from 3. Reading functions look for relative
names in the current directory and then along the [search path](#file-system-path-and-environment).

| Function | Call forms | Description | Notes | Transpiler |
|---|---|---|---|---|
| `fopen` | `[fid, msg] = fopen(name[, mode])`, `[name, mode, arch] = fopen(fid)`, `fids = fopen('all')` | Opens a file; modes `r` (default), `w`, `a`, `r+`, `w+`, `a+` (`b`/`t` ignored). Returns -1 and a message on failure. | | No |
| `fclose` | `fclose(fid)`, `fclose('all')` | Closes a file. | | No |
| `fgetl` `fgets` | `s = fgetl(fid[, len])` | Next line without / with its newline; -1 at end of file. | | No |
| `fskipl` | `n = fskipl(fid[, count])` | Skips lines. | | No |
| `feof` `frewind` `fseek` `ftell` | `feof(fid)`, `frewind(fid)`, `fseek(fid, offset[, origin])`, `pos = ftell(fid)` | End-of-file test and positioning; `origin` is `SEEK_SET`, `SEEK_CUR`, `SEEK_END` (or `'bof'`, `'cof'`, `'eof'`, -1/0/1). | | No |
| `fflush` | `fflush(fid)` | Flushes a file (or stdout). | | Yes (stdout/stderr) |
| `SEEK_SET` `SEEK_CUR` `SEEK_END` `stdin` | | Constants -1, 0, 1 and file id 0. | | No |
| `freport` | `freport()` | Prints the open files. | | No |
| `fread` | `[A, count] = fread(fid[, size][, precision[, skip]])` | Reads binary data. `precision` is `uint8` (default), `int8`..`int64`, `uint16`..`uint64`, `single`/`float32`, `double`/`float64`, `char`/`uchar`/`schar`, with `'src=>dst'`, `'*src'` and `'N*src'` forms; `size` is `n`, `Inf` or `[m n]`. | `'*char'` (or `=>char`) returns a row string; values are always doubles (see [Integer-type conversions](#integer-type-conversions)). Little-endian only. | No |
| `fwrite` | `count = fwrite(fid, A[, precision])` | Writes the elements of `A` (column-major) in a binary precision (default `uint8`, saturating). | | No |
| `fprintf` `fputs` `fdisp` | `fprintf(fid, fmt, args...)` | Formatted / raw / `disp` text to a file. | See [I/O and formatting](#io-and-formatting). | No (file ids) |
| `fscanf` | `[A, count, errmsg] = fscanf(fid, fmt[, size])` | Reads formatted data; a format of only `%c`/`%s` conversions returns a string. | | No |
| `sscanf` | `[A, count, errmsg, next] = sscanf(s, fmt[, size])` | `fscanf` on a string. | | No |
| `textscan` | `[C, pos] = textscan(fid \| s[, fmt[, repeat]][, name, value...])` | Reads columns into a 1xN cell (numeric columns as column vectors, `%s` columns as cellstr). Conversions `%f`, `%d`/`%u`/`%n` (with widths), `%s`, `%q`, `%c`, `%[...]`, `%*...` (skip) and literals. Options `'Delimiter'`, `'HeaderLines'`, `'MultipleDelimsAsOne'`, `'CommentStyle'`, `'EmptyValue'`. | Basic subset of Octave's `textscan`: other options are accepted and ignored. | No |
| `textread` `strread` | `[a, b, ...] = textread(file, fmt[, repeat][, name, value...])`, `strread(s, ...)` | As `textscan` but one output per column, from a file / a string. | | No |
| `fileread` | `s = fileread(name)` | Whole file as a string. | | No |
| `importdata` | `[A, delim, nheader] = importdata(name[, delim[, nheader]])` | Delimited numeric data; header lines give a struct with `data`, `textdata` and `colheaders`. `.mat` files are loaded as variables. | Separator auto-detected for text. | No |
| `save` | `save file`, `save file x y*`, `save(file, 'x', ...)`, `save -ascii file x`, `save -v7 file x`, `save -append file x`, `save -struct file s [fields]` | Saves numeric, complex, string, cell and struct values in Octave text (default) or MATLAB Level 5 (`-mat`, `-v7`, `-v6`) format. `-ascii` writes plain numbers (`-double` for 16 digits, `-tabs` for tab separators). | MAT v4, v7.3/HDF5 and function handles are unsupported. | No |
| `load` | `load file [names...]`, `S = load(file[, names...])`, `load -ascii file` | Loads Octave text or MATLAB Level 5 variables into the workspace (or a struct `S`), or returns plain numeric text as a matrix. | MAT v4, v7.3/HDF5, sparse arrays and MATLAB objects are unsupported; N-D arrays are rejected. Numeric integer/logical values become doubles. | No |
| `dlmread` | `dlmread(file[, sep[, r0, c0]])`, `dlmread(file, sep, [r0 c0 r1 c1])`, `dlmread(..., 'emptyvalue', v)` | Reads a delimited numeric file (separator auto-detected; 0-based offsets / range). | | No |
| `dlmwrite` | `dlmwrite(file, A[, delim[, r, c]][, name, value...])`, `dlmwrite(file, A, '-append', ...)` | Writes a matrix as delimited text; options `'delimiter'`, `'newline'` (`'pc'`, `'unix'`, `'mac'`), `'precision'` (digits or a format), `'roffset'`, `'coffset'`, `'append'`. | | No |
| `csvread` `csvwrite` | `csvread(file[, r0, c0])`, `csvwrite(file, A[, r, c])` | Comma-separated `dlmread` / `dlmwrite`. | | No |

---

## File system, path and environment

All interpreter-only (the transpiler rejects them). Paths use the host separator.

| Function | Call forms | Description | Notes | Transpiler |
|---|---|---|---|---|
| `exist` | `exist(name[, type])` | Also 2 for a file (or a `name.m` function file on the path) and 7 for a directory; `type` `'var'`, `'builtin'`, `'file'`, `'dir'`. | See [Introspection](#introspection-workspace-and-timing). | No (runtime) |
| `isfile` `isfolder` `isdir` | `isfile(name)` | File / directory tests (cellstr gives a 0/1 array). | | No |
| `is_absolute_filename` `make_absolute_filename` | `make_absolute_filename(name)` | Absolute-path test / conversion against the current directory. | | No |
| `pwd` `cd` | `d = pwd()`, `cd dir`, `cd(dir)`, `cd` | Current directory; `cd` with no argument goes to the home directory. | | No |
| `dir` `ls` | `dir`, `ls`, `L = dir(pattern)`, `s = ls(...)` | Lists a directory or wildcard pattern; `dir` with an output returns a struct array (`name`, `folder`, `date`, `bytes`, `isdir`, `datenum`, `statinfo`). | `ls` lists names itself rather than calling the system `ls`. | No |
| `glob` | `c = glob(pattern)` | Column cellstr of paths matching `*`/`?` wildcards. | | No |
| `mkdir` `rmdir` | `[ok, msg, id] = mkdir([parent,] dir)`, `rmdir(dir[, 's'])` | Creates directories (with parents) / removes one (recursively with `'s'`). | | No |
| `delete` `unlink` | `delete(pattern...)`, `[err, msg] = unlink(file)` | Deletes files. | | No |
| `copyfile` `movefile` `rename` | `copyfile(src, dst[, 'f'])`, `movefile(src, dst)`, `rename(old, new)` | Copies / moves files (wildcards and directories supported) or renames one. | | No |
| `tempdir` `tempname` | `tempname([dir[, prefix]])` | Temporary directory / a unique unused file name. | | No |
| `fullfile` `fileparts` `filesep` `pathsep` | `fullfile(a, b, ...)`, `[dir, name, ext] = fileparts(f)` | Builds / splits paths with the host separator. | | No |
| `getenv` `setenv` `putenv` `unsetenv` | `getenv(name)`, `setenv(name[, value])` | Environment variables. | `setenv`/`unsetenv` only affect the interpreter (child processes are not started). | No |
| `computer` `ispc` `isunix` `ismac` `nproc` `getpid` | `[c, maxsize, endian] = computer()` | Host platform (`x86_64-w64-mingw32`, `x86_64-pc-linux-gnu`, ...), core count and process id. | | No |
| `version` `OCTAVE_VERSION` | `v = version()` | `'9.2.0'`, the Octave release the language targets. | | No |
| `addpath` `rmpath` `path` `genpath` | `addpath(dir1, ...[, '-end'])`, `rmpath(dir)`, `p = path()`, `p = genpath(dir)` | The function search path. | | No |
| `run` `source` | `run script.m`, `run(file)`, `source(file)` | Runs a script file (looked up like `load`; `.m` may be omitted) in the current workspace, registering any functions it defines. | | No |

**Function files.** A call to an unknown name `f` looks for `f.m` in the current directory and
then along the search path. A file starting with `function` defines `f` (and any further
functions it contains); otherwise it is run as a script in the caller's workspace.

---

## Dates and times

Date numbers (`datenum`) count days from year 0 as in Octave. All clocks use UTC (there is no
time-zone support).

| Function | Call forms | Description | Notes | Transpiler |
|---|---|---|---|---|
| `clock` | `c = clock()` | `[year month day hour minute seconds]`. | | Yes |
| `now` | `t = now()` | Current date number. | | Yes |
| `date` | `s = date()` | `'dd-mmm-yyyy'`. | | No |
| `cputime` | `[t, user, sys] = cputime()` | Seconds since the first `cputime` call (elapsed time stands in for processor time; `sys` is 0). | | No |
| `datenum` | `datenum(y, m, d[, h, mi, s])`, `datenum(v)`, `datenum(str)` | Date number from components (out-of-range values roll over), a date vector or a date string. | | Yes (numeric) |
| `datevec` | `[y, m, d, h, mi, s] = datevec(t)`, `datevec(str)` | Date vector(s) from date numbers or a string. | | Yes (numeric) |
| `datestr` | `datestr(t[, fmt])` | Date text; `fmt` is a format string (`'yyyy-mm-dd HH:MM:SS'`, `mmm`, `dddd`, `PM`, `FFF`, ...) or a standard format number (0, 1, 31, ...). | | No |
| `weekday` | `[n, s] = weekday(t[, 'long'])` | Day of the week (1 = Sunday) and its name. | | Yes (numeric) |
| `etime` | `etime(t1, t0)` | Seconds between two `clock` vectors. | | Yes |
| `calendar` | `calendar()`, `calendar(y, m)`, `c = calendar(...)` | Prints a month calendar or returns it as a 6x7 matrix. | | Yes |
| `eomday` `is_leap_year` | `eomday(y, m)`, `is_leap_year([y])` | Last day of a month; leap-year test. | | Yes |
| `addtodate` | `addtodate(t, q, f)` | Adds `q` of `'year'`, `'month'`, `'week'`, `'day'`, `'hour'`, `'minute'`, `'second'` or `'millisecond'` to date numbers. | | No |

---
## Plotting

Plots are rendered to SVG only (no screen output). The CLI runner saves pending figures as
`figureN.svg` when the script ends; `print`/`saveas` write the current figure on demand. 3-D
plots use a projected view. Graphics functions return numeric handles but there are no
handle-graphics objects (`get`/`set` are not available). Command syntax works only for `hold`,
`grid`, `axis` and `close` (`hold on`, `grid minor`, `axis equal`, `close all`); use the
function form elsewhere (`colormap('jet')`, `shading('interp')`, `box('on')`). The bundled
example `rustmatic-examples/scripts/plot_gallery.m` exercises most of them.

Line properties accepted as name/value pairs by the line family (and `scatter`, `bar`, `fill`,
...): `'LineWidth'`, `'Color'`, `'LineStyle'`, `'Marker'`, `'MarkerSize'`, `'MarkerFaceColor'`,
`'MarkerEdgeColor'`, `'DisplayName'`, `'FaceColor'`, `'EdgeColor'`, `'FaceAlpha'`. Colours are
letters (`'r'`), names (`'red'`) or RGB triples.

Transpiler: numeric plotting calls transpile when used as statements with literal string
arguments; capturing a handle from a call with string arguments (`h = plot(x, y, 'r')`) and
`fplot` (function handle) are rejected.

| Function | Call forms | Description | Notes | Transpiler |
|---|---|---|---|---|
| `plot` | `plot(y)`, `plot(x, y[, spec], x2, y2[, spec2], ...[, name, value...])` | Line plot; `spec` sets colour/line/marker (`'r--o'`); a matrix `y` plots one series per column. | Complex `y` plots real vs imaginary. | Yes |
| `semilogx` `semilogy` `loglog` | as `plot` | Line plots with logarithmic x, y or both axes. | | Yes |
| `line` | `line(x, y[, z][, name, value...])` | Adds lines without resetting the axes. | | Yes |
| `plot3` | `plot3(x, y, z[, spec], ...)` | 3-D line plot. | | Yes |
| `stairs` `stem` `area` | `stairs([x,] y[, spec])`, `stem([x,] y[, 'filled'])`, `area([x,] y)` | Staircase, stem and filled-area plots. | | Yes |
| `fill` `patch` | `fill(x, y, c)`, `patch(x, y, c)` | Filled polygons. | | Yes |
| `errorbar` | `errorbar([x,] y, e)`, `errorbar(x, y, l, u)`, `errorbar(..., 'horizontal' \| 'both')` | Error bars. | | Yes |
| `polar` | `polar(theta, rho[, spec])` | Polar line plot. | | Yes |
| `quiver` | `quiver([x, y,] u, v[, scale])` | Arrow field. | | Yes |
| `scatter` `scatter3` | `scatter(x, y[, s[, c]][, 'filled'])`, `scatter3(x, y, z, ...)` | Marker plots with per-point size `s` and colour `c` (RGB or colormapped values). | | Yes |
| `fplot` | `fplot(f, [a b][, spec])` | Plots a function handle over an interval. | | No |
| `bar` `barh` | `bar([x,] y[, width][, 'grouped' \| 'stacked'])` | Vertical / horizontal bar charts; a matrix `y` gives grouped or stacked bars. | | Yes |
| `hist` | `hist(y[, nbins \| centers][, norm])`, `[nn, xx] = hist(...)` | Histogram; with outputs returns counts and bin centres without plotting. | | Yes |
| `histogram` | `histogram(x[, nbins \| edges][, name, value...])` | Histogram with `histcounts`-style binning and `'Normalization'`. | | Yes |
| `pie` | `pie(x[, explode][, labels])` | Pie chart. | | Yes |
| `imagesc` `image` | `imagesc([x, y,] C)`, `image(C)` | Image of a matrix (scaled to the colormap for `imagesc`). | | Yes |
| `pcolor` `surf` `mesh` | `surf([X, Y,] Z[, C])` | Pseudocolour, surface and mesh plots. | | Yes |
| `contour` `contourf` | `contour([X, Y,] Z[, n \| levels][, spec])` | Contour lines / filled contours (marching squares). | | Yes |
| `colorbar` `colormap` | `colorbar`, `colorbar('off')`, `colormap(name[, n])`, `colormap(map)`, `map = colormap()` | Colour bar; colormap by name or an Nx3 matrix. | Names: `viridis` (default), `parula`, `jet`/`turbo`, `gray`, `hot`, `cool`, `spring`, `summer`, `autumn`, `winter`, `bone`, `copper`, `hsv`; each is also a function returning the Nx3 map (`jet(16)`). | Yes |
| `caxis` `clim` | `caxis([lo hi])`, `caxis('auto')`, `lim = caxis()` | Colour limits. | | Yes |
| `shading` `view` | `shading('flat' \| 'interp' \| 'faceted')`, `view(az, el)`, `view(2)`, `view(3)` | Surface shading and 3-D view angles. | | Yes |
| `axis` | `axis([x0 x1 y0 y1 [z0 z1]])`, `axis equal \| image \| tight \| square \| normal \| on \| off \| auto \| manual \| ij \| xy`, `lim = axis()` | Axis limits and modes. | | Yes |
| `xlim` `ylim` `zlim` | `xlim([lo hi])`, `xlim('auto')`, `lim = xlim()` | Axis limits or the current limits. | | Yes |
| `xticks` `yticks` `zticks` `xticklabels` `yticklabels` | `xticks(v)`, `xticklabels(c)`, `v = xticks()` | Tick positions and labels. | | Yes |
| `title` `xlabel` `ylabel` `zlabel` `sgtitle` | `title(s)` | Axis annotations; `sgtitle` titles a subplot grid. | | Yes |
| `text` | `text(x, y[, z], s)` | Text at data coordinates. | | Yes |
| `legend` | `legend(label1, label2, ...)`, `legend(c)`, `legend('off' \| 'show' \| 'toggle' \| 'boxoff' \| 'boxon')`, `legend(..., 'Location', loc)` | Series labels (or `'DisplayName'` values). | Other legend properties are accepted and ignored. | Yes |
| `box` `grid` | `box('on' \| 'off')`, `grid on \| off \| minor` | Axes box and grid lines. | | Yes |
| `hold` `ishold` | `hold on \| off`, `hold`, `tf = ishold()` | Keep adding series to the current axes. | | Yes |
| `figure` | `figure`, `figure(n)`, `h = figure()` | Saves the pending figure and starts a new one (or selects figure `n`). | | Yes |
| `clf` `cla` `close` | `clf`, `cla`, `close`, `close all` | Clears the figure / the axes (keeping `hold`) / discards the current figure. | | Yes |
| `gcf` `gca` | `h = gcf()` | Current figure / axes handle number. | | Yes |
| `subplot` | `subplot(r, c, k)`, `subplot(rck)` | Selects a tile in an `r`x`c` layout. | | Yes |
| `newplot` `drawnow` `refresh` | | Prepares the axes for a new plot; `drawnow`/`refresh` do nothing. | | Yes |
| `print` `saveas` | `print('out.svg')`, `print('-dsvg', 'out')`, `saveas(h, 'out.svg')` | Writes the current figure as SVG. | SVG only; other formats are errors. | Yes |

---
## Evaluation and error handling

All interpreter-only (the transpiler rejects them).

| Function | Call forms | Description | Notes | Transpiler |
|---|---|---|---|---|
| `eval` | `eval(try)`, `eval(try, catch)`, `[a, b] = eval(expr)` | Runs code in the current workspace; on error runs `catch` (the error is available from `lasterr`). With outputs the code must be one expression. | Functions defined in the string are registered. | No |
| `evalc` | `s = evalc(try[, catch])` | As `eval`, returning the printed output. | Output to stderr is not captured. | No |
| `evalin` `assignin` | `evalin(context, try[, catch])`, `assignin(context, name, value)` | Evaluates code in / assigns a variable to the `'caller'` or `'base'` workspace. | | No |
| `MException` | `ME = MException(id, fmt, args...)` | Exception struct with `message`, `identifier` and `stack`. | A struct, not a class: methods are called as functions (`throw(ME)`, `getReport(ME)`). | No |
| `throw` `rethrow` | `throw(ME)`, `rethrow(err)` | Raises the error described by a struct with a `message` (and optional `identifier`). | | No |
| `lasterr` `lasterror` | `msg = lasterr()`, `err = lasterror()`, `lasterror('reset')` | Last caught error message / struct. | | No |
| `getReport` | `s = getReport(ME)` | `'error: <message>'`. | | No |
| `assert` | `assert(cond[, errmsg, ...])`, `assert(observed, expected[, tol])` | Errors unless `cond` is true, or unless `observed` matches `expected` (sizes, classes and values; `tol > 0` absolute, `tol < 0` relative). | The failure report lists mismatching elements as in Octave. | No |
| `validateattributes` | `validateattributes(A, classes, attributes[, func[, var[, idx]]])` | Checks the class (`'numeric'`, `'double'`, `'char'`, `'cell'`, ...) and attributes (`'scalar'`, `'vector'`, `'row'`, `'column'`, `'square'`, `'nonempty'`, `'positive'`, `'nonnegative'`, `'integer'`, `'finite'`, `'real'`, `'increasing'`, `'size'`, `'numel'`, `'>'`, `'<='`, ...). | | No |
| `narginchk` `nargoutchk` | `narginchk(lo, hi)` | Errors if the calling function's `nargin`/`nargout` is out of range. | Only inside functions. | No |
| `print_usage` | `print_usage()` | Raises `Invalid call to <function>`. | Only inside functions. | No |
| `inputname` | `inputname(n)` | Variable name passed as argument `n` of the current function (empty if not a plain variable). | | No |
| `nthargout` | `nthargout(n[, ntot], f, args...)` | Output(s) `n` of `f(args...)`; a vector `n` gives a cell. | | No |
| `ifelse` `merge` | `merge(mask, tval, fval)` | Elementwise `tval` where `mask` is non-zero, otherwise `fval` (scalar mask selects a whole value). | | Yes (numeric) |
| `keyboard` | `keyboard` | Prints a note that interactive debugging is not supported and continues. | | No |

`try ... catch ME` binds `ME` to a struct with `message`, `identifier` (from `error(id, ...)`,
or `Octave:undefined-function` etc. for runtime errors) and `stack`; see
[Statements and control flow](#statements-and-control-flow).

---
## Introspection, workspace and timing

| Function | Call forms | Description | Notes | Transpiler |
|---|---|---|---|---|
| `class` | `class(x)` | `'double'`, `'char'`, `'function_handle'`, `'cell'` or `'struct'`. | Complex values and the results of `int8`..`uint64`/`single` report `'double'`. | No |
| `isa` | `isa(x, cls)` | Class test; also accepts `'numeric'` and `'float'`. | | No |
| `which` | `which(name, ...)`, `which name` | Prints or returns what a name refers to. | Built-ins have no source path. | No |
| `nargchk` | `msg = nargchk(min, max, n[, "string"\|"struct"])` | Argument-count message; empty when valid. Prefer `narginchk`. | | No |
| `isnumeric` `isreal` | `isnumeric(x)` | 1 for numeric values (`isreal` is 0 for complex). | | No (runtime) |
| `islogical` | `islogical(x)` | Always 0 (no logical type). | | No (runtime) |
| `iscell` `isstruct` | `iscell(x)` | 1 for a cell array / struct; see [Cell arrays and structs](#cell-arrays-and-structs). | | No (runtime) |
| `exist` | `exist(name[, type])`, `exist name` | 1 variable, 103 user function, 2 file or `name.m` function file on the path, 7 directory, 5 builtin, 0 unknown; `type` is `'var'`, `'builtin'`, `'file'` or `'dir'`. | | No (runtime) |
| `who` `whos` | `who` | Lists workspace variables (`whos` with sizes). | | No (runtime) |
| `clear` `clearvars` | `clear`, `clear x y`, `clear all` | Removes variables (and functions with `all`/`-all`). | | Yes (ignored) |
| `clc` | `clc` | Ignored. | | Yes |
| `type` | `type name`, `s = type('name')` | Shows the source of a user function or a description of a builtin. | | No (runtime) |
| `tic` `toc` | `tic; ...; t = toc` | Stopwatch; `toc` without an output prints `Elapsed time is X seconds.` | | No (runtime) |
| `time` | `t = time()` | Seconds since the Unix epoch. | `now` returns a date number; see [Dates and times](#dates-and-times). | No (runtime) |
