%%%% case feature_mat_io
a = [1 2; 3 4]; c = {a, 'hi'}; z = 2+3i;
save -v7 mat_parity.mat a c z
clear a c z
S = load('mat_parity.mat'); disp(S.a); disp(S.c{2}); disp(imag(S.z));
%%%% case feature_try_in_loops
for k = 1:5
  try
    if k == 2, continue; end
    if k == 4, break; end
    error('my:id', 'failed at %d', k);
  catch e
    printf('%d %s %s\n', k, e.identifier, e.message);
  end
end
%%%% case feature_return_from_try
function r = f(x)
  r = 0;
  try
    if x > 0
      r = 1;
      return;
    end
    error('neg');
  catch err
    r = -1;
  end
  r = r + 10;
end
disp([f(1) f(-1)])
%%%% case feature_nested_try
try
  try
    error('inner');
  catch a
    error('outer: %s', a.message);
  end
catch b
  disp(b.message)
end
x = lasterr()
%%%% case feature_do_until_continue
i = 0;
do
  i++;
  if mod(i, 2), continue; end
  printf('%d ', i);
until i >= 6
printf('\n');
%%%% case feature_while_break_nested
n = 0;
while true
  n = n + 1;
  for j = 1:3
    if j == 2, break; end
  end
  if n > 3, break; end
end
disp(n)
%%%% case feature_switch_cells
for v = {'a', 'b', 3, 'z'}
  x = v{1};
  switch x
    case {'a', 'b'}
      disp('letter')
    case 3
      disp('three')
    otherwise
      disp('other')
  end
end
%%%% case feature_recursion_and_varargs
function varargout = multi(varargin)
  for k = 1:nargout
    varargout{k} = numel(varargin) * k;
  end
end
function r = fact(n)
  if n <= 1
    r = 1;
  else
    r = n * fact(n - 1);
  end
end
[a, b, c] = multi(1, 2);
printf('%d %d %d %d\n', a, b, c, fact(6));
%%%% case feature_nargin_defaults
function s = add(a, b)
  if nargin < 2
    b = 100;
  end
  s = a + b;
end
disp(add(1))
disp(add(1, 2))
%%%% case feature_inputname_assert
function show(v)
  printf('%s\n', inputname(1));
end
alpha = 3;
show(alpha)
try
  assert(alpha == 4)
catch e
  disp(e.message)
end
%%%% case feature_eval_and_assignin
eval('q = 7;');
disp(q)
eval('bad syntax here (', 'disp(''caught'')');
function setit()
  assignin('base', 'zz', 42);
end
setit();
disp(zz)
%%%% case feature_anonymous_capture
k = 3;
g = @(x) x * k;
k = 10;
disp(g(2))
h = @(f, y) f(y) + 1;
disp(h(g, 4))
disp(func2str(g))
c = cellfun(@(s) numel(s), {'ab', 'cde', ''});
disp(c)
%%%% case feature_end_in_nested_index
a = magic(4);
b = a(end, [1 end]);
c = {1:5, 'hello'};
disp(c{2}(end-1:end))
disp(b)
s.data = [4 5 6];
disp(s.data(end))
%%%% case feature_cs_lists
c = {1, 'two', [3 4]};
[x, y, z] = c{:};
disp(y)
s(1).v = 1; s(2).v = 2;
disp([s.v])
printf('%d\n', c{[1 3]});
%%%% case feature_complex_values
z = 3 + 4i;
disp(abs(z))
w = sqrt(-4)
r = roots([1 0 4])
p = (-8)^(1/3)
%%%% case feature_strings_and_structs
s = struct('name', 'Ann', 'age', 30);
s.tags = {'x', 'y'};
f = fieldnames(s);
printf('%s;', f{:}); printf('\n');
t = sprintf('%s is %d', s.name, s.age);
disp(upper(t))
names = strsplit('a,b,c', ',');
disp(strjoin(names(end:-1:1), '-'))
%%%% case feature_exit_code
disp('before')
exit(3)
disp('after')
%%%% case feature_uncaught_error
x = [1 2 3];
y = x(5);
%%%% case feature_ans_and_display
3 + 4;
disp(ans)
x = int2str(2.6)
[1 2; 3 4]
%%%% case feature_function_handles
function y = sq(x)
  y = x .^ 2;
end
h = @sq;
disp(feval(h, 3))
g = str2func('@(a) a + 1');
disp(arrayfun(g, [1 2 3]))
disp(fzero(@(x) x^2 - 4, [0 5]))
k = cellfun(@isempty, {[], 1, ''});
disp(k)
%%%% case feature_input_and_plot
v = input('value? ');
printf('%d\n', v * 2);
plot(1:3, [v 1 2]);
%%%% case feature_who_and_exist
a = 1; b = 'x';
who
printf('%d %d\n', exist('a'), exist('nope'));
%%%% case feature_indexed_assignment_growth
x = [];
x(3) = 5;
x(end+1) = 6;
x([1 2]) = [];
disp(x)
c = {};
c{2} = 'b';
disp(size(c))
s = struct();
s.a.b.c = 1;
disp(s.a.b.c)
%%%% case feature_numeric_backend_basics
function [s, p] = sp(a, b)
  s = a + b;
  p = a * b;
end
[s, p] = sp(3, 4);
m = zeros(2);
m(2, :) = [s p];
disp(m)
printf('%g\n', sum(m(:)) ^ 2);
%%%% case feature_masks_norms_least_squares
M = magic(4);
M(M > 10) = 0
disp(M(logical(eye(4)))')
A = [1 2; 3 4];
printf('%.4f %g %g %.4f\n', norm(A), norm(A, 1), norm(A, Inf), norm(A, 'fro'));
printf('%g %g %g\n', norm([1 -2 3], 1), norm([1 -2 3], Inf), norm([1 0 3], 0));
x = [1 1; 1 2; 1 3] \ [1; 2; 2];
printf('%.4f\n', x);
y = [1 2; 2 4; 3 6] \ [1; 2; 3];
printf('%.4f\n', y);
%%%% case regression_parity_do_continue
i = 0;
do
  i = i + 1;
  if i == 1, continue; end
until i >= 1
disp(i)
%%%% case regression_parity_nested_continue
i = 0; s = 0;
do
  i = i + 1;
  for j = 1:3
    if j == 2, continue; end
    s = s + j;
  end
  if i == 1, continue; end
until i >= 1
disp([i s])
%%%% case regression_parity_do_break
i = 0;
do
  i = i + 1;
  if i == 2, break; end
until i >= 3
disp(i)
%%%% case regression_parity_identifier_collision
loop = 1; loop_ = 2;
disp(loop); disp(loop_)
%%%% case regression_parity_generated_identifier
__range1 = 7;
for k = 1:2, disp(__range1); end
%%%% case regression_parity_function_identifier
function y = f(x), y = x + 1; end
f_f = 3; disp(f(1)); disp(f_f)
%%%% case regression_parity_undefined_conditional
if false, x = 1; end
disp(x)
%%%% case regression_parity_undefined_read_before_assign
disp(x)
x = 1;
%%%% case regression_parity_undefined_empty_for
for k = [], end
disp(k)
%%%% case empty_for_numeric
k = 7; n = 0;
for k = zeros(0,3), n = n + 1; end
disp(size(k))
for k = zeros(3,0), n = n + 1; end
disp(size(k))
for k = 5:-1:9, n = n + 1; end
disp(size(k))
disp(n)
for k = 1:3, end
disp(k)
%%%% case empty_for_containers
n = 0;
for k = cell(0,3), n++; end
disp(class(k)), disp(size(k))
for k = {}, n++; end
disp(class(k)), disp(size(k))
for k = '', n++; end
disp(class(k)), disp(size(k))
for k = struct([]), n++; end
disp(class(k)), disp(size(k))
disp(n)
%%%% case empty_struct_arrays
s = struct([])
disp(s), disp(isempty(s)), disp(numel(s))
s(2).a = 3; disp(size(s)), disp(s(2).a)
disp(size(struct(zeros(0,3))))
t = struct('a', {})
disp(t), disp(fieldnames(t))
u = struct(struct('b', 4)); disp(u.b)
disp({}), disp(cell(0,3))
%%%% case empty_string_size
disp(size('')), disp(size("")), disp(size(strtrim('  ')))
disp(size(num2str([]))), disp(size(ones(size(''))))
disp(size('' + 1)), disp(size(['' '']))
disp(isequal('', [])), disp(isempty('')), disp(sum(''))
a = ''; a(3) = 'x'; disp(size(a))
b = ''; b(end+1) = 'q'; disp(b)
disp(['x' '' 'y'])
%%%% case disp_output
x = disp([1 2; 3 4]);
printf('<%s>', x)
y = disp('ab'); printf('<%s>%d\n', y, length(y))
z = disp([]); printf('<%s>', z)
c = disp({1}); printf('<%s>', c)
s = disp(struct('a', 1)); printf('<%s>', s)
printf('<%s>', disp(5))
w = disp([1 2])
n = 5; v = disp(n); disp(length(v))
disp(n)
%%%% case regression_parity_undefined_function_output
function y = f(x)
  if x, y = 1; end
end
disp(f(0))
%%%% case regression_parity_initialized_branches
if true, x = 1; else, x = 2; end
disp(x)
%%%% case regression_parity_switch_nonscalar
switch [1 2]
case 1, disp(1)
otherwise, disp(2)
end
switch 1
case [1 2], disp(3)
case 1, disp(4)
otherwise, disp(5)
end
