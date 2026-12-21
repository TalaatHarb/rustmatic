% Parity corpus: each case runs through the interpreter and as a compiled transpiled
% program; both must print the same output (see tests/transpile_parity.rs).
% Cases were collected from the interpreter test suites.
%%%% case cells_structs_1
c = {1, 'two'}
%%%% case cells_structs_2
c = {}
%%%% case cells_structs_3
c = {1, 'two'; [3 4], {5}}; disp(c{1,2}); disp(class(c(2,:))); disp(size(c))
%%%% case cells_structs_4
c = {1, 2, 3}; disp(numel(c(2:3))); disp(c{end})
%%%% case cells_structs_5
c = {{1, 'x'}}; disp(c{1}{2})
%%%% case cells_structs_6
c = {1, {2}}
%%%% case cells_structs_7
c = {3, 'x'}; [p, q] = c{:}; disp(p); disp(q)
%%%% case cells_structs_8
c = {1, 5}; disp(max(c{:}))
%%%% case cells_structs_9
c = {1, 2}; v = [c{:}, 3]; disp(v)
%%%% case cells_structs_10
s = struct('a', {1, 2, 3}); disp([s.a])
%%%% case cells_structs_11
c = {}; c{end+1} = 3; c{end+1} = 'x'; disp(numel(c)); c(1) = []; disp(c{1})
%%%% case cells_structs_12
s.a.b = 1; s.a.c = 2; disp(s.a.b + s.a.c)
%%%% case cells_structs_13
s(2).x = 3; disp(size(s)); disp(isempty(s(1).x))
%%%% case cells_structs_14
s.list = {}; s.list{2} = 'b'; disp(s.list{2}); disp(isempty(s.list{1}))
%%%% case cells_structs_15
f = 'dyn'; s.(f) = 4; disp(s.dyn); disp(s.(f) * 2)
%%%% case cells_structs_16
c = {1, 2}; c{2}(3) = 7; disp(c{2})
%%%% case cells_structs_17
s.a = 1; s.b = 'hi'
%%%% case cells_structs_18
disp(isfield(struct('x', 1), {'x', 'z'}))
%%%% case cells_structs_19
t = rmfield(struct('x', 1, 'y', 2), 'x'); disp(fieldnames(t){1})
%%%% case cells_structs_20
s = struct('x', 1, 'y', 2); disp(numfields(s)); disp(getfield(s, 'y')); s = setfield(s, 'x', 9); disp(s.x)
%%%% case cells_structs_21
c = struct2cell(struct('a', 1, 'b', 'q')); disp(c{2})
%%%% case cells_structs_22
s = cell2struct({1; 2}, {'u'; 'v'}, 1); disp(s.v)
%%%% case cells_structs_23
disp(structfun(@(x) x * 2, struct('a', 1, 'b', 2)))
%%%% case cells_structs_24
disp(cellfun(@numel, {1:3, 'ab', []}))
%%%% case cells_structs_25
disp(cellfun('isempty', {[], 1}))
%%%% case cells_structs_26
u = cellfun(@(x) x * 2, {1, [1 2]}, 'UniformOutput', false); disp(u{2})
%%%% case cells_structs_27
disp(cellfun(@(x) error('bad'), {1, 2}, 'ErrorHandler', @(e, x) -1))
%%%% case cells_structs_28
q = arrayfun(@(x) 1:x, 1:3, 'UniformOutput', false); disp(q{3})
%%%% case cells_structs_29
disp(cell2mat({[1 2], 3; [4 5], 6}))
%%%% case cells_structs_30
n = num2cell([1 2]); disp(class(n)); disp(n{2})
%%%% case cells_structs_31
[a, b] = deal(7, 8); disp([a b]); [p, q] = deal(1); disp([p q])
%%%% case cells_structs_32
disp(isequal({1, 'a'}, {1, 'a'})); disp(isequal(struct('a', 1), struct('a', 2)))
%%%% case cells_structs_33
disp(iscell({})); disp(isstruct(struct())); disp(iscellstr({'a', 1}))
%%%% case cells_structs_34
for e = {1, 'a'}
 disp(class(e))
end
%%%% case cells_structs_35
switch 'b'
 case {'a', 'b'}
  disp('hit')
 otherwise
  disp('miss')
end
%%%% case cells_structs_36
f = @(varargin) numel(varargin); disp(f(1, 2, 3))
%%%% case cells_structs_37
o = optimset('TolX', 1e-8); disp(optimget(o, 'tolx'))
%%%% case cells_structs_38
x = fzero(@(x) x^2 - 2, [0 2], optimset('TolX', 1e-12)); printf('%.10f\n', x)
%%%% case cells_structs_39
[t, y] = ode45(@(t, y) -y, [0 1], 1, odeset('RelTol', 1e-8, 'AbsTol', 1e-10)); printf('%.6f\n', y(end))
%%%% case cells_structs_40
fzero(@(x) x, 1, 5)
%%%% case cells_structs_41
c = {1, 2}; c + 1
%%%% case cells_structs_42
s.a = 1; sum(s)
%%%% case common_functions_1
eval('x = 1 + 2;'); disp(x)
%%%% case common_functions_2
y = eval('2 * 21'); disp(y)
%%%% case common_functions_3
eval('error(''boom'')', 'disp(lasterr())')
%%%% case common_functions_4
eval('z = 5')
%%%% case common_functions_5
s = evalc('disp(7)'); disp(strtrim(s))
%%%% case common_functions_6
function f()
 assignin('caller', 'q', 9);
 v = evalin('caller', 'w');
 disp(v)
end
w = 4; f(); disp(q)
%%%% case common_functions_7
function g()
 assignin('base', 'b1', 3);
end
g(); disp(b1)
%%%% case common_functions_8
try
 error('pkg:id', 'value %d', 3);
catch ME
 disp(ME.identifier); disp(ME.message)
end
%%%% case common_functions_9
try
 error('plain');
catch err
 disp(err.message); disp(isempty(err.identifier))
end
%%%% case common_functions_10
try
 try
 error('a:b', 'inner');
 catch e
 rethrow(e);
 end
catch e2
 disp(e2.identifier)
end
%%%% case common_functions_11
ME = MException('x:y', 'n=%d', 4); disp(ME.message); disp(ME.identifier)
%%%% case common_functions_12
try
 throw(MException('m:n', 'thrown'));
catch q
 disp(q.message)
end
%%%% case common_functions_13
try
 error(struct('message', 'sm', 'identifier', 's:m'));
catch q
 disp(q.identifier)
end
%%%% case common_functions_14
try
 undefined_thing_xyz;
catch q
 disp(q.identifier)
end
%%%% case common_functions_15
try, error('last one'); end; disp(lasterr())
%%%% case common_functions_16
assert(true); assert([1 2 3], [1 2 3]); assert(pi, 3.14159, 1e-5); disp('ok')
%%%% case common_functions_17
assert(1 == 2)
%%%% case common_functions_18
assert(false, 'bad %d', 7)
%%%% case common_functions_19
assert([1 2 3], [1 2 4])
%%%% case common_functions_20
validateattributes(-1, {'numeric'}, {'positive'})
%%%% case common_functions_21
validateattributes([1 2], {'numeric'}, {'vector', 'integer'}); disp('ok')
%%%% case common_functions_22
function f(a, b)
 narginchk(2, 2);
end
f(1)
%%%% case common_functions_23
function f(a)
 print_usage();
end
f(1)
%%%% case common_functions_24
function f(a)
 disp(inputname(1));
end
foo = 1; f(foo)
%%%% case common_functions_25
disp(nthargout(2, @max, [1 9 3]))
%%%% case common_functions_26
disp(ifelse(true, 1, 2)); disp(merge([1 0 1], [1 2 3], [4 5 6]))
%%%% case common_functions_27
disp(genvarname('x y')); disp(genvarname('for'))
%%%% case common_functions_28
z = zeros(2, 'int32'); disp(size(z))
%%%% case common_functions_29
disp(contains('hello world', 'wor')); disp(contains({'ab', 'cd'}, 'c'))
%%%% case common_functions_30
disp(contains('ABC', 'b', 'IgnoreCase', true))
%%%% case common_functions_31
disp(double(newline))
%%%% case common_functions_32
disp(fliplr('abc')); disp(flip('xyz'))
%%%% case common_functions_33
c = mat2cell(magic(4), [1 3], [2 2]); disp(size(c{2, 1})); disp(c{1, 2})
%%%% case common_functions_34
c = cellslices(1:6, [1 4], [2 6]); disp(c{2})
%%%% case common_functions_35
disp(cstrcat('a ', 'b'))
%%%% case common_functions_36
disp(sub2ind([3 4], 2, 3)); [r, c] = ind2sub([3 4], 8); disp([r c])
%%%% case common_functions_37
disp(factor(60)); [p, k] = factor(60); disp([p; k])
%%%% case common_functions_38
disp(int8(200)); disp(uint8(-3)); disp(int32(2.5)); disp(int16(-2.5))
%%%% case common_functions_39
disp(idivide(7, 2)); disp(idivide(7, 2, 'round')); disp(idivide(-7, 2, 'floor'))
%%%% case common_functions_40
disp(intmax('uint8')); disp(intmin('int8')); disp(isinteger(5))
%%%% case common_functions_41
disp(movmean([1 2 3 4 5], 3))
%%%% case common_functions_42
disp(movsum([1 2 3 4], [1 0]))
%%%% case common_functions_43
disp(movmax([1 3 2 5], 2, 'Endpoints', 'discard'))
%%%% case common_functions_44
disp(normalize([1 2 3]))
%%%% case common_functions_45
disp(normalize([2 4 6], 'range'))
%%%% case common_functions_46
disp(rescale([1 2 3], -1, 1))
%%%% case common_functions_47
[n, e] = histcounts([1 2 2 3 5], [0 2 4 6]); disp(n); disp(e)
%%%% case common_functions_48
disp(histcounts([1 2 3 4], 2))
%%%% case common_functions_49
b = besselh(0, 1, 1); printf('%.4f %.4f\n', real(b), imag(b))
%%%% case common_functions_50
[s, k] = sort([3 1 4 1 5], 'descend'); disp(s); disp(k)
%%%% case common_functions_51
disp(sort([3 1; 2 4], 2, 'descend'))
%%%% case common_functions_52
x = [3 1 4 1 5 9]; disp(find(x > 2, 2)); disp(find(x > 2, 2, 'last'))
%%%% case common_functions_53
[r, c] = find([0 1; 1 0]); disp([r c])
%%%% case common_functions_54
disp(round(pi, 2)); disp(round(1234.5, -2)); disp(round(123.456, 2, 'significant'))
%%%% case common_functions_55
A = magic(3); disp(sum(A, 'all')); disp(max(A, [], 'all')); disp(mean(A, 'all'))
%%%% case common_functions_56
disp(diff([1 4 9 16], 2)); disp(diff([1 2; 4 8], 1, 2))
%%%% case common_functions_57
disp(interp1([1 2 3], [10 20 30], 2.4, 'nearest')); disp(interp1([1 2], [1 2], 3, 'linear', 0))
%%%% case common_functions_58
disp(interp1([1 2], [1 2], 3, 'linear', 'extrap'))
%%%% case common_functions_59
disp(mat2str([pi 1; 2 exp(1)], 3))
%%%% case common_functions_60
disp(num2str([1.5 2.25])); disp(num2str([10 200])); disp(num2str([1 NaN 3]))
%%%% case core_batch_1
disp(bitand(12, 10)); disp(bitor(12, 10)); disp(bitxor(12, 10)); disp(bitshift(1, 3))
%%%% case core_batch_2
disp(bitget(5, 1:3)); disp(bitset(0, 2))
%%%% case core_batch_3
disp(asind(1)); disp(acosd(0)); disp(pow2(3)); disp(signbit(-2))
%%%% case core_batch_4
[n, d] = rat(0.75); printf('%d/%d\n', n, d)
%%%% case core_batch_5
disp(perms([1 2 3]))
%%%% case core_batch_6
disp(tand(90)); disp(tand(45))
%%%% case core_batch_7
disp(sqrtm([4 0; 0 9]))
%%%% case core_batch_8
disp(rref([1 2; 3 4]))
%%%% case core_batch_9
disp(pascal(3))
%%%% case core_batch_10
disp(invhilb(2))
%%%% case core_batch_11
disp(hadamard(2))
%%%% case core_batch_12
x = linsolve([2 0; 0 4], [2; 8]); disp(x')
%%%% case core_batch_13
printf('%.4f\n', logm(expm([1 2; 0 3])))
%%%% case core_batch_14
disp(gradient([1 4 9 16]))
%%%% case core_batch_15
disp(accumarray([1; 2; 1], [10; 20; 30])')
%%%% case core_batch_16
disp(nonzeros([0 3; 4 0])')
%%%% case core_batch_17
disp(cat(1, [1 2], [3 4]))
%%%% case core_batch_18
disp(lookup([1 2 3], [0.5 2.5 9]))
%%%% case core_batch_19
disp(issorted([1 2 2 5])); disp(iqr([1 2 3 4]))
%%%% case core_batch_20
disp(skewness([1 2 3]))
%%%% case file_io_1
definitely_not_a_function_xyz(1)
%%%% case function_handles_1
f = @sin
%%%% case function_handles_2
f = @(x) x.^2 + 1
%%%% case function_handles_3
f = @(x) x.^2 + 1; disp(f(3))
%%%% case function_handles_4
a = 2; f = @(x, y) a*x + y; a = 100; disp(f(3, 1))
%%%% case function_handles_5
f = @() 42; disp(f())
%%%% case function_handles_6
g = @max; [m, i] = g([3 9 2]); printf('%d %d\n', m, i)
%%%% case function_handles_7
function y = sq(x)
 y = x * x;
end
f = @sq; disp(f(5))
%%%% case function_handles_8
f = @(v) v(end); disp(f([4 5 6]))
%%%% case function_handles_9
f = @(x) x + 1; g = @(x) f(x) * 2; disp(g(1))
%%%% case function_handles_10
disp(feval(@plus, 2, 3)); disp(feval('minus', 5, 1))
%%%% case function_handles_11
disp(func2str(@(x) sin(x) + 1)); disp(func2str(@cos))
%%%% case function_handles_12
f = str2func('@(t) 3*t'); disp(f(2)); g = str2func('sqrt'); disp(g(16))
%%%% case function_handles_13
f = @sin; disp(is_function_handle(f)); disp(is_function_handle(1)); disp(class(f)); disp(isa(f, 'function_handle'))
%%%% case function_handles_14
disp(arrayfun(@(x) x^2, [1 2; 3 4]))
%%%% case function_handles_15
[m, i] = arrayfun(@(v) max([v 0 2*v]), [1 2]); disp([m; i])
%%%% case function_handles_16
disp(bsxfun(@plus, [1; 2], [10 20]))
%%%% case function_handles_17
f = @(x) x; f(1, 2)
%%%% case function_handles_18
f = @sin; f + 1
%%%% case function_handles_19
arrayfun(@(x) [x x], 1:3)
%%%% case function_handles_20
disp(quad(@(x) x.^2, 0, 3))
%%%% case function_handles_21
disp(quadgk(@(x) exp(-x.^2), -Inf, Inf))
%%%% case function_handles_22
disp(integral(@(x) 1 ./ x, 1, e))
%%%% case function_handles_23
disp(quadl(@(x) cos(x), 0, pi/2))
%%%% case function_handles_24
disp(quadv(@(x) [x, 2*x], 0, 1))
%%%% case function_handles_25
disp(dblquad(@(x, y) x .* y, 0, 1, 0, 2))
%%%% case function_handles_26
disp(integral2(@(x, y) x + y, 0, 1, 0, 1))
%%%% case function_handles_27
disp(triplequad(@(x, y, z) x + 0*y + 0*z, 0, 1, 0, 1, 0, 1))
%%%% case function_handles_28
disp(fzero(@(x) x^2 - 2, [0 2]))
%%%% case function_handles_29
disp(fminbnd(@(x) (x - 1)^2, -3, 3))
%%%% case function_handles_30
x = fminsearch(@(v) (v(1) - 1)^2 + (v(2) + 2)^2, [0 0]); printf('%.2f %.2f\n', x)
%%%% case function_handles_31
x = fsolve(@(v) [v(1) + v(2) - 3; v(1) - v(2) - 1], [0; 0]); printf('%.3f %.3f\n', x)
%%%% case function_handles_32
x = lsqnonneg([1 0; 0 1], [1; -1]); disp(x')
%%%% case function_handles_33
[t, y] = ode45(@(t, y) -y, [0 1], 1); printf('%.4f %.3f\n', t(end), y(end))
%%%% case function_handles_34
[t, y] = ode23(@(t, y) [y(2); -y(1)], [0 pi], [0; 1]); printf('%.2f %.2f\n', y(end, 1), y(end, 2))
%%%% case function_handles_35
disp(plus(1, 2)); disp(mtimes([1 2], [3; 4])); disp(uminus(3)); disp(not(0))
%%%% case function_handles_36
disp(accumarray([1; 2; 1], [10; 20; 30], [], @max))
%%%% case function_handles_37
disp(accumarray([1; 3], [5; 6], [4 1], [], -1)')
%%%% case function_handles_38
disp(issorted([3 2 1], 'descend')); disp(issorted([1 2; 1 3], 'rows'))
%%%% case function_handles_39
disp(moment([1 2 3 4], 2, 'r'))
%%%% case function_handles_40
disp(lookup([1 2 3], [2 5], 'm'))
%%%% case function_handles_41
disp(rat(pi)); disp(rat(0.75))
%%%% case function_handles_42
printf('%.4f\n', gammainc(1, 2, 'upper') + gammainc(1, 2))
%%%% case function_handles_43
printf('%.4f\n', betainc(0.5, 2, 3, 'upper'))
%%%% case function_handles_44
printf('%.6f\n', erf(0.5), erfinv(erf(0.3)), gammaln(5), beta(2, 3))
%%%% case function_handles_45
printf('%.6f\n', psi(1), expint(1), bincoeff(5, 2))
%%%% case function_handles_46
[k, e] = ellipke(0); printf('%.6f %.6f\n', k, e)
%%%% case function_handles_47
disp(legendre(1, 0.5)')
%%%% case interpreter_1
x = 5
y = [1 2; 3 4]
z = 2.5;
z
%%%% case interpreter_2
disp(pi)
disp('hi')
disp([1 2 3])
%%%% case interpreter_3
printf('%d-%s\n', 3, 'a'); fprintf('%5.2f\n', pi); fprintf(1, 'x=%d\n', 2);
%%%% case interpreter_4
3 + 4
%%%% case interpreter_5
s = sprintf('%d,', [1 2 3]); disp(s)
%%%% case interpreter_6
disp(num2str(pi)); disp(num2str(42)); disp(['a=' num2str(1.5)])
%%%% case interpreter_7
x = 3; if x > 5, disp('big'), elseif x > 2, disp('mid'), else, disp('small'), end
%%%% case interpreter_8
s = 0; for i = 1:5, s += i; end; disp(s)
%%%% case interpreter_9
i = 0; while true, i++; if i >= 3, break; end, end, disp(i)
%%%% case interpreter_10
n = 0; for i = 1:10
 if mod(i,2)==0, continue; end
 n = n + i;
end
disp(n)
%%%% case interpreter_11
k = 0; do k = k + 1; until k >= 3
disp(k)
%%%% case interpreter_12
switch 'b'
case 'a'
 disp(1)
case {'b','c'}
 disp(2)
otherwise
 disp(3)
end
%%%% case interpreter_13
for v = [1 2; 3 4], disp(v'), end
%%%% case interpreter_14
x = 5; y = (x > 3) && (x < 10) || false; disp(y)
%%%% case interpreter_15
a = [1 2; 3 4]; b = a * a; disp(b)
%%%% case interpreter_16
disp([1 2 3] .* [4 5 6])
disp([1 2 3]')
disp(2 ^ 10)
disp(-2^2)
%%%% case interpreter_17
a = [4 3; 6 3]; disp(det(a)); disp(a \ [1; 2])
%%%% case interpreter_18
x = 1:5; disp(sum(x)); disp(mean(x)); disp(max(x)); disp(numel(x))
%%%% case interpreter_19
x = [3 1 2]; [m, i] = max(x); printf('%d %d\n', m, i);
%%%% case interpreter_20
disp(mod(-1, 3)); disp(rem(-1, 3)); disp(floor(2.7)); disp(round(2.5)); disp(abs(-3))
%%%% case interpreter_21
A = eye(2) * 3; disp(A); disp(zeros(1,3)); disp(linspace(0,1,3))
%%%% case interpreter_22
disp(size(ones(2,3)))
[r,c] = size(ones(2,3)); disp(r*10+c)
%%%% case interpreter_23
a = [10 20 30]; disp(a(2)); disp(a(end)); disp(a(2:3)); disp(a([1 end]))
%%%% case interpreter_24
a = magic(3); disp(a(2,:)); disp(a(:,1)'); disp(a(end,end))
%%%% case interpreter_25
x = []; for i = 1:3, x(end+1) = i^2; end; disp(x)
%%%% case interpreter_26
a = zeros(2); a(2,2) = 7; a(1,:) = [1 2]; disp(a)
%%%% case interpreter_27
a = 1:5; a(a > 2) = 0; disp(a); b = a(a == 0); disp(numel(b))
%%%% case interpreter_28
a = 1:5; a(2) = []; disp(a)
%%%% case interpreter_29
s = 'hello'; disp(s(1)); disp(s(end:-1:1)); disp(length(s))
%%%% case interpreter_30
printf('%.4f %.4f %.4f\n', sin(pi/2), cos(0), tan(pi/4));
%%%% case interpreter_31
printf('%.4f\n', atan2(1, 1) * 4); printf('%.1f\n', sind(30)); printf('%.4f\n', asin(1));
%%%% case interpreter_32
x = sin(linspace(0, pi, 3)); printf('%.2f ', x); printf('\n');
%%%% case interpreter_33
function r = f()
 r = f();
end
f()
%%%% case interpreter_34
function r = d(a, b)
 if nargin < 2, b = 10; end
 r = a + b;
end
disp(d(1)); disp(d(1, 2))
%%%% case interpreter_35
try
 error('boom %d', 3);
catch err
 disp(err.message);
end
%%%% case interpreter_36
try, x = [1 2 3](7); catch e, disp('caught'), end
%%%% case interpreter_37
undefined_fn(1)
%%%% case interpreter_38
[1 2 3] + [1 2]
%%%% case interpreter_39
x = 1 +
%%%% case interpreter_40
error('custom: %s', 'bad')
%%%% case interpreter_41
plot(1:3, 1:2)
%%%% case interpreter_42
print('x.png')
%%%% case interpreter_43
x = 5;
type x
%%%% case interpreter_44
type sin
type('disp')
%%%% case interpreter_45
function r = f(a)
  r = a + 1;
end
type f
%%%% case interpreter_46
s = type('pi'); printf('%d', ischar(s));
%%%% case interpreter_47
type nosuchthing
%%%% case interpreter_48
z = 3 + 4i
%%%% case interpreter_49
printf('%g %g', abs(3+4i), angle(1i))
%%%% case interpreter_50
w = [1+2i, 3-1i]; disp(w'); disp(real(w .* w))
%%%% case interpreter_51
disp(1i^2); disp(sqrt(-4)); x = (1+2i) * (1-2i)
%%%% case interpreter_52
v = zeros(1,2); v(2) = 2i; disp(v); v(2) = 0; disp(isreal(v))
%%%% case interpreter_53
y = fft([1 2 3 4]); disp(y); disp(ifft(y))
%%%% case interpreter_54
disp(max([1i 2])); [m, k] = min([3i, -2, 1 + 1i]); disp(m); disp(k)
%%%% case interpreter_55
[1+1i 2] ^ 2
%%%% case interpreter_56
printf('%g %g', eig([2 1; 1 2]))
%%%% case interpreter_57
e = eig([0 1; -1 0]); printf('%g %g %g', real(e(1)), imag(e(1)), imag(e(2)))
%%%% case interpreter_58
disp(rank([1 2; 2 4])); disp(svd([3 0; 0 4]))
%%%% case interpreter_59
printf('%.6f', expm([0 pi; -pi 0])(1, 1))
%%%% case interpreter_60
disp(det([1+1i 2; 3 4]))
%%%% case interpreter_61
chol([1 2; 2 1])
%%%% case interpreter_62
eig([1 2 3])
%%%% case interpreter_63
lu()
%%%% case interpreter_64
a = 1; bb = [1 2 3];
who
whos
printf('%d %d\n', exist('a'), exist('zz'));
clear a
printf('%d\n', exist('a'));
clear
printf('%d\n', exist('bb'));
%%%% case numeric_ext_1
pp = spline(0:3, [0 1 8 27]); disp(pp.form); disp(pp.pieces); disp(ppval(pp, 1.5))
%%%% case numeric_ext_2
pp = pchip(0:2, [0 1 1]); disp(ppval(pp, [0 2]))
%%%% case numeric_ext_3
q = ppint(mkpp([0 1], [1 0])); disp(ppval(q, 1))
%%%% case numeric_ext_4
d = ppder(mkpp([0 2], [1 0 0])); disp(ppval(d, 2))
%%%% case numeric_ext_5
[x, p, n, k, d] = unmkpp(mkpp([0 1 2], [1 2; 3 4])); disp([n k d]); disp(x)
%%%% case numeric_ext_6
r = roots([1 0 1]); disp(iscomplex(r)); disp(round(imag(r))')
%%%% case numeric_ext_7
disp(roots([1 -3 2]))
%%%% case numeric_ext_8
[x, obj, info] = sqp([1; 1], @(x) (x(1) - 2)^2 + (x(2) + 1)^2); printf('%.4f %.4f %d\n', x, info)
%%%% case numeric_ext_9
x = sqp([0; 0], @(x) x(1)^2 + x(2)^2, @(x) x(1) + x(2) - 1); printf('%.4f %.4f\n', x)
%%%% case numeric_ext_10
A = [4 1; 1 3]; [x, flag] = pcg(@(v) A * v, [1; 2]); printf('%.5f %.5f %d\n', x, flag)
%%%% case numeric_ext_11
A = [4 1; 1 3]; x = gmres(@(v) A * v, [1; 2]); printf('%.5f %.5f\n', x)
%%%% case numeric_ext_12
A = [4 1; 1 3]; x = bicgstab(A, [1; 2], 1e-10, 10, @(v) v ./ diag(A)); printf('%.5f %.5f\n', x)
%%%% case plotting_1
plot(1:3, 'LineWidth')
%%%% case plotting_2
plot(1:3, 1:3, 'Color', 'nocolor')
%%%% case plotting_3
[x, y] = fplot(@(t) max(t, 0), [-1 1]); printf('%d %d %g\n', numel(x), size(y, 1), y(end));
%%%% case plotting_4
function y = sq(x)
 y = x * x;
end
[x, y] = fplot('sq', [0 3]); disp(y(end))
%%%% case plotting_5
[nn, xx] = hist([1 2 2 3 3 3], 3); disp(nn); disp(xx)
%%%% case plotting_6
nn = hist([1 2 2 5], [1 5]); disp(nn)
%%%% case plotting_7
n = histogram([1 1 2 9], 2); disp(n)
%%%% case plotting_8
c = contour([0 1; 1 2], [1 1]); disp(size(c, 1)); disp(c(1, 1))
%%%% case plotting_9
m = colormap('hot'); disp(size(m)); g = gray(3); disp(g(2, :))
%%%% case plotting_10
clim([1 5]); c = caxis; disp(c)
%%%% case plotting_11
plot([0 3], [0 7]); a = axis; disp(a)
%%%% case plotting_12
plot(1:3); axis([0 4 -1 5]); disp(xlim); disp(ylim)
%%%% case plotting_13
plot(1:3); xlim([2 3]); xticks([2 2.5 3]); disp(xticks)
%%%% case plotting_14
plot(1:3); axis equal; axis tight; axis square; axis off; axis on; axis auto; axis ij; axis xy; box('off'); grid minor; hold all; hold off;
%%%% case plotting_15
axis('sideways')
%%%% case plotting_16
figure(3); disp(gcf); h = gca; disp(h > 0); disp(ishold); hold on; disp(ishold)
%%%% case plotting_17
h = plot(1:3); disp(isscalar(h)); clf; drawnow; close all; disp(1)
%%%% case plotting_18
plot(1:3); print('-dpng', 'out.png')
%%%% case plotting_19
plot(1:3); saveas(1, 'out.pdf')
%%%% case plotting_20
surf(1i * ones(3))
%%%% case sets_roots_1
disp(unique('hello'))
%%%% case sets_roots_2
unique([1 2], 'first', 'last')
%%%% case sets_roots_3
unique([1 2], 'bogus')
%%%% case sets_roots_4
[u, i, j] = unique({'b', 'a', 'b'}); printf('%s %s|', u{:}); disp(size(u)); disp(mat2str(i)); disp(mat2str(j))
%%%% case sets_roots_5
u = unique({'z'; 'y'; 'z'}, 'stable'); printf('%s ', u{:}); disp(size(u))
%%%% case sets_roots_6
disp(intersect('hello', 'world')); disp(setdiff('abc', 'b'))
%%%% case sets_roots_7
intersect([1 2], [1 2 3], 'rows')
%%%% case sets_roots_8
c = setdiff({'a', 'b', 'c'}, {'b'}); printf('%s ', c{:}); disp('')
%%%% case sets_roots_9
[c, ia, ib] = intersect({'x', 'y', 'z'}, {'z', 'x'}); printf('%s ', c{:}); disp(mat2str([ia ib]))
%%%% case sets_roots_10
c = union('abc', {'d'}); printf('%s ', c{:}); disp(numel(c))
%%%% case sets_roots_11
c = setxor({'a', 'b'}, {'b', 'c'}); printf('%s ', c{:}); disp('')
%%%% case sets_roots_12
union({'a'}, [1 2])
%%%% case sets_roots_13
intersect({'a'}, {'a'}, 'rows')
%%%% case sets_roots_14
c = powerset([2 1 2]); disp(size(c)); disp(isempty(c{1})); disp(mat2str(c{4}))
%%%% case sets_roots_15
c = powerset({'b', 'a'}); disp(numel(c)); printf('%s ', c{4}{:}); disp('')
%%%% case sets_roots_16
c = powerset([1 2; 3 4], 'rows'); disp(size(c)); disp(mat2str(c{4}))
%%%% case sets_roots_17
disp(numel(powerset([])))
%%%% case sets_roots_18
uniquetol([1 2], 'Bogus', 1)
%%%% case sets_roots_19
disp(exist('powerset') == exist('unique'))
%%%% case sets_roots_20
z = sort(polyeig(2, -3, 1)); printf('%.6f ', z); disp('')
%%%% case sets_roots_21
z = polyeig(1, 0, 1); disp(iscomplex(z)); printf('%.6f ', sort(imag(z))); disp('')
%%%% case sets_roots_22
[v, z] = polyeig([2 0; 0 3], eye(2)); disp(size(v)); disp(max(abs(v)))
%%%% case sets_roots_23
polyeig([1 2], [1 2])
%%%% case sets_roots_24
p = poly(roots([1 -2 5])); disp(isreal(p)); printf('%.6f ', p); disp('')
%%%% case sets_roots_25
r = sort(roots([0 0 1 -3 0])); disp(r')
%%%% case sets_roots_26
p = poly([1i, 2]); disp(iscomplex(p))
%%%% case sets_roots_27
roots([1 Inf])
%%%% case sets_roots_28
[x, fval, info, out] = fzero(@(x) x^2 - 2, [0 2]); printf('%.6f %d %d %d\n', x, info, out.iterations > 0, out.funcCount > 0); disp(out.bracketx(1) <= x && x <= out.bracketx(2)); disp(numel(out.brackety))
%%%% case sets_roots_29
[x, f, e, o] = fminsearch(@(x) (x - 1)^2, 0); disp(o.algorithm)
%%%% case sets_roots_30
[x, f, e, o] = fminbnd(@(x) (x - 1)^2, 0, 3); disp(isfield(o, 'funcCount'))
%%%% case sets_roots_31
[x, f, e, o] = fminunc(@(x) sum((x - 2).^2), [0 0]); disp(isfield(o, 'successful'))
%%%% case sets_roots_32
[x, f, e, o] = fsolve(@(x) x - 3, 0); disp(o.iterations >= 0)
%%%% case strings_regexp_1
c = strsplit('a,b,,c', ','); disp(numel(c)); disp(c{3})
%%%% case strings_regexp_2
c = strsplit('a,b,,c', ',', 'CollapseDelimiters', false); disp(numel(c)); disp(isempty(c{3}))
%%%% case strings_regexp_3
c = strsplit('a1b22c', '\d+', 'DelimiterType', 'RegularExpression'); disp(strjoin(c, '-'))
%%%% case strings_regexp_4
disp(strjoin({'x', 'y', 'z'}))
%%%% case strings_regexp_5
[t, r] = strtok('  hello world'); printf('[%s][%s]\n', t, r)
%%%% case strings_regexp_6
c = ostrsplit('a:b;c', ':;'); disp(c{3})
%%%% case strings_regexp_7
disp(substr('hello', 2, 3)); disp(index('abcabc', 'b')); disp(rindex('abcabc', 'b'))
%%%% case strings_regexp_8
[s, e] = regexp('hello world', 'o'); disp([s; e])
%%%% case strings_regexp_9
[tok, mat] = regexp('ab12cd345', '(\d)(\d)', 'tokens', 'match'); disp(mat{2}); disp(tok{2}{1})
%%%% case strings_regexp_10
disp(regexp('abc', 'b', 'match', 'once'))
%%%% case strings_regexp_11
n = regexp('key=val', '(?<k>\w+)=(?<v>\w+)', 'names'); disp(n.v)
%%%% case strings_regexp_12
p = regexp('aXbXc', 'X', 'split'); disp(p{3})
%%%% case strings_regexp_13
disp(regexpi('ABC', 'b', 'match'){1})
%%%% case strings_regexp_14
disp(regexprep('abc', '(\w)', '<$1>'))
%%%% case strings_regexp_15
c = regexprep({'a1', 'b2'}, '\d', '#'); disp(c{2})
%%%% case strings_regexp_16
m = regexp({'a1', 'b22'}, '\d+', 'match'); disp(m{2}{1})
%%%% case strings_regexp_17
regexp('a', 'a', 'bogus')
%%%% case strings_regexp_18
disp(dec2bin(5)); disp(dec2bin(5, 6)); disp(dec2hex(255))
%%%% case strings_regexp_19
d = dec2bin([1 2 3]); disp(d{3})
%%%% case strings_regexp_20
disp(dec2base(10, 3)); disp(base2dec('101', 3))
%%%% case strings_regexp_21
disp(bin2dec('101')); disp(hex2dec({'FF', '10'}))
%%%% case strings_regexp_22
disp(strcmp({'a', 'b', 'a'}, 'a'))
%%%% case strings_regexp_23
disp(strcmpi({'A', 'b'}, {'a', 'B'}))
%%%% case strings_regexp_24
disp(strncmp({'abc', 'abd', 'x'}, 'abz', 2))
%%%% case strings_regexp_25
u = upper({'ab', 'c'}); disp(u{1})
%%%% case strings_regexp_26
t = strtrim({' a ', 'b  '}); printf('[%s]', t{:}); disp('')
%%%% case strings_regexp_27
r = strrep({'aa', 'ba'}, 'a', 'x'); disp(r{2})
%%%% case strings_regexp_28
c = cellstr('abc  '); disp(numel(c{1}))
%%%% case strings_regexp_29
disp(validatestring('app', {'apple', 'pear'}))
%%%% case strings_regexp_30
validatestring('x', {'apple', 'pear'})
%%%% case strings_regexp_31
disp(numel(deblank('hi   ')))
%%%% case strings_regexp_32
disp(numel(do_string_escapes('a\nb'))); disp(undo_string_escapes(char([97 10])))
%%%% case strings_regexp_33
disp(regexptranslate('escape', 'a.b'))
