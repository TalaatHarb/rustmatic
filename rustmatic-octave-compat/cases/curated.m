% Curated printed-output cases compared with GNU Octave by tests/printed_output.rs.
% Same format as rustmatic-script/tests/parity/*.m; names must start with `curated_`.
%%%% case curated_scalar_display
x = 5
y = -2.5
z = pi
%%%% case curated_matrix_display
A = [1 2; 3 4]
B = [1.5 -2; 0 100]
%%%% case curated_empty_display
e = []
%%%% case curated_string_display
s = 'hello'
disp(s)
%%%% case curated_ans
3 + 4
%%%% case curated_colon
r = 1:5
%%%% case curated_printf
printf('%d %5.2f %s\n', 3, pi, 'abc');
fprintf('%g %g\n', 1e-7, 123456789);
fprintf('%e\n', 12345.678);
fprintf('[%6.3f]\n', [1 2; 3 4]);
%%%% case curated_num2str
disp(num2str(pi)); disp(num2str(42)); disp(mat2str([1 2; 3 4.5]))
%%%% case curated_disp
disp(7); disp([1 2 3]); disp(-0.5)
%%%% case curated_rounding
disp(round(-2.5)); disp(fix(-2.7)); disp(mod(-7, 3)); disp(rem(-7, 3)); disp(mod(5, 0))
%%%% case curated_variance_normalization
disp(var([1 3], 0)); disp(var([1 3], 1)); disp(std([1 3], 0)); disp(std([1 3], 1))
%%%% case curated_complex_covariance
disp(cov([1+2i; 3i]))
%%%% case curated_inf_nan
disp(1 / 0); disp(-1 / 0); disp(0 / 0); disp(isnan([1 NaN]))
%%%% case curated_control_flow
s = 0; for k = 1:10, if mod(k, 2), s = s + k; end, end, disp(s)
k = 0; while k < 3, k = k + 1; end, disp(k)
switch 'b', case 'a', disp(1); case {'b', 'c'}, disp(2); otherwise, disp(3); end
%%%% case curated_function
function y = sq(x)
  y = x .^ 2;
end
disp(sq(1:4))
%%%% case curated_try_catch
try
  error('myid:sub', 'custom %d', 3);
catch err
  disp(err.message); disp(err.identifier);
end
%%%% case curated_strings
disp(upper('abc')); disp(strrep('a-b-c', '-', '+')); disp(strtrim('  x  ')); disp(num2str(numel(strsplit('a,b,c', ','))))
%%%% case curated_undefined_error
disp(1)
undefined_thing_xyz + 1
