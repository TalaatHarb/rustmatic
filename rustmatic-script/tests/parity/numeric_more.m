% Parity cases for rustmatic::numeric_more and interp_numeric_more.rs.
%%%% case numeric_more_1
[m, f, c] = mode([3 1 3 1 2; 5 5 6 7 7], 2);
printf('%d ', m, f); printf('\n');
printf('%d %d\n', size(c));
printf('%d ', c{1}, c{2}); printf('\n');
[m, f, c] = mode([1 4; 2 4; 2 5]);
printf('%d ', m, f, c{1}, c{2}); printf('\n');
[m, f, c] = mode([]);
disp([size(m) size(f) size(c)]);
try, [m, f, c] = mode({1}); catch e, disp(e.message); end
try, [m, f, c] = mode([1 2], 1.5); catch e, disp(e.message); end
%%%% case numeric_more_2
z = [1 4 2 8; 3 9 5 1; 7 2 6 4; 0 5 3 11; 2 2 8 1];
xi = [1 1.5 2.25 3.9 4]; yi = [1 1.5 2.6 4.2 5]';
methods = {'nearest', 'linear', 'pchip', 'cubic', 'spline', '*Lin', 'CUB'};
for k = 1:numel(methods)
  r = interp2(z, xi, yi, methods{k});
  printf('%s\n', methods{k}); printf('%.5f %.5f %.5f %.5f %.5f\n', r' + 1e-9);
end
printf('%.6f ', interp2(1:4, 5:-1:1, z, [1.2 9 3.3], [1.4 2 0], 'cubic', -1)); printf('\n');
printf('%.6f ', interp2(1:4, 5:-1:1, z, [1.2 5], [1.4; 0], 'spline')); printf('\n');
printf('%.6f ', interp2(1:4, 5:-1:1, z, [1.2 5], [1.4; 0], 'spline', 7)); printf('\n');
printf('%.6f ', interp2([1 2; 3 5], 2, 'linear'), interp2([1 2; 3 5], 1, 'pchip')); printf('\n');
printf('%d ', isnan(interp2(z, [0 2 4], [1 1 9], 'nearest'))); printf('\n');
try, interp2(z, 1, 1, 'foo'); catch e, disp(e.message); end
try, interp2(z, 1, 1, 'linear', []); catch e, disp(e.message); end
try, interp2(z, [1 2 3], [1 3 2], 'spline'); catch e, disp(e.message); end
%%%% case numeric_more_3
a = [1 2 3; 4 5 6; 7 8 10]; b = [1 -1; 2 0.5];
shapes = {'full', 'same', 'valid'};
for k = 1:3
  r = conv2(a, b, shapes{k}); s = conv2([1 2 1], [1; 3], a, shapes{k});
  printf('%d %d:', size(r)); printf(' %.4f', r); printf('\n');
  printf('%d %d:', size(s)); printf(' %.4f', s); printf('\n');
end
r = conv2([1+2i 3], [1 1i], 'full');
printf('%.4f %.4f\n', [real(r); imag(r)]);
printf('%d ', convn(a, b, 'valid')); printf('\n');
try, conv2(a, b, 'foo'); catch e, disp(e.message); end
try, conv2(a, b, a, 'same'); catch e, disp(e.message); end
%%%% case numeric_more_4
pp = mkpp([0 1 3 4], [1 2 3; 0 1 5; 2 2 2; 3 1 1; 1 0 1; 5 5 5], 2);
disp(ppjumps(pp));
x = 0:0.5:5; y = sin(x);
pp = splinefit(x, y, 3);
printf('%s %d %d %d\n', pp.form, pp.pieces, pp.order, pp.dim);
printf('%.6f ', pp.breaks); printf('\n');
printf('%.6f %.6f %.6f %.6f\n', pp.coefs');
pp = splinefit(x, [y; x.^2], [0 1 2.5 5], 'order', 2);
printf('%.6f %.6f %.6f\n', pp.coefs');
printf('%.6f ', ppval(splinefit(x, y, [5 0 2.5], 'order', 0), [1 3])); printf('\n');
pp = splinefit(x, y, 3, 'periodic', true);
printf('%.6f %.6f %.6f %.6f\n', pp.coefs');
try, ppjumps(1); catch e, disp(e.message); end
try, splinefit(x, 1:3, 2); catch e, disp(e.message); end
try, splinefit(x, y, 2, 'foo', 1); catch e, disp(e.message); end
%%%% case numeric_more_5
polyout([1 -2 3]);
polyout([1 -2.123456 0], 'x');
polyout([-1 1+2i -1-2i 1.23456i], 'z');
polyout(5);
s = polyout([2 0 -1e6], 'x')
try, polyout([1 2; 3 4]); catch e, disp(e.message); end
try, polyout([1 2], 3); catch e, disp(e.message); end
%%%% case numeric_more_6
printf('%.6f\n', quadcc(@(x) 1 ./ sqrt(x), 0, 1));
printf('%.6f\n', quadcc(@(x) exp(-x .^ 2), -Inf, Inf));
printf('%.6f\n', quadcc(@(x) sin(x) ./ x, -1, 1));
printf('%.6f\n', quadcc(@(x) abs(x - 0.3), 1, 0, [1e-12 1e-12], 0.3));
printf('%.6f\n', quadcc('sin', 0, pi, 1e-8));
[q, err, n] = quadcc(@(x) x' .^ 2, 0, 3, []);
printf('%.6f %d %d\n', q, err < 1e-6, n > 0);
try, quadcc(@(x) 1, 0, 1); catch e, disp(e.message); end
try, quadcc(@(x) x, 0, 1, -1); catch e, disp(e.message); end
try, quadcc(@(x) x, 0, 'a b'); catch e, disp(e.message); end
%%%% case numeric_more_7
quad_options
printf('%.6g\n', quad_options('abs'));
quad_options('rel tol', 1e-3);
quad_options('ABSOLUTE tolerance', 1e-4);
printf('%.6g ', quad_options('relative tolerance'), quad_options('a')); printf('\n');
printf('%.4f\n', quad(@(x) x .* sin(x), 0, 1));
try, quad_options(1); catch e, disp(e.message); end
%%%% case numeric_more_8
printf('%.8g ', gammainc([0 0.5 5 Inf], 2, 'scaledlower')); printf('\n');
printf('%.8g ', gammainc([0 0.5 5 1000 Inf], 2, 'ScaledUpper')); printf('\n');
printf('%.8g ', gammainc(1000, [1000 0 0.3 Inf], 'scaledupper')); printf('\n');
printf('%.8g ', gammainc([1 2; 3 4], [1 2; 3 4], 'upper')); printf('\n');
try, gammainc(1, 2, 'foo'); catch e, disp(e.message); end
try, gammainc([1 2], [1 2 3], 'scaledlower'); catch e, disp(e.message); end
z = expint([-1 -40 1+1i -5+5i -3-20i -15+15i 2 0.1i]);
printf('%.8g %.8g\n', [real(z); imag(z)]);
printf('%.8g ', expint([0 1 Inf])); printf('\n');
try, expint('a'); catch e, disp(e.message); end
%%%% case numeric_more_9
[u, s] = schur([1 2; -3 1], 'complex');
printf('%.6f ', abs(u), real(diag(s)), imag(diag(s)), abs(s(1, 2))); printf('\n');
[u, s] = schur([1 2; 3 4], 'complex');
printf('%.6f ', u, s(1, 1), s(1, 2), s(2, 2)); printf('\n');
a = [1 2 3; 4 5 6; 7 8 10];
[u, s] = schur(a, 'real');
printf('%d %d\n', norm(u * s * u' - a) < 1e-12, all(s([2 3 6]) == 0));
[u, s] = schur([1 1i 0; 2 1 3; 0 1 4i]);
printf('%d %d\n', norm(u * s * u' - [1 1i 0; 2 1 3; 0 1 4i]) < 1e-12, norm(u' * u - eye(3)) < 1e-12);
try, schur(a, 1); catch e, disp(e.message); end
try, schur([1 2 3], 'complex'); catch e, disp(e.message); end
%%%% case numeric_more_10
b = [1 2 0 0; 0 3 0 0; 4 5 6 1000; 7 8 .001 9];
opts = {'noperm', 'noscal', 'S', 'P'};
for k = 1:4
  [d, p, aa] = balance(b, opts{k});
  printf('%g ', d, p); printf('\n'); printf('%g ', aa); printf('\n');
end
[dd, aa] = balance(b, 'noperm');
disp(isequal(dd * aa, b * dd));
aa = balance([1 1000i; 0.001 2]);
printf('%g ', real(aa), imag(aa)); printf('\n');
try, balance([1 2 3], 'noperm'); catch e, disp(e.message); end
