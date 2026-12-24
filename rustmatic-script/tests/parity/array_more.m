%%%% case triangular_offsets
A = reshape(1:12, 3, 4);
disp(tril(A, -1))
disp(tril(A, 1))
disp(triu(A, 2))
disp(triu(A, -1))
%%%% case array_more_1
% complex pairing, rounding and reshaping
z = cplxpair([3+2i 3-1i 7 3+1i 3-2i -2]);
printf('%.4f %.4f\n', [real(z); imag(z)]);
r = roundb([1.5-2.5i, 0.5+3.5i]);
printf('%d %d\n', real(r(1)), imag(r(1)), real(r(2)) + 0, imag(r(2)));
v = vec([1+2i 3; 4 5i], 2);
disp(size(v)); disp(imag(v));
c = vec({1, 'ab'; 3, 4}, 2);
disp(size(c)); disp(c{3});
try, cplxpair([1+i 2]); catch e, disp(e.message); end
try, roundb('a'); catch e, disp(e.message); end
try, vec(1, 0); catch e, disp(e.message); end
%%%% case array_more_2
% accumdim reducers, fill values and complex data
A = [1 2; 3 4; 5 7];
disp(accumdim([1 3 1], A, 1, 4, @(x, d) prod(x, d), -1));
disp(accumdim([1 3 1], A, 1, 3, @max));
disp(accumdim([1 2 1], [1 5 3], 2, 2, @min));
z = accumdim([1 2 1], [1+i 2 3]);
printf('%d %d\n', [real(z); imag(z)]);
try, accumdim([1 2], [1 2; 3 4], 1, 2, @(x, d) 7); catch e, disp(e.message); end
try, accumdim([1 2], [1; 2; 3]); catch e, disp(e.message); end
try, accumdim([0 1], [1; 2]); catch e, disp(e.message); end
%%%% case array_more_3
% vector fields
[x, y] = meshgrid(0:2, 0:3);
disp(divergence(x, y, x.^2, 3*y));
[cz, v] = curl(x, y, -y, x);
disp(cz); disp(v);
d = divergence([1 2i; 3 4], [1 2; 3i 4]);
printf('%d %d\n', [real(d(:)).'; imag(d(:)).']);
try, divergence([1 2], [1 2 3]); catch e, disp(e.message); end
%%%% case array_more_4
% logspace limits
printf('%.6f\n', logspace(0, pi, 4));
printf('%.6f\n', logspace(-Inf, Inf, 3));
z = logspace(0, 1+1i, 3);
printf('%.6f %.6f\n', [real(z); imag(z)]);
try, logspace([1 2], 3); catch e, disp(e.message); end
%%%% case array_more_5
% random samplers: shapes and invalid parameters
disp(size(randp(3, 2, 5))); disp(size(randg([1 2 3]))); disp(size(randp(1, 3, 'double')));
disp(+isnan(randp([-1 NaN Inf 0]))); disp(+isnan(randg([-1 NaN Inf 0])));
try, randp([1 2], 3); catch e, disp(e.message); end
%%%% case array_more_6
% spfun, vectorize and nargchk
disp(full(spfun('sqrt', [4 0; 0 9])));
z = spfun(@(x) x * i, [1 0 2]);
disp(full(imag(z)));
disp(vectorize('x^2*y/z\w')); disp(vectorize('a.*b**2'));
f = vectorize(@(x) x^2*3);
disp(func2str(f)); disp(f([1 2]));
disp(nargchk(0, 1, 2)); disp(isempty(nargchk(0, 1, 1)));
s = nargchk(1, 2, 0, 'struct');
disp(s.message); disp(s.identifier); disp(size(nargchk(0, 1, 1, 'struct')));
try, spfun(@(x) [1; 2; 3], [1 0 1]); catch e, disp(e.message); end
try, vectorize(@sin); catch e, disp(e.message); end
try, nargchk(1, 0, 1); catch e, disp(e.message); end
%%%% case array_more_7
% which
q = 3;
which('q'); disp(which('q')); disp(isempty(which('no_such_name'))); which('no_such_name');
%%%% case array_more_8
% gallery outputs, complex parameters and errors
disp(gallery('MinIJ', 3));
[c, d, e] = gallery('dorr', 3, 1); printf('%.4f\n', c, d, e);
[v, b] = gallery('house', [3; 4]); printf('%.4f\n', v, b);
[A, b] = gallery('wilk', 3); disp(size(A)); disp(b.');
z = {gallery('pei', 2, 1i), gallery('jordbloc', 2, 1i), gallery('triw', [2 3], 1i), gallery('kms', 3, 0.5i), gallery('kahan', 3, 1+0.5i, 0), gallery('moler', 3, 1i), gallery('chow', 3, 1i), gallery('house', [1+2i; 3]), gallery('cauchy', [1+i 2]), gallery('orthog', 3, 3), gallery('smoke', 3), gallery('circul', [1 2i 3]), gallery('prolate', 3, 0.1+0.2i), gallery('toeppen', 4, 1i), gallery('tridiag', 3, 1i, 2, 3)};
for k = 1:numel(z)
  t = full(real(z{k})); u = full(imag(z{k}));
  printf('%d: %.5f %.5f\n', k, sum(sum(t .* reshape(1:numel(t), size(t)))) + 1e-9, sum(sum(u .* reshape(1:numel(u), size(u)))) + 1e-9);
end
try, gallery('foo', 3); catch e, disp(e.message); end
try, gallery('minij'); catch e, disp(e.message); end
try, gallery('hanowa', 3); catch e, disp(e.message); end
try, gallery('frank', 3, 'a'); catch e, disp(e.message); end
