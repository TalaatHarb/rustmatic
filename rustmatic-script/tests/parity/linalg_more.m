%%%% case linalg_more_1
% Cholesky updates
A = [4 1 2; 1 5 3; 2 3 6]; R = chol(A); x = [1; -1; 0.5];
R1 = cholupdate(R, x);
printf('%.6f\n', abs(R1'*R1 - A - x*x'))
[R2, err] = cholupdate(R1, x, '-');
printf('%.6f %d\n', norm(R2 - R), err)
[R2, err] = cholupdate(R, [9; 0; 0], '-');
printf('%.6f %d\n', norm(R2 - R), err)
try, cholupdate(R, [9; 0; 0], '-'); catch e, disp(e.message), end
try, cholupdate(R, x, '*'); catch e, disp(e.message), end
try, cholupdate(R, [1 2]); catch e, disp(e.message), end
[R3, err] = cholinsert(R, 2, [1; -9; 2; 1]);
disp(err), disp(size(R3))
try, cholinsert(R, 5, [1; 9; 2; 1]); catch e, disp(e.message), end
try, choldelete(R, 4); catch e, disp(e.message), end
try, cholshift(R, 1, 4); catch e, disp(e.message), end
%%%% case linalg_more_2
% standalone transpiler backend: real arguments only
R = [2 0.5 1; 0 3 1; 0 0 2]; A = R'*R; x = [1; -1; 0.5];
printf('%.6f\n', cholupdate(R, x), cholinsert(R, 2, [1; 9; 2; 1]), choldelete(R, 1), cholshift(R, 1, 3))
[Q1, R1] = qrupdate(eye(4), [R; 0 0 0], [1; 2; 0; 1], [1; -1; 2]);
printf('%.6f\n', Q1(:, 1), diag(R1))
[Q1, R1] = qrinsert(eye(3), R, 1, x);
printf('%.6f\n', Q1, R1)
[Q1, R1] = qrdelete(eye(3), R, 1);
printf('%.6f\n', Q1(:, 1), diag(R1))
[Q1, R1] = qrshift(eye(3), R, 3, 1);
printf('%.6f\n', Q1(:, 1), diag(R1))
L = [1 0 0; 0.5 1 0; 0.25 0.5 1];
[L1, U1] = luupdate(L, R, x, [1; 0; 1]);
printf('%.6f\n', L1, U1)
I = eye(3); P = I([3 1 2], :);
[L1, U1, P1] = luupdate(L, R, P, [1; -20; 3], [1; 2; 0]);
printf('%.6f\n', L1, U1)
disp(P1 * [1; 2; 3])
[u, h, nu] = krylov(A, x, 2);
printf('%.6f\n', u, h, nu)
[aa, bb, q, z] = qzhess(A, R);
printf('%d\n', norm(q*A*z - aa) < 1e-12, norm(q*R*z - bb) < 1e-12)
printf('%d\n', isdefinite(A), issymmetric(A), ishermitian(R), issymmetric(R, 5))
disp(commutation_matrix(2)), disp(duplication_matrix(2)), disp(sum(sum(hadamard(56))))
printf('%.6f\n', blkmm(A, R), dot(A, R), dot(A, R, 2))
%%%% case linalg_more_3
% QR row updates and errors
G = [1 2 3; 4 5 6; 7 8 10; 2 1 1];
[Q, R] = qr(G);
[Q1, R1] = qrinsert(Q, R, 2, [1 2 3], 'row');
disp(size(Q1)), disp(size(R1))
printf('%d\n', norm(Q1*R1 - [G(1,:); 1 2 3; G(2:4,:)]) < 1e-12)
[Q1, R1] = qrdelete(Q, R, 2, 'row');
printf('%d\n', norm(Q1*R1 - G([1 3 4], :)) < 1e-12)
[Q1, R1] = qrdelete(Q, R, 2, 'col');
printf('%d\n', norm(Q1*R1 - G(:, [1 3])) < 1e-12)
try, qrinsert(Q, R, 2, [1 2 3], 'diag'); catch e, disp(e.message), end
try, qrinsert(Q, R, 6, [1; 2; 3; 4]); catch e, disp(e.message), end
try, qrdelete(Q, R, 7, 'row'); catch e, disp(e.message), end
try, qrupdate(Q, R, [1; 2], [1; 2; 3]); catch e, disp(e.message), end
try, qrshift(Q, R, 0, 1); catch e, disp(e.message), end
[L, U] = lu(G(1:3, :));
try, luupdate(L, U, [1; 2], [1; 2; 3]); catch e, disp(e.message), end
%%%% case linalg_more_4
% krylov, qzhess
A = [4 1 2 0; 1 5 3 1; 2 3 6 2; 0 1 2 7]; B = [2 1 0 1; 1 3 1 2; 5 1 1 1; 1 1 1 9];
[u, h, nu] = krylov(A, [1; 2; 3; 4], 3);
disp(nu)
printf('%.6f\n', norm(u'*u - eye(nu)) < 1e-12, norm(u'*A*u - h) < 1e-12)
[aa, bb, q, z] = qzhess(A, B);
printf('%d\n', norm(q*A*z - aa) < 1e-12, norm(q*B*z - bb) < 1e-12, aa(3, 1) == 0 && aa(4, 2) == 0, bb(2, 1) == 0 && bb(4, 3) == 0)
try, krylov([1 2], 1, 1); catch e, disp(e.message), end
try, qzhess([1 2; 3 4], 1); catch e, disp(e.message), end
%%%% case linalg_more_5
% rsf2csf, svd_driver
S = [0 1 2; -4 0 1; 0 0 3];
[U, T] = rsf2csf(eye(3), S);
printf('%.6f %.6f\n', [real(diag(T)) imag(diag(T))]')
printf('%d\n', norm(U*T*U' - S) < 1e-12, T(2, 1) == 0)
[U, T] = rsf2csf(eye(2), [1 2; 0 3]);
disp(U), disp(T)
try, rsf2csf(eye(2), eye(3)); catch e, disp(e.message), end
try, rsf2csf(1i, 1); catch e, disp(e.message), end
disp(svd_driver())
old = svd_driver('gesdd');
disp(old), disp(svd_driver())
svd_driver(old);
disp(svd_driver())
try, svd_driver('foo'); catch e, disp(e.message), end
try, svd_driver(1); catch e, disp(e.message), end
%%%% case linalg_more_6
% matrix_type
disp(matrix_type([1 2; 0 3]))
disp(matrix_type([1 0; 2 3]))
disp(matrix_type([2 1; 1 2]))
disp(matrix_type([1 2; 3 4]))
disp(matrix_type([2 1i; -1i 2]))
disp(matrix_type([1 2 3]))
disp(matrix_type(5))
disp(matrix_type([1 2; 2 1]))
disp(matrix_type([1 2; 3 4], 'nocompute'))
disp(matrix_type([1 2; 3 4], 'upper'))
disp(matrix_type([1 2; 3 4], 'lower', [2 1]))
try, matrix_type([1 2; 3 4], 'foo'); catch e, disp(e.message), end
try, matrix_type([1 2; 3 4], 3); catch e, disp(e.message), end
%%%% case linalg_more_7
% predicates
disp(isdefinite({1})), disp(isdefinite('ab')), disp(isdefinite([2 1i; -1i 2]))
disp(issymmetric([0 1; -1 0], 'skew')), disp(issymmetric([0 1; -1.01 0], 'skew', 0.1))
disp(issymmetric('a')), disp(issymmetric('aa')), disp(ishermitian('a')), disp(ishermitian({}))
disp(issymmetric([1 2i; 2i 1])), disp(ishermitian([1 2i; 2i 1])), disp(ishermitian([1 2i; -2i 1]))
try, isdefinite([2 1; 1 2], -1); catch e, disp(e.message), end
try, issymmetric([1 2; 2 1], 'foo'); catch e, disp(e.message), end
try, issymmetric([1 2; 2 1], [1 2]); catch e, disp(e.message), end
try, ishermitian([1 2; 2 1], -1); catch e, disp(e.message), end
try, issymmetric({1}); catch e, disp(e.message), end
%%%% case linalg_more_8
% dot, blkmm, commutation and duplication matrices, hadamard
disp(dot([1 2; 3 4], [5 6; 7 8])), disp(dot([1 2; 3 4], [5 6; 7 8], 2)), disp(dot([1 2 3], [4; 5; 6]))
z = dot([1+2i 3], [1 1i]); disp([real(z) imag(z)])
disp(blkmm([1 2; 3 4], [1; 1])), disp(blkmm([1i 2], [1i; 1]))
X = [1 2 3; 4 5 6]; Y = [1 2 4; 2 5 6; 4 6 9];
disp(isequal(commutation_matrix(2, 3)*X(:), X'(:)))
disp(isequal(duplication_matrix(3)*[1; 2; 4; 5; 6; 9], Y(:)))
H = hadamard(28); disp(isequal(H*H', 28*eye(28)))
try, dot([1 2 3], [1 2]); catch e, disp(e.message), end
try, dot([1 2 3], [1 2 3], 0); catch e, disp(e.message), end
try, dot('abc', [1 2 3]); catch e, disp(e.message), end
try, blkmm([1 2 3], [1 2]); catch e, disp(e.message), end
try, commutation_matrix(0); catch e, disp(e.message), end
try, duplication_matrix(1.5); catch e, disp(e.message), end
try, hadamard(14); catch e, disp(e.message), end
%%%% case linalg_more_9
% bandwidth, linsolve options
A = [1 2 0; 3 4 5; 6 0 1];
disp(bandwidth(A, 'lower')), disp(bandwidth(A, 'upper')), disp(bandwidth([1 1i; 0 1], 'lower'))
try, bandwidth(A, 'both'); catch e, disp(e.message), end
try, bandwidth('a', 'lower'); catch e, disp(e.message), end
H = [4 1 2; 1 5 3; 2 3 6]; b = [1; 2; 3];
opts.TRANSA = true;
x = linsolve(A, b, opts);
printf('%d\n', norm(A'*x - b) < 1e-12)
printf('%.6f\n', linsolve(H, b, struct('LT', true)))
printf('%.6f\n', linsolve(H, b, struct('UT', true)))
printf('%.6f\n', linsolve(H, b, struct('UT', true, 'TRANSA', true)))
[x, r] = linsolve(H, b, struct('POSDEF', true, 'SYM', true));
printf('%.6f\n', x, r)
try, linsolve(H, b, 5); catch e, disp(e.message), end
try, linsolve({1}, 1); catch e, disp(e.message), end
try, linsolve(H, [1; 2]); catch e, disp(e.message), end
