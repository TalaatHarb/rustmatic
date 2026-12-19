% Eigenvalues and matrix decompositions, real and complex
A = [4 1 2; 1 3 0; 2 0 5];
[V, D] = eig(A);
printf('eigenvalues: %.3f %.3f %.3f\n', diag(D));
printf('A*V = V*D: %d\n', norm(A * V - V * D) < 1e-12);

R = [0 1; -1 0];                      % rotation: complex eigenvalues
printf('rotation eigenvalues: %s\n', num2str(eig(R)(1)));

[L, U, P] = lu(A);
printf('P*A = L*U: %d\n', norm(P * A - L * U) < 1e-12);

[Q, T] = qr(A);
printf('A = Q*R: %d\n', norm(Q * T - A) < 1e-12);

S = chol(A);
printf('R''*R = A: %d\n', norm(S' * S - A) < 1e-12);

B = [1 2; 3 4; 5 6];
s = svd(B);
printf('singular values: %.4f %.4f, rank %d\n', s(1), s(2), rank(B));
printf('pinv(B)*B = I: %d\n', norm(pinv(B) * B - eye(2)) < 1e-12);

C = [1+2i, 2; 3-1i, 4i];
[W, E] = eig(C);
printf('complex A*V = V*D: %d\n', norm(C * W - W * E) < 1e-12);
printf('expm(zeros) is identity: %d\n', isequal(expm(zeros(2)), eye(2)));
