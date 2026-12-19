% Basic and matrix math
A = [2 1; 1 3]
B = [1 2; 3 4];
C = A * B
D = A .* B
disp(A')
printf('det(A) = %g\n', det(A));
Ainv = inv(A)
x = A \ [3; 5]
v = 1:5;
disp(v .^ 2)
printf('sum=%d mean=%g max=%d\n', sum(v), mean(v), max(v));
M = magic(4);
disp(M(2:3, [1 end]))
M(M > 10) = 0;
disp(M)
disp(size(M))
z = zeros(2, 3); z(2, :) = [7 8 9];
disp(z)
