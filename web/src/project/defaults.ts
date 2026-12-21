import type { Project } from './vfs';

// A few of the bundled rustmatic-examples scripts, used to seed a new browser project.
const welcome = `% Welcome to rustmatic in the browser!
% Press Ctrl+Enter (or F5) to run this file; select lines and press
% Ctrl+Shift+Enter (or F9) to run only the selection.
% Variables persist between runs: try typing  A * 2  in the command line below.
A = magic(4)
disp('Column sums:')
disp(sum(A))
printf('trace(A) = %d\\n', trace(A));
s = sprintf('%d squared is %d', 7, 49)
`;

const hello = `% Input/output basics
disp('Hello from rustmatic!')
x = 42
y = 3.14159;
printf('x = %d, y = %.2f\\n', x, y);
fprintf('%s has %d characters\\n', 'rustmatic', 9);
`;

const matrices = `% Basic and matrix math
A = [2 1; 1 3]
B = [1 2; 3 4];
C = A * B
D = A .* B
disp(A')
printf('det(A) = %g\\n', det(A));
Ainv = inv(A)
x = A \\ [3; 5]
v = 1:5;
disp(v .^ 2)
printf('sum=%d mean=%g max=%d\\n', sum(v), mean(v), max(v));
M = magic(4);
disp(M(2:3, [1 end]))
M(M > 10) = 0;
disp(M)
disp(size(M))
z = zeros(2, 3); z(2, :) = [7 8 9];
disp(z)
`;

const plotSine = `% Plotting: figures appear in the Figures pane
x = linspace(0, 2 * pi, 100);
plot(x, sin(x), 'b');
hold on
plot(x, cos(x), 'r');
title('Sine and cosine');
xlabel('x (radians)');
ylabel('amplitude');
legend('sin', 'cos');
grid on
`;

const filesDemo = `% Files written by scripts appear in the explorer
data = [1 2 3; 4 5 6];
dlmwrite('data.csv', data);
fid = fopen('notes.txt', 'w');
fprintf(fid, 'saved %d values\\n', numel(data));
fclose(fid);
back = dlmread('data.csv')
`;

const statsMain = `% Multi-file project: main script plus function files in the same directory
data = [4 8 15 16 23 42];
[m, s] = mean_std(data);
printf('mean = %.3f, std = %.3f\\n', m, s);
printf('normalized: ');
printf('%.2f ', normalize(data));
printf('\\n');
`;

const meanStd = `function [m, s] = mean_std(x)
  m = mean(x);
  s = std(x);
end
`;

const normalize = `function y = normalize(x)
  [m, s] = mean_std(x);
  y = (x - m) / s;
end
`;

export const DEFAULT_MAIN = 'welcome.m';

export function defaultProject(): Project {
  return {
    files: {
      'welcome.m': welcome,
      'hello.m': hello,
      'matrices.m': matrices,
      'plot_sine.m': plotSine,
      'files_demo.m': filesDemo,
      'statistics/main.m': statsMain,
      'statistics/mean_std.m': meanStd,
      'statistics/normalize.m': normalize,
    },
    folders: [],
  };
}
